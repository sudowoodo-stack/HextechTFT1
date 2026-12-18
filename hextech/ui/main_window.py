"""Main Desktop Window ('Hextech TFT - MÙA 19') faithfully matching the Hextech TFT Liquid Glass layout."""

from __future__ import annotations

import html
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, Property, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import BotConfig, tr
from ..data.game_constants import ITEM_VI_NAMES, normalize_item_key, strip_accents
from ..data.metatft_sync import ChampionInfo, MetaComp, MetaTFTDatabase
try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except ImportError:
    def get_tier_s_blueprint(_comp_or_key: Any) -> Optional[Dict[str, Any]]:
        return None
from ..data.riot_client import is_current_process_admin, relaunch_as_admin
from ..engine.bot_runner import BotRunner
from ..sound import SoundManager
from ..theme import COST_COLORS, LIQUID_GLASS_QSS, make_svg_icon
from .board_panel import TacticalBoardDialog
from .dialogs import (
    ArtifactAdvisorDialog,
    AugmentAdvisorDialog,
    GuideDialog,
    MetaCompPickerDialog,
    QuickSettingsDialog,
    ROISelectorOverlay,
    SettingsDialog,
)
from .tier_s_ui_helpers import (
    extract_unlock_text,
    fmt_rate_pct,
    get_tier_s_rank,
    is_tier_s_comp,
    order_teams_tier_s_first,
)

_is_tier_s_comp = is_tier_s_comp
_get_tier_s_rank = get_tier_s_rank
_order_teams_tier_s_first = order_teams_tier_s_first
_fmt_rate_pct = fmt_rate_pct
_extract_unlock_text = extract_unlock_text

# Subtle dark-tinted background & bright name tint per champion cost tier (matches screenshot)
CARD_BG_TINTS: Dict[int, str] = {
    1: "rgba(30, 41, 59, 0.55)",
    2: "rgba(10, 46, 36, 0.65)",
    3: "rgba(14, 34, 64, 0.68)",
    4: "rgba(46, 20, 68, 0.65)",
    5: "rgba(62, 42, 12, 0.65)",
    6: "rgba(68, 20, 42, 0.65)",
    7: "rgba(66, 54, 14, 0.72)",
}
CARD_BORDER_TINTS: Dict[int, str] = {
    1: "rgba(148, 163, 184, 0.25)",
    2: "rgba(34, 197, 94, 0.34)",
    3: "rgba(56, 189, 248, 0.34)",
    4: "rgba(192, 132, 252, 0.36)",
    5: "rgba(245, 158, 11, 0.40)",
    6: "rgba(251, 113, 133, 0.42)",
    7: "rgba(253, 224, 71, 0.48)",
}
CARD_TEXT_TINTS: Dict[int, str] = {
    1: "#CBD5E1",
    2: "#86EFAC",
    3: "#93C5FD",
    4: "#E9D5FF",
    5: "#FDE68A",
    6: "#FDA4AF",
    7: "#FEF08A",
}

_TIER_S_PILL_INACTIVE_QSS = (
    "QPushButton {"
    " background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(245,158,11,0.16), stop:1 rgba(15,23,42,0.78));"
    " color: #FDE68A; border: 1px solid rgba(251,191,36,0.48);"
    " border-top: 1px solid rgba(253,224,71,0.68); border-radius: 10px;"
    " font-size: 11px; font-weight: 800; padding: 3px 11px;"
    "}"
    "QPushButton:hover {"
    " background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(245,158,11,0.34), stop:1 rgba(56,189,248,0.22));"
    " color: #FFFFFF; border-color: #FDE047;"
    "}"
)

_TIER_S_PILL_ACTIVE_QSS = (
    "QPushButton {"
    " background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(56,189,248,0.34), stop:0.55 rgba(245,158,11,0.36), stop:1 rgba(251,191,36,0.28));"
    " color: #FEF9C3; border: 1.8px solid #FDE047;"
    " border-top: 1.8px solid #7DD3FC; border-radius: 10px;"
    " font-size: 11px; font-weight: 900; padding: 3px 11px;"
    "}"
    "QPushButton:hover {"
    " background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(56,189,248,0.44), stop:1 rgba(245,158,11,0.44));"
    " color: #FFFFFF; border-color: #FFFFFF;"
    "}"
)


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


def _extract_comp_meta_stats(comp: MetaComp) -> Tuple[str, str, str]:
    bp = (
        getattr(comp, "build_path", None)
        or getattr(comp, "build_plan", None)
        or getattr(comp, "comp_build_path", None)
    )
    tier_bp = get_tier_s_blueprint(comp)
    top4_s = ""
    win_s = ""
    for src in (comp, bp, tier_bp):
        if src is None:
            continue
        if not top4_s:
            for attr in ("top4_rate", "top4_pct", "top4", "top_4_rate"):
                raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
                top4_s = _fmt_rate_pct(raw)
                if top4_s:
                    break
        if not win_s:
            for attr in ("win_rate", "win_pct", "win", "first_rate"):
                raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
                win_s = _fmt_rate_pct(raw)
                if win_s:
                    break
    return top4_s, win_s, _extract_unlock_text(comp)


def _champ_display_name(db: MetaTFTDatabase, ck: str) -> str:
    s = str(ck or "").strip()
    if not s:
        return ""
    ch = db.champions.get(s) or db.champions.get(s.lower())
    return ch.name if ch is not None else s.title()


def _format_stage_entry(entry: Any, db: MetaTFTDatabase) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        lbl = str(entry.get("badge") or entry.get("label") or entry.get("stage_label") or entry.get("phase") or entry.get("title") or "").strip()
        timing = str(entry.get("timing") or entry.get("level_timing") or entry.get("target_timing") or "").strip()
        note = str(entry.get("summary_vi") or entry.get("note_vi") or entry.get("action_vi") or entry.get("desc_vi") or entry.get("note") or "").strip()
        champs = entry.get("champs") or entry.get("add_champs") or []
    else:
        lbl = str(getattr(entry, "badge", "") or getattr(entry, "label", "") or getattr(entry, "stage_label", "") or getattr(entry, "phase", "") or getattr(entry, "title", "") or "").strip()
        timing = str(getattr(entry, "timing", "") or getattr(entry, "level_timing", "") or getattr(entry, "target_timing", "") or "").strip()
        note = str(getattr(entry, "summary_vi", "") or getattr(entry, "note_vi", "") or getattr(entry, "action_vi", "") or getattr(entry, "desc_vi", "") or getattr(entry, "note", "") or "").strip()
        champs = getattr(entry, "champs", None) or getattr(entry, "add_champs", None) or []
    if not note and champs:
        note = ", ".join(_champ_display_name(db, c) for c in list(champs)[:3])
    head = " ".join(p for p in (lbl, timing) if p).strip()
    if head and note:
        return f"{head} ({note})" if len(note) <= 44 else f"{head}: {note[:48]}…"
    return head or note


def _format_plan_banner(
    comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    rank: int = 0,
    guide: Optional[Dict[str, Any]] = None,
) -> str:
    if isinstance(guide, dict) and guide:
        direct = str(
            guide.get("plan_banner_vi")
            or guide.get("banner_vi")
            or guide.get("roadmap_vi")
            or guide.get("plan_summary_vi")
            or ""
        ).strip()
        unlock_b = str(
            guide.get("unlock_badge_vi")
            or guide.get("unlock_mission_vi")
            or guide.get("unlock_rule_vi")
            or ""
        ).strip()
        unlock_done = bool(guide.get("unlock_done", False))
        if direct:
            out = direct if direct.startswith("📋") else f"📋 {direct}"
            if unlock_b and not unlock_done and unlock_b.lstrip("🔓 ").lower() not in out.lower():
                u_disp = unlock_b if unlock_b.startswith(("🔓", "✅")) else f"🔓 {unlock_b}"
                out = f"{out}  •  {u_disp}"
            return out

        g_title = str(guide.get("comp_title") or (comp.title if comp is not None else "")).strip()
        g_rank = int(guide.get("tier_s_rank") or guide.get("rank") or rank or 0)
        tag = f"S#{g_rank} {g_title}" if (g_rank > 0 and g_title) else (g_title or "Đội hình")
        phase_lbl = str(
            guide.get("phase_badge")
            or guide.get("phase_label_vi")
            or guide.get("stage_badge")
            or guide.get("phase_label")
            or guide.get("active_stage_label")
            or ""
        ).strip()
        timing_lbl = str(
            guide.get("next_level_timing")
            or guide.get("target_level_timing")
            or guide.get("level_timing")
            or guide.get("target_timing")
            or guide.get("timing_vi")
            or ""
        ).strip()
        stages_raw = guide.get("stages") or guide.get("steps") or guide.get("roadmap") or guide.get("phases")
        parts: List[str] = []
        if isinstance(stages_raw, (list, tuple)) and stages_raw:
            for st_item in stages_raw[:4]:
                seg = _format_stage_entry(st_item, db)
                if seg:
                    parts.append(seg)

        # Build compact live active-phase + unlock status prefix, paired with full 4-stage roadmap when comp exists
        base_roadmap = ""
        if not parts and comp is not None:
            static_full = _format_plan_banner(comp, db, rank=g_rank, guide=None)
            colon_idx = static_full.find("]: ")
            if colon_idx >= 0:
                base_roadmap = static_full[colon_idx + 3 :].strip()

        live_bits: List[str] = []
        if phase_lbl:
            live_bits.append(f"▶ {phase_lbl}")
        if timing_lbl and timing_lbl.lower() not in (phase_lbl.lower() + " " + base_roadmap.lower()):
            live_bits.append(timing_lbl)
        if unlock_b and not unlock_done:
            # Prefer concise live progress badge when active_unlock_missions is present
            missions_raw = guide.get("active_unlock_missions") or []
            short_u = ""
            if isinstance(missions_raw, (list, tuple)) and missions_raw:
                pend = [m for m in missions_raw if isinstance(m, dict) and not m.get("completed")]
                pick = next((m for m in pend if m.get("urgent")), None) or (pend[0] if pend else None)
                if isinstance(pick, dict):
                    ch_n = _champ_display_name(db, str(pick.get("champ_key") or pick.get("champ") or ""))
                    prog = str(pick.get("progress_text") or "").strip()
                    if ch_n and prog:
                        short_u = f"🔓 {ch_n}: {prog}"
            if not short_u:
                clean_u = unlock_b if len(unlock_b) <= 52 else (unlock_b[:51] + "…")
                short_u = clean_u if clean_u.startswith(("🔓", "✅")) else f"🔓 {clean_u}"
            live_bits.append(short_u)

        if parts:
            body = " → ".join(parts)
            if live_bits:
                body = f"{' • '.join(live_bits)}  |  {body}"
            return f"📋 Kế hoạch [{tag}]: {body}"

        if base_roadmap:
            prefix_live = " • ".join(live_bits)
            body = f"{prefix_live}  |  {base_roadmap}" if prefix_live else base_roadmap
            return f"📋 Kế hoạch [{tag}]: {body}"

        summary_vi = str(guide.get("step_summary_vi") or guide.get("summary_vi") or "").strip()
        if summary_vi:
            body = summary_vi
            if phase_lbl and phase_lbl.lower() not in body.lower():
                body = f"▶ {phase_lbl}  |  {body}"
            if timing_lbl and timing_lbl.lower() not in body.lower():
                body = f"{body}  •  {timing_lbl}"
            return f"📋 Kế hoạch [{tag}]: {body}"

        if live_bits:
            return f"📋 Kế hoạch [{tag}]: {' • '.join(live_bits)}"

    if comp is None:
        return "📋 Kế hoạch: Chọn 1 đội hình Tier S ở trên (hoặc dropdown) để mở lộ trình 4 giai đoạn, mốc lên cấp & nhiệm vụ Mở Khóa Mùa 19."

    tag = f"S#{rank} {comp.title}" if (rank > 0 and _is_tier_s_comp(comp)) else comp.title
    unlock_s = _extract_unlock_text(comp)
    bp = getattr(comp, "build_path", None) or getattr(comp, "build_plan", None) or getattr(comp, "comp_build_path", None)
    if bp is not None:
        direct_bp = ""
        for attr in ("banner_vi", "roadmap_vi", "plan_banner_vi", "plan_summary_vi", "summary_vi"):
            raw = bp.get(attr) if isinstance(bp, dict) else getattr(bp, attr, None)
            if isinstance(raw, str) and raw.strip():
                direct_bp = raw.strip()
                break
        if direct_bp:
            out = direct_bp if direct_bp.startswith("📋") else f"📋 Kế hoạch [{tag}]: {direct_bp}"
            if unlock_s and unlock_s.lower() not in out.lower():
                u_disp = unlock_s if unlock_s.startswith("🔓") else f"🔓 {unlock_s}"
                out = f"{out}  •  {u_disp}"
            return out
        raw_stages = (
            bp.get("stages") or bp.get("steps") or bp.get("phases")
            if isinstance(bp, dict)
            else (getattr(bp, "stages", None) or getattr(bp, "steps", None) or getattr(bp, "phases", None))
        )
        if isinstance(raw_stages, (list, tuple)) and raw_stages:
            segs = [_format_stage_entry(s, db) for s in raw_stages[:4]]
            segs = [s for s in segs if s]
            if segs:
                body = " → ".join(segs)
                if unlock_s and unlock_s.lower() not in body.lower():
                    u_disp = unlock_s if unlock_s.startswith("🔓") else f"🔓 {unlock_s}"
                    body = f"{body}  •  {u_disp}"
                return f"📋 Kế hoạch [{tag}]: {body}"

    # Use curated Patch 19.2 Tier S blueprint timings, unlock missions & cap steps if available
    tier_bp = get_tier_s_blueprint(comp)
    if isinstance(tier_bp, dict) and tier_bp:
        lt = tier_bp.get("level_timings") or getattr(comp, "level_timings", None) or {}

        def _fmt_timing(lvl: int, default_st: str) -> str:
            t = lt.get(lvl)
            if isinstance(t, (tuple, list)) and len(t) >= 2:
                return f"Lv{lvl} @ {int(t[0])}-{int(t[1])}"
            return f"Lv{lvl} @ {default_st}"

        m0_short = ""
        missions = tier_bp.get("unlock_missions") or []
        if missions and isinstance(missions[0], dict):
            m0 = missions[0]
            m_type = str(m0.get("type") or "")
            m_ch = _champ_display_name(db, str(m0.get("champ") or ""))
            if m_type == "stage2_rerolls":
                m0_short = f"Đổi {int(m0.get('required_rolls') or 4)} lần trước 2-4 mở {m_ch}"
            elif m_type == "equip_trait_items":
                m0_short = f"Đeo {int(m0.get('min_items') or 2)} đồ Beach Pop mở {m_ch}"
            elif m_type == "field_trait_count":
                m0_short = f"Kẹp {int(m0.get('min_unique') or 3)} K/DA·Ngoại Đạo mở {m_ch}"
            else:
                m0_short = str(m0.get("desc_vi") or "")[:44]

        s2 = f"S2 Mở bài ({m0_short})" if m0_short else "S2 Mở bài giữ máu"
        cap_add = tier_bp.get("cap_additions") or {}
        c7 = _champ_display_name(db, cap_add[7][0]) if cap_add.get(7) else ""
        c8 = _champ_display_name(db, cap_add[8][0]) if cap_add.get(8) else ""
        c9 = _champ_display_name(db, cap_add[9][0]) if cap_add.get(9) else ""

        if tier_bp.get("dual_roll_split"):
            r6 = ", ".join(_champ_display_name(db, c) for c in (tier_bp.get("lvl6_3stars") or [])[:2])
            r7 = ", ".join(_champ_display_name(db, c) for c in (tier_bp.get("lvl7_3stars") or [])[:2])
            segs = [
                s2,
                f"{_fmt_timing(6, '3-2')} Slow-Roll ({r6})",
                f"{_fmt_timing(7, '4-5')} Roll ({r7})" + (f" + {c7}" if c7 else ""),
            ]
            if c8:
                segs.append(f"Lv8 {c8}")
            if c9:
                segs.append(f"Lv9 {c9}")
            return f"📋 Kế hoạch [{tag}]: " + " → ".join(segs)

        mand = ", ".join(_champ_display_name(db, c) for c in (tier_bp.get("mandatory_3stars") or [])[:3])
        if tier_bp.get("require_superstar_4x3star"):
            roll_seg = f"{_fmt_timing(6, '3-3')} Slow-Roll 4× 3★ Siêu Sao ({mand})"
        else:
            roll_seg = f"{_fmt_timing(6, '3-2')} Slow-Roll 3★ ({mand})"
        segs = [s2, roll_seg]
        if c7:
            segs.append(f"Lv7 {c7}")
        if c8:
            segs.append(f"Lv8 {c8}")
        if c9:
            segs.append(f"Lv9 {c9}")
        return f"📋 Kế hoạch [{tag}]: " + " → ".join(segs)

    # Synthesize crisp 4-stage roadmap from comp play_style, early_options, stars & costs
    champs = list(comp.champs or [])
    by_cost = sorted(
        champs,
        key=lambda ck: (db.champions[ck].cost if ck in db.champions else 3, ck),
    )
    early_src = (
        (comp.early_options.get("4") or comp.early_options.get("5") or [{}])[0].get("champs")
        if getattr(comp, "early_options", None)
        else None
    ) or by_cost[:4]
    early_names = ", ".join(_champ_display_name(db, c) for c in list(early_src)[:3])
    stars = list(getattr(comp, "stars", None) or [])
    star_names = ", ".join(_champ_display_name(db, c) for c in (stars[:3] or by_cost[:2]))
    high_champs = [c for c in reversed(by_cost) if (db.champions[c].cost if c in db.champions else 1) >= 4]
    late_cap = ", ".join(_champ_display_name(db, c) for c in (high_champs[:2] or by_cost[-2:]))

    ps_low = str(comp.play_style or "Fast 8").lower()
    s2 = f"S2 Mở bài ({unlock_s})" if unlock_s else (f"S2 Mở bài ({early_names})" if early_names else "S2 Mở bài giữ máu")
    if "lvl 5" in ps_low or "lv5" in ps_low:
        s3 = f"S3 Lv5 @ 3-1 Slow-Roll 3★ ({star_names})"
        s4 = f"S4 Lv7-8 Bổ sung ({late_cap})"
        s5 = "S5 Cap Tộc/Hệ"
    elif "lvl 6" in ps_low or "lv6" in ps_low:
        s3 = f"S3 Lv6 @ 3-2 Slow-Roll 3★ ({star_names})"
        s4 = f"S4 Lv7-8 Kích hệ ({late_cap})"
        s5 = "S5 Lv9 Cap bài"
    elif "lvl 7" in ps_low or "lv7" in ps_low:
        s3 = "S3 Lv6 @ 3-2 Cầu nối"
        s4 = f"S4 Lv7 @ 4-1 Slow-Roll 3★ ({star_names})"
        s5 = f"S5 Lv8-9 Cap ({late_cap})"
    elif "fast 9" in ps_low or "fast9" in ps_low:
        s3 = "S3 Lv6 @ 3-2 / Lv7 @ 3-5 Giữ chuỗi"
        s4 = "S4 Lv8 @ 4-2 Ổn định sân"
        s5 = f"S5 Lv9 @ 5-1 Cap 5v ({late_cap})"
    else:
        s3 = "S3 Lv6 @ 3-2 Cầu nối"
        s4 = f"S4 Lv8 @ 4-2 Roll Carry ({late_cap})"
        s5 = "S5 Lv9 Cap 5v"
    return f"📋 Kế hoạch [{tag}]: {s2} → {s3} → {s4} → {s5}"


class PillToggleSwitch(QWidget):
    """Smooth animated cyan/dark capsule toggle switch with On/Off status label."""

    toggled = Signal(bool)

    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._checked = checked
        self._knob_pos = 1.0 if checked else 0.0
        self.setFixedSize(72, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._anim = QPropertyAnimation(self, b"knobPos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def get_knob_pos(self) -> float:
        return self._knob_pos

    def set_knob_pos(self, val: float) -> None:
        self._knob_pos = float(val)
        self.update()

    knobPos = Property(float, get_knob_pos, set_knob_pos)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool, animate: bool = False) -> None:
        if self._checked == checked:
            return
        self._checked = checked
        if animate:
            self._anim.stop()
            self._anim.setStartValue(self._knob_pos)
            self._anim.setEndValue(1.0 if checked else 0.0)
            self._anim.start()
        else:
            self._knob_pos = 1.0 if checked else 0.0
            self.update()

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked, animate=True)
            self.toggled.emit(self._checked)

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        track_w, track_h = 40.0, 20.0
        ty = (self.height() - track_h) / 2.0
        track_rect = QRectF(1.0, ty, track_w, track_h)

        if self._checked:
            p.setBrush(QColor("#2DD4BF"))
            p.setPen(QPen(QColor("#5EEAD4"), 1.0))
        else:
            p.setBrush(QColor(15, 23, 42, 180))
            p.setPen(QPen(QColor(148, 163, 184, 140), 1.2))
        p.drawRoundedRect(track_rect, track_h / 2.0, track_h / 2.0)

        # Circular thumb
        r = 7.0
        kx = 1.0 + 3.0 + r + self._knob_pos * (track_w - 6.0 - 2 * r)
        ky = ty + track_h / 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0B1424") if self._checked else QColor("#CBD5E1"))
        p.drawEllipse(QRectF(kx - r, ky - r, r * 2, r * 2))

        # On / Off label
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        p.setPen(QColor("#E2E8F0") if self._checked else QColor("#94A3B8"))
        p.drawText(QRectF(track_w + 8, 0, self.width() - track_w - 8, self.height()), Qt.AlignmentFlag.AlignVCenter, "On" if self._checked else "Off")


class ToggleRow(QWidget):
    """Label on left + PillToggleSwitch on right."""

    def __init__(self, label: str, checked: bool = False, tooltip: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(6)
        self.lbl = QLabel(label)
        self.lbl.setStyleSheet("font-size: 12px; color: #CBD5E1; font-weight: 500;")
        self.switch = PillToggleSwitch(checked)
        lay.addWidget(self.lbl, 1)
        lay.addWidget(self.switch)
        if tooltip:
            self.setToolTip(tooltip)


class ChampionCard(QFrame):
    """Large 6-column tinted Hextech champion card matching the screenshot 1-to-1."""

    toggled = Signal(str, bool)

    def __init__(
        self,
        info: ChampionInfo,
        db: MetaTFTDatabase,
        sound: SoundManager,
        selected: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("champ_card")
        self.info = info
        self.db = db
        self.sound = sound
        self.selected = selected
        self._last_rem: Optional[int] = None
        self._last_own: Optional[int] = None
        self.setFixedSize(124, 144)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 9, 9, 8)
        lay.setSpacing(6)

        port_wrap = QWidget()
        port_wrap.setFixedSize(104, 96)
        self.img_lbl = QLabel(port_wrap)
        self.img_lbl.setGeometry(4, 2, 94, 92)
        self.img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.refresh_pixmap()

        # Top-right circular blue/white checkmark badge (identical to screenshot!)
        self.check_badge = QLabel("✓", port_wrap)
        self.check_badge.setGeometry(84, 0, 20, 20)
        self.check_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.check_badge.setStyleSheet(
            "background-color: #38BDF8; color: #FFFFFF; font-size: 11px; font-weight: 900;"
            " border-radius: 10px; border: 2px solid #FFFFFF;"
        )
        self.check_badge.setVisible(selected)

        # Subtle bottom-left live pool counter (only pops out cleanly)
        self.pool_badge = QLabel("", port_wrap)
        self.pool_badge.setGeometry(6, 76, 36, 16)
        self.pool_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pool_badge.setVisible(False)
        lay.addWidget(port_wrap, alignment=Qt.AlignmentFlag.AlignCenter)

        self.name_lbl = QLabel(info.name.upper())
        self.name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_color = CARD_TEXT_TINTS.get(info.cost, "#E2E8F0")
        self.name_lbl.setStyleSheet(f"font-size: 10px; font-weight: 800; color: {name_color}; letter-spacing: 0.3px;")
        lay.addWidget(self.name_lbl)

        self.setToolTip(
            f"<b>{info.name}</b> ({info.cost}g • Bể {info.pool_size})<br/>"
            f"Tộc/Hệ: {', '.join(info.traits)}<br/>"
            f"Vai trò: {info.role.upper()}"
        )
        self._apply_style()

    def refresh_pixmap(self) -> None:
        cc = COST_COLORS.get(self.info.cost, "#94A3B8")
        p = self.db.get_champ_icon_path(self.info.key)
        if p and p.exists():
            px = QPixmap(str(p))
            if not px.isNull():
                scaled = px.scaled(92, 92, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
                # Center crop to 92x92 square with rounded corners
                x0 = max(0, (scaled.width() - 92) // 2)
                y0 = max(0, (scaled.height() - 92) // 2)
                sq = scaled.copy(x0, y0, 92, 92)
                rounded = QPixmap(92, 92)
                rounded.fill(Qt.GlobalColor.transparent)
                painter = QPainter(rounded)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                path = QPainterPath()
                path.addRoundedRect(QRectF(0, 0, 92, 92), 8, 8)
                painter.setClipPath(path)
                painter.drawPixmap(0, 0, sq)
                painter.end()
                self.img_lbl.setPixmap(rounded)
                self.img_lbl.setStyleSheet("border: none; background: transparent;")
                return

        px = QPixmap(92, 92)
        px.fill(QColor("#111D33"))
        painter = QPainter(px)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(cc))
        painter.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        painter.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, self.info.name[:3].upper())
        painter.end()
        self.img_lbl.setPixmap(px)

    def set_selected(self, sel: bool) -> None:
        if self.selected == sel:
            return
        self.selected = sel
        self.check_badge.setVisible(sel)
        self._apply_style()

    def set_pool_remaining(self, rem: int, own: int = 0) -> None:
        if self._last_rem == rem and self._last_own == own:
            return
        self._last_rem = rem
        self._last_own = own
        if own > 0:
            self.pool_badge.setText(f"{own}/{rem}")
            self.pool_badge.setStyleSheet(
                "background: rgba(16,185,129,0.92); color: #042F2E; font-size: 9px; font-weight: 900; border-radius: 5px;"
            )
            self.pool_badge.setVisible(True)
        else:
            self.pool_badge.setVisible(False)

    def _apply_style(self) -> None:
        bg = CARD_BG_TINTS.get(self.info.cost, "rgba(30,41,59,0.55)")
        bd = CARD_BORDER_TINTS.get(self.info.cost, "rgba(255,255,255,0.14)")
        cc = COST_COLORS.get(self.info.cost, "#38BDF8")
        if self.selected:
            self.setStyleSheet(
                f"QFrame#champ_card {{ background: {bg}; border: 2.5px solid #38BDF8; border-radius: 12px; }}"
                "QFrame#champ_card:hover { border-color: #7DD3FC; }"
            )
        else:
            self.setStyleSheet(
                f"QFrame#champ_card {{ background: {bg}; border: 1px solid {bd}; border-radius: 12px; }}"
                f"QFrame#champ_card:hover {{ border: 1.5px solid {cc}; background: rgba(255,255,255,0.08); }}"
            )

    def enterEvent(self, ev) -> None:
        win = self.window()
        if win is not None and win.isActiveWindow():
            self.sound.play("hover")
        super().enterEvent(ev)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self.selected = not self.selected
            self.check_badge.setVisible(self.selected)
            self._apply_style()
            self.sound.play("select" if self.selected else "deselect")
            self.toggled.emit(self.info.key, self.selected)


class HextechMainWindow(QMainWindow):
    """Primary desktop window matching Hextech TFT - MÙA 19 1-to-1."""

    icons_ready_signal = Signal(int)
    sync_done_signal = Signal(bool, str)
    comp_details_ready_signal = Signal(object)
    comp_picker_sync_done_signal = Signal(bool, str)

    def __init__(self, cfg: BotConfig, db: MetaTFTDatabase, runner: BotRunner) -> None:
        super().__init__()
        self.cfg = cfg
        self.db = db
        self.runner = runner
        self._last_is_tft_fg: bool = False
        self._last_is_app_fg: bool = True
        self._board_dialog_dnd_hidden: bool = False
        self._augment_dialog_dnd_hidden: bool = False
        self._latest_aug_payload: Any = None
        self._closing: bool = False
        self._runner_signals_disconnected: bool = False
        self._overlay_signals_connected: bool = False
        self._overlay_open_aug_connected: bool = False
        self._comp_picker_syncing: bool = False
        self._active_comp_picker: Optional[MetaCompPickerDialog] = None
        self._last_auto_btn_visual: Optional[Tuple] = None
        self._last_xa_btn_visual: Optional[Tuple] = None
        self._last_status_badge: Optional[str] = None
        self._last_plan_banner_text: str = ""
        self._last_tier_s_active_idx: int = -2
        self._has_live_step_guide: bool = False
        self._tier_s_pills: List[Tuple[MetaComp, QPushButton, int]] = []
        self.sound = SoundManager(
            enabled=cfg.sound_enabled,
            dnd_muted=bool(cfg.dnd_mode and not (self._last_is_tft_fg or self._last_is_app_fg)),
        )

        self.selected_champs: Set[str] = set()
        self.all_teams: List[MetaComp] = []
        self.active_comp: Optional[MetaComp] = None
        self.active_team_idx: int = -1
        self.cost_filter: int = 0
        self._cards: Dict[str, ChampionCard] = {}
        self._card_pool_cache: Dict[str, Tuple[int, int, int, int]] = {}
        self._roi_overlay: Optional[ROISelectorOverlay] = None
        self.board_dialog: Optional[TacticalBoardDialog] = None
        self.augment_dialog: Optional[AugmentAdvisorDialog] = None
        self.floating_overlay = None
        self.hud_manager = None
        self.tray_icon: Optional[QSystemTrayIcon] = None
        self._tray_dnd_act: Optional[QAction] = None

        self.setWindowTitle(tr(cfg.language, "app_title", season=cfg.season))
        self.setWindowIcon(make_svg_icon("hex", "#38BDF8", 24))
        self.resize(1176, 868)
        self.setStyleSheet(LIQUID_GLASS_QSS)

        self._build_ui()
        self._setup_system_tray()
        self._connect_signals()
        self._apply_safe_mode_ui(self.cfg.safe_copilot_mode)
        app = QGuiApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._on_app_state_changed)

    def attach_overlays(self, floating_overlay, hud_manager) -> None:
        self.floating_overlay = floating_overlay
        self.hud_manager = hud_manager
        if self.floating_overlay:
            self.floating_overlay.set_safe_mode_visual(self.cfg.safe_copilot_mode)
            if hasattr(self.floating_overlay, "set_dnd_visual"):
                self.floating_overlay.set_dnd_visual(self.cfg.dnd_mode)
            if hasattr(self.floating_overlay, "set_play_style_visual"):
                cur_ps = str(
                    getattr(self.runner, "play_style_override", getattr(self.cfg, "play_style_override", "auto"))
                    or "auto"
                )
                self.floating_overlay.set_play_style_visual(cur_ps)
            if hasattr(self.floating_overlay, "dnd_toggled_signal"):
                self.floating_overlay.dnd_toggled_signal.connect(self._apply_dnd_state)
                self._overlay_signals_connected = True
            if (
                getattr(self.floating_overlay, "on_open_augments", None) is None
                and hasattr(self.floating_overlay, "open_augments_signal")
            ):
                self.floating_overlay.open_augments_signal.connect(self.open_augment_advisor)
                self._overlay_open_aug_connected = True
        if self.hud_manager and hasattr(self.hud_manager, "set_dnd_mode"):
            self.hud_manager.set_dnd_mode(self.cfg.dnd_mode)

    def _setup_system_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray_icon = QSystemTrayIcon(make_svg_icon("hex", "#38BDF8", 24), self)
        self.tray_icon.setToolTip(tr(self.cfg.language, "app_title", season=self.cfg.season))

        menu = QMenu(self)
        act_show = QAction("Hiện Hextech TFT", self)
        act_show.triggered.connect(self._restore_from_tray)
        menu.addAction(act_show)

        self._tray_dnd_act = QAction("🌙 Không làm phiền (DND)", self)
        self._tray_dnd_act.setCheckable(True)
        self._tray_dnd_act.setChecked(bool(self.cfg.dnd_mode))
        self._tray_dnd_act.toggled.connect(self._on_dnd_mode_toggled)
        menu.addAction(self._tray_dnd_act)

        menu.addSeparator()

        act_stop = QAction("⏹ Dừng Autoplay", self)
        act_stop.triggered.connect(self._stop_all_automation)
        menu.addAction(act_stop)

        act_quit = QAction("Thoát", self)
        act_quit.triggered.connect(self.close)
        menu.addAction(act_quit)

        self.tray_icon.setContextMenu(menu)
        self.tray_icon.activated.connect(self._on_tray_activated)
        self.tray_icon.show()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self.isVisible() and not self.isMinimized() and self.isActiveWindow():
                self.hide()
            else:
                self._restore_from_tray()

    def _stop_all_automation(self) -> None:
        if hasattr(self.runner, "panic_stop") and callable(self.runner.panic_stop):
            self.runner.panic_stop()
        else:
            ctrl = getattr(self.runner, "controller", None)
            if ctrl is not None and hasattr(ctrl, "request_abort"):
                ctrl.request_abort()
            self.runner.auto_running = False
            self.runner.xa_running = False
            self.runner.auto_roll = False
            self.runner.orb_pickup_enabled = False
            self.runner.agent_autoplay_enabled = False
            if hasattr(self.runner, "agent_executor"):
                self.runner.agent_executor.shadow_only = True
            if hasattr(self.runner, "_emit_status"):
                self.runner._emit_status()
        self.append_log("⏹ Đã dừng toàn bộ Autoplay từ khay hệ thống.")

    def _on_app_state_changed(self, state: Qt.ApplicationState) -> None:
        if self._closing:
            return
        if state != Qt.ApplicationState.ApplicationActive:
            if self.cfg.dnd_mode:
                is_tft_fg = self.runner.roi.is_tft_foreground()
                if not is_tft_fg:
                    self._on_foreground_changed(False, False)
                else:
                    self._on_foreground_changed(True, False)
        else:
            is_tft_fg = self.runner.roi.is_tft_foreground()
            self._on_foreground_changed(is_tft_fg, True)

    def changeEvent(self, ev) -> None:
        super().changeEvent(ev)
        if ev.type() == QEvent.Type.WindowStateChange and self.isMinimized() and self.cfg.dnd_mode:
            is_tft_fg = self.runner.roi.is_tft_foreground()
            self._on_foreground_changed(is_tft_fg, False)
            if not is_tft_fg and self.hud_manager and hasattr(self.hud_manager, "set_foreground"):
                self.hud_manager.set_foreground(False, False, immediate=True)
            if (
                self.cfg.dnd_minimize_to_tray
                and self.tray_icon is not None
                and self.tray_icon.isVisible()
            ):
                QTimer.singleShot(0, self.hide)

    # ---- Layout ----
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QHBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        main_lay.addWidget(self._build_sidebar())
        main_lay.addWidget(self._build_content_area(), 1)

    def _build_sidebar(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidebar")
        panel.setFixedWidth(322)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # Card 1: Edition / Safe Co-Pilot Mode Card
        ed_card = QFrame()
        ed_card.setObjectName("glass_card")
        el = QVBoxLayout(ed_card)
        el.setContentsMargins(13, 9, 13, 9)
        el.setSpacing(4)
        self.ed_tag = QLabel("🛡️ SAFE CO-PILOT  •  CHỈ ĐỌC (0 INPUT)")
        self.ed_tag.setStyleSheet("font-size: 10px; font-weight: 900; color: #34D399; letter-spacing: 0.6px;")
        self._ed_main_lbl = QLabel(f"HEXTECH TFT  •  MÙA {self.cfg.season}")
        self._ed_main_lbl.setStyleSheet("font-size: 15px; font-weight: 900; color: #F8FAFC;")
        ocr_tag = "ddddocr VI/EN ✓" if self.runner.ocr.has_ddddocr else "Template OCR"
        adm_tag = " • Admin" if is_current_process_admin() else ""
        ed_sub = QLabel(f"Auto-ROI UE5 • {ocr_tag}{adm_tag}")
        ed_sub.setStyleSheet("font-size: 10px; color: #64748B;")
        el.addWidget(self.ed_tag)
        el.addWidget(self._ed_main_lbl)
        el.addWidget(ed_sub)

        self.row_safe_mode = ToggleRow(
            "🛡️ Safe Co-Pilot (Khóa Auto)",
            self.cfg.safe_copilot_mode,
            tooltip="Khóa cứng 100% thao tác chuột/phím tự động — chỉ chạy Overlay, HUD, Bể 8 nhà & Gợi ý (an toàn cho tài khoản chính).",
        )
        self.row_safe_mode.switch.toggled.connect(self._on_safe_mode_toggled)
        el.addWidget(self.row_safe_mode)

        self.row_dnd_mode = ToggleRow(
            "🌙 Không làm phiền (DND)",
            self.cfg.dnd_mode,
            tooltip="Ẩn toàn bộ Overlay/HUD, tắt âm & chặn phím tắt khi bạn đang làm việc ngoài TFT; tự nhường tay 1.5s.",
        )
        self.row_dnd_mode.switch.toggled.connect(self._on_dnd_mode_toggled)
        el.addWidget(self.row_dnd_mode)
        lay.addWidget(ed_card)

        # Card 2: Riot Client Status + Auto Accept / Auto Match Toggle Switches
        riot_card = QFrame()
        riot_card.setObjectName("glass_card")
        rl = QVBoxLayout(riot_card)
        rl.setContentsMargins(13, 9, 13, 9)
        rl.setSpacing(6)
        self.riot_id_lbl = QLabel(tr(self.cfg.language, "riot_checking"))
        self.riot_id_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #F8FAFC;")
        self.riot_phase_lbl = QLabel(tr(self.cfg.language, "riot_offline"))
        self.riot_phase_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #38BDF8;")
        rl.addWidget(self.riot_id_lbl)
        rl.addWidget(self.riot_phase_lbl)

        self.row_auto_accept = ToggleRow(tr(self.cfg.language, "auto_accept"), self.cfg.auto_accept)
        self.row_auto_accept.switch.toggled.connect(self._on_auto_accept_toggle)
        rl.addWidget(self.row_auto_accept)

        self.row_auto_match = ToggleRow(tr(self.cfg.language, "auto_match"), self.cfg.auto_match_toggle)
        self.row_auto_match.switch.toggled.connect(self._on_auto_match_toggle)
        rl.addWidget(self.row_auto_match)

        # UIPI Admin elevation warning button (hidden unless TFT runs elevated while tool is non-admin)
        self.btn_elevate_admin = QPushButton("⚠️ TFT chạy Admin — Bấm mở quyền Admin")
        self.btn_elevate_admin.setVisible(False)
        self.btn_elevate_admin.setStyleSheet(
            "QPushButton { background: rgba(245,158,11,0.22); color: #FDE68A; border: 1px solid rgba(245,158,11,0.65);"
            " border-radius: 9px; font-size: 10px; font-weight: 800; padding: 4px 8px; }"
            "QPushButton:hover { background: rgba(245,158,11,0.38); color: #FFFFFF; }"
        )
        self.btn_elevate_admin.clicked.connect(self._relaunch_admin)
        rl.addWidget(self.btn_elevate_admin)
        lay.addWidget(riot_card)

        # Pill 3: Gold / ECO Status Pill
        status_pill = QFrame()
        status_pill.setStyleSheet(
            "QFrame { background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(56, 189, 248, 0.24);"
            " border-radius: 10px; }"
        )
        sp_lay = QHBoxLayout(status_pill)
        sp_lay.setContentsMargins(10, 8, 10, 8)
        self.status_lbl = QLabel(f"VÀNG --  •  ECO {self.cfg.eco_threshold}")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_lbl.setStyleSheet("font-size: 11px; font-weight: 800; color: #E2E8F0; letter-spacing: 0.6px;")
        sp_lay.addWidget(self.status_lbl)
        lay.addWidget(status_pill)

        # Card 4: Season / Resolution / ECO / Roll Delay Slider
        param_card = QFrame()
        param_card.setObjectName("glass_card")
        pl = QVBoxLayout(param_card)
        pl.setContentsMargins(13, 10, 13, 10)
        pl.setSpacing(8)

        r_season = QHBoxLayout()
        lbl_s = QLabel(tr(self.cfg.language, "season"))
        lbl_s.setFixedWidth(90)
        self.season_cb = QComboBox()
        self.season_cb.addItems(["19", "18"])
        self.season_cb.setCurrentText(self.cfg.season)
        self.season_cb.currentTextChanged.connect(self._on_season_changed)
        r_season.addWidget(lbl_s)
        r_season.addWidget(self.season_cb, 1)
        pl.addLayout(r_season)

        r_res = QHBoxLayout()
        lbl_r = QLabel(tr(self.cfg.language, "resolution"))
        lbl_r.setFixedWidth(90)
        self.res_cb = QComboBox()
        self.res_cb.addItems(["1920x1080", "2560x1440", "1600x900", "1366x768", "3440x1440"])
        self.res_cb.setCurrentText(self.cfg.resolution)
        self.res_cb.currentTextChanged.connect(self._on_res_changed)
        r_res.addWidget(lbl_r)
        r_res.addWidget(self.res_cb, 1)
        pl.addLayout(r_res)

        r_style = QHBoxLayout()
        lbl_style = QLabel("Lối chơi")
        lbl_style.setFixedWidth(90)
        self.play_style_cb = QComboBox()
        self.play_style_cb.setToolTip(
            "Chế độ Lên cấp / Slow Roll cho Autoplay & Cố vấn:\n"
            "• Tự động theo bài: theo play_style của đội hình đang chọn\n"
            "• Slow Roll Lv 5/6/7: khóa cấp 5/6/7 giữ 50 vàng roll tướng 1v/2v/3v 3★\n"
            "• Fast 8 / Fast 9: ưu tiên mua XP lên cấp 8 / 9 tìm Carry 4v / 5v"
        )
        for ps_label, ps_data in [
            ("Tự động theo bài", "auto"),
            ("Slow Roll Lv 5 (1v 3★)", "lvl 5"),
            ("Slow Roll Lv 6 (2v 3★)", "lvl 6"),
            ("Slow Roll Lv 7 (3v 3★)", "lvl 7"),
            ("Fast 8 (Carry 4v)", "Fast 8"),
            ("Fast 9 (Carry 5v)", "Fast 9"),
        ]:
            self.play_style_cb.addItem(ps_label, ps_data)
        init_ps = str(getattr(self.cfg, "play_style_override", "auto") or "auto")
        init_ps_idx = self.play_style_cb.findData(init_ps)
        self.play_style_cb.setCurrentIndex(init_ps_idx if init_ps_idx >= 0 else 0)
        self.play_style_cb.currentIndexChanged.connect(self._on_play_style_changed)
        r_style.addWidget(lbl_style)
        r_style.addWidget(self.play_style_cb, 1)
        pl.addLayout(r_style)

        r_eco = QHBoxLayout()
        r_eco.addWidget(QLabel(tr(self.cfg.language, "eco")), 1)
        self.eco_spin = QSpinBox()
        self.eco_spin.setRange(0, 100)
        self.eco_spin.setSingleStep(10)
        self.eco_spin.setValue(self.cfg.eco_threshold)
        self.eco_spin.setFixedWidth(68)
        self.eco_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.eco_spin.valueChanged.connect(self._on_eco_changed)
        r_eco.addWidget(self.eco_spin)
        pl.addLayout(r_eco)

        r_spd = QHBoxLayout()
        r_spd.addWidget(QLabel(tr(self.cfg.language, "roll_speed")), 1)
        self.roll_spd_val = QLabel(f"{self.cfg.roll_delay_ms / 1000:.2f} s")
        self.roll_spd_val.setStyleSheet("font-size: 12px; font-weight: 700; color: #E2E8F0;")
        r_spd.addWidget(self.roll_spd_val)
        pl.addLayout(r_spd)

        self.roll_slider = QSlider(Qt.Orientation.Horizontal)
        self.roll_slider.setRange(300, 2000)
        self.roll_slider.setValue(max(300, min(2000, int(self.cfg.roll_delay_ms))))
        self.roll_slider.valueChanged.connect(self._on_roll_delay_changed)
        pl.addWidget(self.roll_slider)
        lay.addWidget(param_card)

        # Card 5: 3 Pill Toggle Switches (matches screenshot exact order!)
        tog_card = QFrame()
        tog_card.setObjectName("glass_card")
        tl = QVBoxLayout(tog_card)
        tl.setContentsMargins(13, 9, 13, 9)
        tl.setSpacing(6)

        self.row_auto_roll = ToggleRow(f"Tự đổi shop [{self.cfg.hotkey_roll.upper()}]", self.cfg.auto_roll_eco)
        self.row_auto_roll.switch.toggled.connect(self._on_auto_roll_chk)
        tl.addWidget(self.row_auto_roll)

        self.row_overlay = ToggleRow(f"Hiện bảng HUD [{self.cfg.hotkey_overlay.upper()}]", self.cfg.show_overlay_on_start)
        self.row_overlay.switch.toggled.connect(self._on_overlay_chk)
        tl.addWidget(self.row_overlay)

        self.row_auto_roi = ToggleRow("Tự nhận Shop & Vàng (TFT)", self.cfg.auto_roi_standalone)
        self.row_auto_roi.switch.toggled.connect(self._on_auto_roi_chk)
        tl.addWidget(self.row_auto_roi)

        self.row_shadow_hud = ToggleRow(
            "Mũi tên Agent (Shadow HUD)",
            self.cfg.agent_shadow_hud,
            tooltip="Shadow Dry-Run HUD: vẽ mũi tên kế hoạch 26 thao tác Computer-Use lên sân TFT (0 click trong Safe Mode).",
        )
        self.row_shadow_hud.switch.toggled.connect(self._on_shadow_hud_chk)
        tl.addWidget(self.row_shadow_hud)

        self.row_agent_auto = ToggleRow(
            "🤖 Autoplay Agent (26 thao tác)",
            self.cfg.agent_autoplay_enabled and not self.cfg.safe_copilot_mode,
            tooltip="Bật tác tử tự chơi vòng kín 26 thao tác (Mua/Xếp bài/Ghép đồ/Lên cấp/Roll/Lõi/Nhặt đồ — chỉ hoạt động khi tắt Safe Mode).",
        )
        self.row_agent_auto.switch.toggled.connect(self._on_agent_auto_chk)
        tl.addWidget(self.row_agent_auto)
        lay.addWidget(tog_card)

        lay.addStretch()

        # Big Full-Width Action Buttons (identical cyan gradient + dark glass Xả Vàng)
        self.btn_auto = QPushButton(f"  BẮT ĐẦU AUTO  [{self.cfg.hotkey_auto.upper()}]")
        self.btn_auto.setIcon(make_svg_icon("play", "#061222", 15))
        self.btn_auto.setObjectName("primary_btn")
        self.btn_auto.setMinimumHeight(44)
        self.btn_auto.clicked.connect(self.runner.toggle_auto)
        lay.addWidget(self.btn_auto)

        self.btn_xa = QPushButton(f"  XẢ VÀNG  [{self.cfg.hotkey_xa.upper()}]")
        self.btn_xa.setIcon(make_svg_icon("bolt", "#7DD3FC", 15))
        self.btn_xa.setMinimumHeight(40)
        self.btn_xa.setStyleSheet(
            "QPushButton { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.16);"
            " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 13px; color: #F8FAFC; font-weight: 800; font-size: 12px; }"
            "QPushButton:hover { background: rgba(56,189,248,0.20); border-color: rgba(56,189,248,0.65); }"
        )
        self.btn_xa.clicked.connect(self.runner.toggle_xa)
        lay.addWidget(self.btn_xa)

        # Bottom 3-Button Row: HƯỚNG DẪN | CÀI ĐẶT | VI
        foot = QHBoxLayout()
        foot.setSpacing(7)
        btn_guide = QPushButton("HƯỚNG DẪN")
        btn_guide.setIcon(make_svg_icon("book", "#7DD3FC", 14))
        btn_guide.setMinimumHeight(34)
        btn_guide.clicked.connect(self.open_guide)

        btn_set = QPushButton("CÀI ĐẶT")
        btn_set.setIcon(make_svg_icon("settings", "#7DD3FC", 14))
        btn_set.setMinimumHeight(34)
        btn_set.clicked.connect(self.open_settings)

        btn_lang = QPushButton(self.cfg.language.upper())
        btn_lang.setFixedSize(56, 34)
        btn_lang.clicked.connect(self._switch_lang)
        foot.addWidget(btn_guide, 1)
        foot.addWidget(btn_set, 1)
        foot.addWidget(btn_lang)
        lay.addLayout(foot)

        return panel

    def _build_content_area(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(20, 16, 18, 12)
        lay.setSpacing(10)

        # Title Row
        hdr_row = QHBoxLayout()
        hdr = QLabel(tr(self.cfg.language, "target_comp"))
        hdr.setStyleSheet("font-size: 18px; font-weight: 900; color: #F8FAFC; letter-spacing: 0.6px;")
        hdr_row.addWidget(hdr)

        self.sel_count_lbl = QLabel("0 tướng")
        self.sel_count_lbl.setStyleSheet(
            "background: rgba(56,189,248,0.16); color: #7DD3FC; border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        hdr_row.addWidget(self.sel_count_lbl)
        hdr_row.addStretch()

        # Quick tools pills tucked cleanly on top-right
        self.btn_aug_advisor: Optional[QPushButton] = None
        for key, txt, cb in [
            ("board", "⬡ Sa bàn", self.open_board_panel),
            ("aug", "⚡ Lõi", self.open_augment_advisor),
            ("art", "👑 Cổ vật", self.open_artifact_advisor),
            ("scout", "🔭 Scout", self.runner.trigger_scout_7),
            ("copy", "📋 Copy mã", self._copy_team_code),
        ]:
            b = QPushButton(txt)
            b.setFixedHeight(27)
            if key == "aug":
                b.setToolTip("Mở Cố Vấn Lõi Nâng Cấp (So sánh 3 Lõi & Bảng Xếp Hạng Mùa 19)")
                b.setStyleSheet(
                    "QPushButton { padding: 2px 10px; font-size: 11px; border-radius: 9px; color: #FBBF24; }"
                    "QPushButton:hover { background: rgba(245,158,11,0.24); border-color: rgba(251,191,36,0.72); color: #FFFFFF; }"
                )
                self.btn_aug_advisor = b
            else:
                b.setStyleSheet("padding: 2px 10px; font-size: 11px; border-radius: 9px;")
            b.clicked.connect(cb)
            hdr_row.addWidget(b)
        lay.addLayout(hdr_row)

        # Row 1: Search | NHẬP MÃ | ĐỒNG BỘ ĐỘI HÌNH (cyan) | CẤU HÌNH GAME | BỎ CHỌN
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Tìm tướng hoặc mã...")
        self.search_edit.setFixedHeight(36)
        self.search_edit.textChanged.connect(self._rebuild_grid)
        row1.addWidget(self.search_edit, 2)

        btn_import = QPushButton("⬇ NHẬP MÃ")
        btn_import.setFixedHeight(36)
        btn_import.clicked.connect(self._import_code)
        row1.addWidget(btn_import)

        btn_sync = QPushButton("↻ ĐỒNG BỘ ĐỘI HÌNH")
        btn_sync.setObjectName("primary_btn")
        btn_sync.setFixedHeight(36)
        btn_sync.clicked.connect(self.sync_all_teams)
        row1.addWidget(btn_sync)

        btn_cfg = QPushButton("🎮 CẤU HÌNH GAME")
        btn_cfg.setFixedHeight(36)
        btn_cfg.clicked.connect(self._sync_game_cfg)
        row1.addWidget(btn_cfg)

        btn_clr = QPushButton("🗑 BỎ CHỌN")
        btn_clr.setFixedHeight(36)
        btn_clr.clicked.connect(self.clear_selection)
        row1.addWidget(btn_clr)
        lay.addLayout(row1)

        # Row 2: Đội hình: [Wide Dropdown] [CHỌN ĐỘI HÌNH (cyan)]
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        lbl_comp = QLabel("Đội hình:")
        lbl_comp.setStyleSheet("color: #38BDF8; font-weight: 700; font-size: 12px;")
        row2.addWidget(lbl_comp)

        self.comp_cb = QComboBox()
        self.comp_cb.setFixedHeight(36)
        self.comp_cb.currentIndexChanged.connect(self._on_comp_combo_changed)
        row2.addWidget(self.comp_cb, 1)

        btn_pick = QPushButton("⊞ CHỌN ĐỘI HÌNH")
        btn_pick.setObjectName("primary_btn")
        btn_pick.setFixedHeight(36)
        btn_pick.setMinimumWidth(148)
        btn_pick.clicked.connect(self.open_comp_picker)
        row2.addWidget(btn_pick)
        lay.addLayout(row2)

        # Row 2b: 1-Click Tier S Quick-Select Strip directly below Row 2
        self.tier_s_strip_frame = QFrame()
        self.tier_s_strip_frame.setObjectName("tier_s_strip")
        self.tier_s_strip_frame.setStyleSheet(
            "QFrame#tier_s_strip { background: rgba(245,158,11,0.08); border: 1px solid rgba(251,191,36,0.28);"
            " border-top: 1px solid rgba(253,224,71,0.40); border-radius: 11px; }"
        )
        ts_lay = QHBoxLayout(self.tier_s_strip_frame)
        ts_lay.setContentsMargins(10, 5, 10, 5)
        ts_lay.setSpacing(7)
        self.tier_s_title_lbl = QLabel("⭐ TIER S 19.2:")
        self.tier_s_title_lbl.setStyleSheet(
            "background: transparent; border: none; font-size: 11px; font-weight: 900; color: #FDE68A; letter-spacing: 0.4px;"
        )
        ts_lay.addWidget(self.tier_s_title_lbl)
        self.tier_s_pills_lay = QHBoxLayout()
        self.tier_s_pills_lay.setContentsMargins(0, 0, 0, 0)
        self.tier_s_pills_lay.setSpacing(6)
        ts_lay.addLayout(self.tier_s_pills_lay, 1)
        self.tier_s_strip_frame.setVisible(False)
        lay.addWidget(self.tier_s_strip_frame)

        # Row 2c: Compact Live Build-Plan Strip right below the Tier S pills
        self.plan_banner_frame = QFrame()
        self.plan_banner_frame.setObjectName("plan_banner")
        self.plan_banner_frame.setStyleSheet(
            "QFrame#plan_banner { background: rgba(14, 27, 50, 0.78); border: 1px solid rgba(56, 189, 248, 0.34);"
            " border-top: 1px solid rgba(253, 224, 71, 0.28); border-radius: 10px; }"
        )
        pb_lay = QHBoxLayout(self.plan_banner_frame)
        pb_lay.setContentsMargins(10, 6, 10, 6)
        pb_lay.setSpacing(6)
        self.plan_banner_lbl = QLabel(
            "📋 Kế hoạch: Chọn 1 đội hình Tier S ở trên (hoặc dropdown) để mở lộ trình 4 giai đoạn, mốc lên cấp & nhiệm vụ Mở Khóa Mùa 19."
        )
        self.plan_banner_lbl.setWordWrap(True)
        self.plan_banner_lbl.setStyleSheet("background: transparent; border: none; font-size: 11px; font-weight: 600; color: #E0F2FE;")
        self._last_plan_banner_text = self.plan_banner_lbl.text()
        pb_lay.addWidget(self.plan_banner_lbl, 1)
        lay.addWidget(self.plan_banner_frame)

        # Row 3: Lọc bậc: [Tất cả] (1) (2) (3) (4) (5) (7) | Tộc/Hệ: [Dropdown] [+ Chọn hệ]
        row3 = QHBoxLayout()
        row3.setSpacing(6)
        lbl_cost = QLabel("Lọc bậc:")
        lbl_cost.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
        row3.addWidget(lbl_cost)

        self._cost_btns: Dict[int, QPushButton] = {}
        for cost, txt in [(0, "Tất cả"), (1, "1"), (2, "2"), (3, "3"), (4, "4"), (5, "5"), (7, "7")]:
            b = QPushButton(txt)
            b.setCheckable(True)
            b.setChecked(cost == 0)
            b.setFixedHeight(28)
            if cost != 0:
                b.setFixedWidth(34)
            else:
                b.setFixedWidth(64)
            b.clicked.connect(lambda _c, cv=cost: self._set_cost_filter(cv))
            self._cost_btns[cost] = b
            row3.addWidget(b)
        self._style_cost_pills()

        row3.addSpacing(8)
        lbl_tr = QLabel("Tộc/Hệ:")
        lbl_tr.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
        row3.addWidget(lbl_tr)

        self.trait_cb = QComboBox()
        self.trait_cb.setFixedHeight(30)
        self.trait_cb.setMinimumWidth(148)
        self.trait_cb.addItem(tr(self.cfg.language, "all_traits"))
        self.trait_cb.currentIndexChanged.connect(self._rebuild_grid)
        row3.addWidget(self.trait_cb, 1)

        btn_pick_trait = QPushButton("+ Chọn hệ")
        btn_pick_trait.setFixedHeight(30)
        btn_pick_trait.clicked.connect(self._select_current_trait)
        row3.addWidget(btn_pick_trait)
        lay.addLayout(row3)

        # Main Champion Scroll Grid (open dark canvas with crisp 6-column tinted cards)
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_host.setStyleSheet("background: transparent;")
        self.grid_host_lay = QVBoxLayout(self.grid_host)
        self.grid_host_lay.setContentsMargins(0, 4, 6, 8)
        self.grid_host_lay.setSpacing(12)
        self.grid_scroll.setWidget(self.grid_host)
        lay.addWidget(self.grid_scroll, 1)

        # Compact collapsible status / log bar at very bottom
        log_hdr = QHBoxLayout()
        self.last_log_lbl = QLabel("Hệ thống đã sẵn sàng.")
        self.last_log_lbl.setTextFormat(Qt.TextFormat.PlainText)
        self.last_log_lbl.setStyleSheet("font-size: 11px; color: #94A3B8;")
        log_hdr.addWidget(self.last_log_lbl, 1)

        self.btn_toggle_log = QPushButton("Nhật ký ▲")
        self.btn_toggle_log.setFixedHeight(22)
        self.btn_toggle_log.setStyleSheet("padding: 1px 8px; font-size: 10px; border-radius: 7px;")
        self.btn_toggle_log.clicked.connect(self._toggle_log_console)
        log_hdr.addWidget(self.btn_toggle_log)
        lay.addLayout(log_hdr)

        self.log_console = QTextEdit()
        self.log_console.setObjectName("log_console")
        self.log_console.setReadOnly(True)
        self.log_console.document().setMaximumBlockCount(1500)
        self.log_console.setFixedHeight(96)
        self.log_console.setVisible(False)
        lay.addWidget(self.log_console)

        return content

    def _toggle_log_console(self) -> None:
        vis = not self.log_console.isVisible()
        self.log_console.setVisible(vis)
        self.btn_toggle_log.setText("Nhật ký ▼" if vis else "Nhật ký ▲")

    def _style_cost_pills(self) -> None:
        for c, b in self._cost_btns.items():
            if b.isChecked():
                b.setStyleSheet(
                    "QPushButton { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #2DD4BF, stop:1 #38BDF8);"
                    " color: #05131F; border: none; border-radius: 14px; font-weight: 800; font-size: 11px; padding: 0px; }"
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: rgba(255,255,255,0.06); color: #CBD5E1; border: 1px solid rgba(255,255,255,0.12);"
                    " border-radius: 14px; font-weight: 700; font-size: 11px; padding: 0px; }"
                    "QPushButton:hover { border-color: rgba(56,189,248,0.65); color: #FFFFFF; }"
                )

    # ---- Signals & Data Loading ----
    def _connect_signals(self) -> None:
        self.runner.log_signal.connect(self.append_log)
        self.runner.status_signal.connect(self._on_status_update)
        self.runner.riot_status_signal.connect(self._on_riot_status)
        self.runner.pool_hud_signal.connect(self._on_pool_hud_update)
        self.runner.augment_hud_signal.connect(self._on_augment_hud_update)
        self.runner.board_scan_signal.connect(self._on_board_scanned)
        self.runner.ghost_board_signal.connect(self._on_ghost_board_update)
        self.runner.teamplanner_changed_signal.connect(self._on_teamplanner_saved)
        self.runner.hotkey_action_signal.connect(self._on_hotkey_ui_action)
        if hasattr(self.runner, "auto_pivot_signal"):
            self.runner.auto_pivot_signal.connect(self._on_auto_pivot)
        if hasattr(self.runner, "foreground_signal"):
            self.runner.foreground_signal.connect(self._on_foreground_changed)
        if hasattr(self.runner, "step_guide_signal"):
            self.runner.step_guide_signal.connect(self._on_step_guide_update)
        self.icons_ready_signal.connect(self._on_icons_downloaded)
        self.sync_done_signal.connect(self._on_sync_done)
        self.comp_details_ready_signal.connect(self._on_comp_details_ready)
        self.comp_picker_sync_done_signal.connect(self._on_comp_picker_sync_done)

    def initialize_data_async(self) -> None:
        self.append_log(f"🌐 Đang đồng bộ MetaTFT Mùa {self.cfg.season} & Đội hình trong game...")

        def _worker() -> None:
            ok, msg = self.db.load_or_sync(force_online=False)
            self.sync_done_signal.emit(ok, msg)
            if ok:
                dl = self.db.prefetch_icons(max_workers=8)
                self.runner.reload_vision_templates()
                self.icons_ready_signal.emit(dl)

        threading.Thread(target=_worker, daemon=True).start()

    def sync_all_teams(self) -> None:
        self.append_log(f"🔄 Đang đồng bộ mới MetaTFT Mùa {self.cfg.season} + Riot Team Planner...")

        def _worker() -> None:
            ok, msg = self.db.load_or_sync(force_online=True)
            self.sync_done_signal.emit(ok, msg)
            if ok:
                dl = self.db.prefetch_icons(max_workers=8)
                self.runner.reload_vision_templates()
                self.icons_ready_signal.emit(dl)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_sync_done(self, ok: bool, msg: str) -> None:
        if self._closing:
            return
        self.append_log(f"{'✅' if ok else '⚠️'} {msg}")
        self.runner.augment_advisor.rebuild_index()

        self.trait_cb.blockSignals(True)
        self.trait_cb.clear()
        self.trait_cb.addItem(tr(self.cfg.language, "all_traits"))
        for t in self.db.all_traits_vi:
            self.trait_cb.addItem(t)
        self.trait_cb.blockSignals(False)

        ingame = self.runner.riot.sync_ingame_team_plans(self.cfg.custom_yaml_path)
        for ig in ingame:
            closest = self.db.match_closest_meta_comp(ig.champs)
            if closest:
                ig.items = dict(closest.items)
                ig.avg_place = closest.avg_place
                ig.play_style = closest.play_style
                ig.cluster_id = closest.cluster_id
                ig.cluster_key = closest.cluster_key
        self.all_teams = _order_teams_tier_s_first(ingame + list(self.db.comps))

        self._populate_comp_dropdown()
        self._rebuild_grid()

        if self.floating_overlay:
            self.floating_overlay.set_teams_list(self.all_teams)
        if self.augment_dialog is not None:
            self.augment_dialog.refresh_augment_index()

    def _on_icons_downloaded(self, count: int) -> None:
        if self._closing:
            return
        if count > 0:
            self.append_log(f"🖼️ Đã tải {count} ảnh tướng & trang bị Set {self.cfg.season}.")
        for card in self._cards.values():
            card.refresh_pixmap()
        if self.floating_overlay:
            self.floating_overlay.refresh_target_strip(force=True)

    def _populate_comp_dropdown(self) -> None:
        self.all_teams = _order_teams_tier_s_first(self.all_teams)
        self.comp_cb.blockSignals(True)
        self.comp_cb.clear()
        self.comp_cb.addItem(tr(self.cfg.language, "select_comp_placeholder"), None)
        s_rank_counter = 0
        matched_idx = -1
        for idx, comp in enumerate(self.all_teams):
            if _is_tier_s_comp(comp):
                s_rank_counter += 1
                rank = _get_tier_s_rank(comp, s_rank_counter)
                label = f"⭐ [S#{rank}] {comp.title} ({len(comp.champs)} tướng)  •  {comp.avg_place}  •  {comp.play_style}"
            else:
                label = f"[{comp.tier}] {comp.title} ({len(comp.champs)} tướng)  •  {comp.avg_place}"
            self.comp_cb.addItem(label, comp)
            if matched_idx < 0 and _comps_equal(self.active_comp, comp):
                matched_idx = idx
        if matched_idx >= 0:
            self.active_team_idx = matched_idx
            self.comp_cb.setCurrentIndex(matched_idx + 1)
        self.comp_cb.blockSignals(False)
        self._rebuild_tier_s_strip()

    def _rebuild_tier_s_strip(self) -> None:
        while self.tier_s_pills_lay.count():
            item = self.tier_s_pills_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._tier_s_pills.clear()
        self._last_tier_s_active_idx = -2

        tier_s_comps = [c for c in self.all_teams if _is_tier_s_comp(c)][:3]
        if not tier_s_comps:
            self.tier_s_strip_frame.setVisible(False)
            return

        self.tier_s_strip_frame.setVisible(True)
        for idx, comp in enumerate(tier_s_comps, start=1):
            rank = _get_tier_s_rank(comp, idx)
            avg_clean = str(getattr(comp, "avg_place", "") or f"{getattr(comp, 'avg_num', 4.20):.2f}").lstrip("#").strip()
            btn = QPushButton(f"⭐ S#{rank} {comp.title} • {avg_clean}")
            btn.setFixedHeight(28)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(_TIER_S_PILL_INACTIVE_QSS)

            top4_s, win_s, unlock_s = _extract_comp_meta_stats(comp)
            stat_bits = [f"Avg {comp.avg_place}"]
            if top4_s:
                stat_bits.append(f"Top 4: {top4_s}")
            if win_s:
                stat_bits.append(f"Win: {win_s}")
            elif getattr(comp, "count", 0):
                stat_bits.append(f"{int(comp.count):,} trận")
            tt_lines = [
                f"<b>⭐ S#{rank} {html.escape(comp.title)}</b>",
                f"Lối chơi: <b>{html.escape(str(comp.play_style))}</b>  •  {' • '.join(html.escape(b) for b in stat_bits)}",
            ]
            if unlock_s:
                tt_lines.append(f"<span style='color:#FDE68A;'>🔓 Mở khóa Mùa 19: {html.escape(unlock_s)}</span>")
            else:
                tt_lines.append("<span style='color:#7DD3FC;'>Bấm 1 click để khóa bài, BIS & lộ trình 4 giai đoạn</span>")
            btn.setToolTip("<br/>".join(tt_lines))
            btn.clicked.connect(lambda _c, cp=comp: self.apply_comp(cp))
            self.tier_s_pills_lay.addWidget(btn)
            self._tier_s_pills.append((comp, btn, rank))

        self.tier_s_pills_lay.addStretch()
        self._refresh_tier_s_pill_highlight()

    def _refresh_tier_s_pill_highlight(self) -> None:
        active_idx = -1
        for i, (comp, _btn, _rank) in enumerate(self._tier_s_pills):
            if _comps_equal(self.active_comp, comp):
                active_idx = i
                break
        if active_idx == self._last_tier_s_active_idx:
            return
        self._last_tier_s_active_idx = active_idx
        for i, (_comp, btn, _rank) in enumerate(self._tier_s_pills):
            btn.setStyleSheet(_TIER_S_PILL_ACTIVE_QSS if i == active_idx else _TIER_S_PILL_INACTIVE_QSS)

    def _find_tier_s_rank_for_comp(self, comp: Optional[MetaComp]) -> int:
        if comp is None or not _is_tier_s_comp(comp):
            return 0
        for p_comp, _btn, rank in self._tier_s_pills:
            if _comps_equal(p_comp, comp):
                return rank
        s_cnt = 0
        for c in self.all_teams:
            if _is_tier_s_comp(c):
                s_cnt += 1
                if _comps_equal(c, comp):
                    return _get_tier_s_rank(c, s_cnt)
        return _get_tier_s_rank(comp, 1)

    def _set_plan_banner_text(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean == self._last_plan_banner_text:
            return
        self._last_plan_banner_text = clean
        self.plan_banner_lbl.setText(clean)

    def _refresh_plan_banner_from_comp(self, comp: Optional[MetaComp]) -> None:
        rank = self._find_tier_s_rank_for_comp(comp)
        live_guide: Optional[Dict[str, Any]] = None
        if comp is not None:
            for getter in ("get_step_guide", "get_active_step_guide"):
                fn = getattr(self.runner, getter, None)
                if callable(fn):
                    try:
                        res = fn()
                        if isinstance(res, dict) and res:
                            live_guide = res
                            break
                    except Exception:
                        pass
        txt = _format_plan_banner(comp, self.db, rank=rank, guide=live_guide)
        self._set_plan_banner_text(txt)

    def _on_step_guide_update(self, guide: Any) -> None:
        if not isinstance(guide, dict) or not guide:
            self._has_live_step_guide = False
            self._refresh_plan_banner_from_comp(self.active_comp)
            return
        self._has_live_step_guide = True
        rank = self._find_tier_s_rank_for_comp(self.active_comp)
        txt = _format_plan_banner(self.active_comp, self.db, rank=rank, guide=guide)
        self._set_plan_banner_text(txt)

    # ---- Champion Grid ----
    def _set_cost_filter(self, cost: int) -> None:
        self.cost_filter = cost
        for c, b in self._cost_btns.items():
            b.setChecked(c == cost)
        self._style_cost_pills()
        self._rebuild_grid()

    def _rebuild_grid(self) -> None:
        while self.grid_host_lay.count():
            item = self.grid_host_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._cards.clear()
        self._card_pool_cache.clear()

        if not self.db.champions:
            lbl = QLabel("⏳ Đang nạp danh sách tướng MetaTFT...")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("padding: 40px; color: #94A3B8;")
            self.grid_host_lay.addWidget(lbl)
            return

        q = strip_accents(self.search_edit.text().strip()).lower()
        trait_sel = self.trait_cb.currentText() if self.trait_cb.currentIndex() > 0 else ""

        grouped: Dict[int, List[ChampionInfo]] = {}
        for info in sorted(self.db.champions.values(), key=lambda c: (c.cost, c.name)):
            tier_bucket = info.cost if info.cost in (1, 2, 3, 4, 5, 7) else (5 if info.cost == 6 else 1)
            if self.cost_filter and tier_bucket != self.cost_filter:
                continue
            if trait_sel and trait_sel not in info.traits:
                continue
            if q and not q.startswith("02"):
                hay = strip_accents(f"{info.name} {info.en_name} {' '.join(info.traits)}").lower()
                if q not in hay:
                    continue
            grouped.setdefault(tier_bucket, []).append(info)

        cols = 6
        for tier in sorted(grouped.keys()):
            champs = grouped[tier]
            sec = QWidget()
            sl = QVBoxLayout(sec)
            sl.setContentsMargins(0, 2, 0, 6)
            sl.setSpacing(8)

            shdr = QHBoxLayout()
            cc = COST_COLORS.get(tier, "#38BDF8")
            t_lbl = QLabel(f"TƯỚNG BẬC {tier}")
            t_lbl.setStyleSheet(f"font-size: 12px; font-weight: 900; color: {cc}; letter-spacing: 0.6px;")
            shdr.addWidget(t_lbl)
            shdr.addStretch()

            sel_btn = QPushButton("Chọn hết")
            sel_btn.setFixedHeight(22)
            sel_btn.setStyleSheet("padding: 1px 9px; font-size: 10px; border-radius: 7px;")
            sel_btn.clicked.connect(lambda _c, clist=champs: self._toggle_group(clist))
            shdr.addWidget(sel_btn)
            sl.addLayout(shdr)

            grid = QGridLayout()
            grid.setSpacing(10)
            grid.setAlignment(Qt.AlignmentFlag.AlignLeft)
            for idx, info in enumerate(champs):
                card = ChampionCard(info, self.db, self.sound, selected=(info.key in self.selected_champs))
                card.toggled.connect(self._on_champ_toggled)
                grid.addWidget(card, idx // cols, idx % cols)
                self._cards[info.key] = card
            sl.addLayout(grid)
            self.grid_host_lay.addWidget(sec)

        self.grid_host_lay.addStretch()

    def _on_champ_toggled(self, ck: str, is_sel: bool) -> None:
        if is_sel:
            self.selected_champs.add(ck)
        else:
            self.selected_champs.discard(ck)
        self._sync_selection_to_runner()

    def _toggle_group(self, champs: List[ChampionInfo]) -> None:
        keys = [c.key for c in champs]
        all_sel = all(k in self.selected_champs for k in keys)
        for k in keys:
            if all_sel:
                self.selected_champs.discard(k)
            else:
                self.selected_champs.add(k)
            if k in self._cards:
                self._cards[k].set_selected(not all_sel)
        self._sync_selection_to_runner()

    def _select_current_trait(self) -> None:
        if self.trait_cb.currentIndex() <= 0:
            self.append_log("ℹ️ Hãy chọn 1 Tộc/Hệ ở ô lọc trước khi bấm + Chọn hệ.")
            return
        trait = self.trait_cb.currentText()
        added = 0
        for ck, info in self.db.champions.items():
            if trait in info.traits:
                self.selected_champs.add(ck)
                if ck in self._cards:
                    self._cards[ck].set_selected(True)
                added += 1
        self._sync_selection_to_runner()
        self.append_log(f"✅ Đã chọn {added} tướng thuộc hệ [{trait}].")

    def clear_selection(self) -> None:
        self.selected_champs.clear()
        self.active_comp = None
        self._has_live_step_guide = False
        for card in self._cards.values():
            card.set_selected(False)
        self.comp_cb.blockSignals(True)
        self.comp_cb.setCurrentIndex(0)
        self.comp_cb.blockSignals(False)
        self._refresh_tier_s_pill_highlight()
        self._refresh_plan_banner_from_comp(None)
        self._sync_selection_to_runner()
        if self.augment_dialog is not None:
            self.augment_dialog.set_active_comp(None)

    def _apply_comp_ui_state(self, comp: MetaComp) -> List[str]:
        """Synchronize MainWindow cards, dropdown, and selection counter for `comp`."""
        self.active_comp = comp
        self.selected_champs = {c for c in comp.champs if c in self.db.champions} or set(comp.champs)
        for ck, card in self._cards.items():
            card.set_selected(ck in self.selected_champs)

        comp_ck = str(getattr(comp, "cluster_key", "") or "").strip()
        match_idx = -1
        for idx, t in enumerate(self.all_teams):
            if t is comp:
                match_idx = idx
                break
        if match_idx < 0 and comp_ck:
            first_ck_idx = -1
            for idx, t in enumerate(self.all_teams):
                if str(getattr(t, "cluster_key", "") or "").strip() == comp_ck:
                    if first_ck_idx < 0:
                        first_ck_idx = idx
                    if getattr(t, "source", "") == getattr(comp, "source", ""):
                        match_idx = idx
                        break
            if match_idx < 0:
                match_idx = first_ck_idx
        if match_idx < 0:
            for idx, t in enumerate(self.all_teams):
                if t.title == comp.title:
                    match_idx = idx
                    break
        if match_idx >= 0:
            self.active_team_idx = match_idx
            self.comp_cb.blockSignals(True)
            self.comp_cb.setCurrentIndex(match_idx + 1)
            self.comp_cb.blockSignals(False)

        sorted_targets = sorted(
            self.selected_champs,
            key=lambda k: (self.db.champions[k].cost if k in self.db.champions else 9, k),
        )
        self.sel_count_lbl.setText(f"{len(sorted_targets)} tướng")
        return sorted_targets

    def apply_comp(self, comp: MetaComp) -> None:
        self._has_live_step_guide = False
        sorted_targets = self._apply_comp_ui_state(comp)
        # runner.set_targets() already performs deduplicated _ensure_comp_details_loaded() + signal refreshes
        self.runner.set_targets(sorted_targets, self.active_comp)
        if self.floating_overlay:
            self.floating_overlay.update_targets(sorted_targets, self.active_comp)
        self._refresh_tier_s_pill_highlight()
        self._refresh_plan_banner_from_comp(comp)
        if self.augment_dialog is not None:
            self.augment_dialog.set_active_comp(comp)
        self.append_log(f"🎯 Đã chọn đội hình: {comp.title} ({len(self.selected_champs)} tướng • {comp.play_style} • {comp.avg_place})")

    def _on_auto_pivot(self, comp: MetaComp) -> None:
        """Update UI selection/banner when BotRunner.apply_pivoted_comp() already updated runner & ghost board."""
        if self._closing or comp is None:
            return
        sorted_targets = self._apply_comp_ui_state(comp)
        if self.floating_overlay:
            self.floating_overlay.update_targets(sorted_targets, self.active_comp)
        self._refresh_tier_s_pill_highlight()
        self._refresh_plan_banner_from_comp(comp)
        if self.augment_dialog is not None:
            self.augment_dialog.set_active_comp(comp)

    def _on_comp_details_ready(self, comp: MetaComp) -> None:
        if self._closing:
            return
        if self.active_comp is comp:
            self.runner.refresh_ghost_board()
            if not self._has_live_step_guide:
                self._refresh_plan_banner_from_comp(comp)
            if self.floating_overlay:
                self.floating_overlay.update_active_comp(comp)
            if self.augment_dialog is not None:
                self.augment_dialog.set_active_comp(comp)

    def _sync_selection_to_runner(self) -> None:
        sorted_targets = sorted(
            self.selected_champs,
            key=lambda k: (self.db.champions[k].cost if k in self.db.champions else 9, k),
        )
        self.sel_count_lbl.setText(f"{len(sorted_targets)} tướng")
        self.runner.set_targets(sorted_targets, self.active_comp)
        if self.floating_overlay:
            self.floating_overlay.update_targets(sorted_targets, self.active_comp)

    def _on_comp_combo_changed(self, idx: int) -> None:
        if idx <= 0:
            return
        comp = self.comp_cb.itemData(idx)
        if isinstance(comp, MetaComp):
            self.apply_comp(comp)
        elif idx - 1 < len(self.all_teams):
            self.apply_comp(self.all_teams[idx - 1])

    def _import_code(self) -> None:
        raw = self.search_edit.text().strip() or QGuiApplication.clipboard().text().strip()
        champs = self.db.decode_team_code(raw)
        if not champs:
            self.append_log("❌ Mã không hợp lệ hoặc không tìm thấy tướng nào khớp!")
            return
        matched = self.db.match_closest_meta_comp(champs)
        custom = MetaComp(
            title=f"Mã Đội Hình ({len(champs)} tướng)",
            champs=champs,
            play_style=matched.play_style if matched else "Custom",
            avg_place=matched.avg_place if matched else "—",
            items=dict(matched.items) if matched else {},
            cluster_id=matched.cluster_id if matched else "",
            cluster_key=matched.cluster_key if matched else "",
            source="code",
        )
        self.search_edit.clear()
        self.apply_comp(custom)

    def _copy_team_code(self) -> None:
        if not self.selected_champs:
            self.append_log("⚠️ Chưa chọn tướng để xuất mã Team Planner.")
            return
        code = self.db.encode_team_code(list(self.selected_champs))
        QGuiApplication.clipboard().setText(code)
        self.append_log(f"📋 Đã copy mã Team Planner: {code}")

    def _sync_game_cfg(self) -> None:
        info = self.runner.riot.read_game_display_settings()
        res = info.get("resolution")
        if res:
            if self.res_cb.findText(res) < 0:
                self.res_cb.addItem(res)
            self.res_cb.setCurrentText(res)
            mode_lbl = info.get("mode_label", "")
            self.append_log(f"🎮 Đã đồng bộ cấu hình {info.get('source', 'game')}: {res} • {mode_lbl}")
            if not info.get("overlay_compatible", True):
                self.append_log("⚠️ Game đang để Exclusive Fullscreen — hãy đổi sang Không Viền (Borderless) hoặc Cửa sổ để hiện Overlay!")
        else:
            win = self.runner.roi.find_tft_window()
            rstr = f"{win['width']}x{win['height']}"
            if self.res_cb.findText(rstr) < 0:
                self.res_cb.addItem(rstr)
            self.res_cb.setCurrentText(rstr)
            self.append_log(f"🎯 Đã căn độ phân giải theo cửa sổ TFT: {rstr}")

    def _relaunch_admin(self) -> None:
        if relaunch_as_admin():
            self.close()
        else:
            self.append_log("⚠️ Không thể khởi chạy lại quyền Administrator (người dùng đã hủy UAC).")

    def _on_teamplanner_saved(self) -> None:
        self.append_log("✨ Phát hiện bạn vừa lưu CHUẨN BỊ ĐỘI HÌNH trong TFT Standalone — đang tự đồng bộ...")
        self._on_sync_done(True, f"Đã cập nhật đội hình trong game (Mùa {self.cfg.season}).")

    # ---- Sidebar Callbacks ----
    def _on_safe_mode_toggled(self, checked: bool) -> None:
        if not checked:
            reply = QMessageBox.warning(
                self,
                "⚠️ Mở khóa chế độ Auto (Có thao tác chuột/phím)",
                "Tắt Safe Co-Pilot sẽ mở khóa các tính năng tự bấm chuột & bàn phím (F2 Auto mua, F3 Xả vàng, F4 Tự roll, F10 Đảo bài).\n\n"
                "Riot Games cấm phần mềm tự động hóa và Vanguard có thể phát hiện input tổng hợp dẫn đến khóa tài khoản.\n\n"
                "Bạn có chắc chắn muốn tắt Safe Co-Pilot không?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.row_safe_mode.switch.blockSignals(True)
                self.row_safe_mode.switch.setChecked(True)
                self.row_safe_mode.switch.blockSignals(False)
                return
        self.runner.set_safe_copilot_mode(checked)
        self._apply_safe_mode_ui(checked)

    def _on_dnd_mode_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        if hasattr(self.runner, "set_dnd_mode"):
            self.runner.set_dnd_mode(enabled)
        else:
            self.cfg.dnd_mode = enabled
            self.cfg.save()
            self.append_log(
                "🌙 Đã BẬT Không làm phiền (DND): tự ẩn Overlay/HUD, tắt âm & chặn phím tắt khi làm việc ngoài TFT."
                if enabled
                else "☀️ Đã TẮT Không làm phiền (DND): Overlay/HUD hoạt động bình thường."
            )
        self._apply_dnd_state(enabled)

    def _sync_board_dialog_dnd(self) -> None:
        suppress = bool(self.cfg.dnd_mode and not (self._last_is_tft_fg or self._last_is_app_fg))
        if self.board_dialog is not None:
            if suppress:
                if self.board_dialog.isVisible():
                    self._board_dialog_dnd_hidden = True
                    self.board_dialog.hide()
            elif self._board_dialog_dnd_hidden:
                self._board_dialog_dnd_hidden = False
                prev_no_act = self.board_dialog.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                self.board_dialog.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
                self.board_dialog.show()
                self.board_dialog.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, prev_no_act)

        if self.augment_dialog is not None:
            if suppress:
                if self.augment_dialog.isVisible():
                    self._augment_dialog_dnd_hidden = True
                    self.augment_dialog.hide()
            elif self._augment_dialog_dnd_hidden:
                self._augment_dialog_dnd_hidden = False
                prev_no_act = self.augment_dialog.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                self.augment_dialog.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
                self.augment_dialog.show()
                self.augment_dialog.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, prev_no_act)

    @staticmethod
    def _set_dialog_stay_on_top(dlg: Optional[QWidget], stay_on_top: bool) -> None:
        if dlg is None:
            return
        want = bool(stay_on_top)
        has_flag = bool(dlg.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        if has_flag == want:
            return
        was_visible = dlg.isVisible()
        dlg.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, want)
        if was_visible:
            prev_no_act = dlg.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            dlg.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            dlg.show()
            dlg.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, prev_no_act)

    def _apply_dnd_state(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.cfg.dnd_mode = enabled
        self.sound.dnd_muted = bool(self.cfg.dnd_mode and not (self._last_is_tft_fg or self._last_is_app_fg))
        if hasattr(self, "row_dnd_mode") and self.row_dnd_mode.switch.isChecked() != enabled:
            self.row_dnd_mode.switch.blockSignals(True)
            self.row_dnd_mode.switch.setChecked(enabled)
            self.row_dnd_mode.switch.blockSignals(False)
        if self._tray_dnd_act is not None and self._tray_dnd_act.isChecked() != enabled:
            self._tray_dnd_act.blockSignals(True)
            self._tray_dnd_act.setChecked(enabled)
            self._tray_dnd_act.blockSignals(False)
        if self.hud_manager and hasattr(self.hud_manager, "set_dnd_mode"):
            self.hud_manager.set_dnd_mode(enabled)
        stay_on_top = not enabled
        if enabled:
            self._sync_board_dialog_dnd()
            self._set_dialog_stay_on_top(self.board_dialog, stay_on_top)
            self._set_dialog_stay_on_top(self.augment_dialog, stay_on_top)
        else:
            self._set_dialog_stay_on_top(self.board_dialog, stay_on_top)
            self._set_dialog_stay_on_top(self.augment_dialog, stay_on_top)
            self._sync_board_dialog_dnd()
        if self.floating_overlay:
            if hasattr(self.floating_overlay, "set_dnd_visual"):
                self.floating_overlay.set_dnd_visual(enabled)
            if hasattr(self.floating_overlay, "set_foreground_state"):
                self.floating_overlay.set_foreground_state(
                    self._last_is_tft_fg,
                    self._last_is_app_fg,
                    enabled,
                )

    def _on_foreground_changed(self, is_tft_fg: bool, is_app_fg: bool) -> None:
        self._last_is_tft_fg = bool(is_tft_fg)
        self._last_is_app_fg = bool(is_app_fg)
        self.sound.dnd_muted = bool(self.cfg.dnd_mode and not (self._last_is_tft_fg or self._last_is_app_fg))
        if self.hud_manager and hasattr(self.hud_manager, "set_foreground"):
            self.hud_manager.set_foreground(self._last_is_tft_fg, self._last_is_app_fg)
        self._sync_board_dialog_dnd()
        if self.floating_overlay and hasattr(self.floating_overlay, "set_foreground_state"):
            self.floating_overlay.set_foreground_state(
                self._last_is_tft_fg,
                self._last_is_app_fg,
                self.cfg.dnd_mode,
            )

    def _apply_safe_mode_ui(self, safe: bool) -> None:
        self._last_auto_btn_visual = None
        self._last_xa_btn_visual = None
        self._last_status_badge = None
        if safe:
            self.ed_tag.setText("🛡️ SAFE CO-PILOT  •  CHỈ ĐỌC (0 INPUT)")
            self.ed_tag.setStyleSheet("font-size: 10px; font-weight: 900; color: #34D399; letter-spacing: 0.6px;")
            self.btn_auto.setEnabled(False)
            self.btn_auto.setText("🛡️ ĐÃ KHÓA AUTO (SAFE MODE)")
            self.btn_auto.setStyleSheet(
                "QPushButton { background: rgba(16,185,129,0.14); color: #6EE7B7;"
                " border: 1px solid rgba(52,211,153,0.45); border-radius: 13px; font-weight: 800; font-size: 11px; }"
            )
            self.btn_xa.setEnabled(False)
            self.btn_xa.setText("🛡️ ĐÃ KHÓA XẢ VÀNG (SAFE MODE)")
            self.btn_xa.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.03); color: #64748B;"
                " border: 1px solid rgba(255,255,255,0.08); border-radius: 13px; font-weight: 700; font-size: 11px; }"
            )
            self.row_auto_roll.setEnabled(False)
            self.row_agent_auto.setEnabled(False)
            self.row_agent_auto.switch.setChecked(False)
            self.row_auto_accept.setEnabled(False)
            self.row_auto_match.setEnabled(False)
            self.status_lbl.setText(f"🛡️ SAFE CO-PILOT  •  ECO {self.cfg.eco_threshold}")
        else:
            self.ed_tag.setText("⚠️ AUTO MODE  •  ĐÃ MỞ KHÓA INPUT")
            self.ed_tag.setStyleSheet("font-size: 10px; font-weight: 900; color: #FBBF24; letter-spacing: 0.6px;")
            self.btn_auto.setEnabled(True)
            self.btn_auto.setStyleSheet("")
            self.btn_auto.setObjectName("primary_btn")
            self.btn_auto.setText(f"  BẮT ĐẦU AUTO  [{self.cfg.hotkey_auto.upper()}]")
            self.btn_auto.style().unpolish(self.btn_auto)
            self.btn_auto.style().polish(self.btn_auto)
            self.btn_xa.setEnabled(True)
            self.btn_xa.setText(f"  XẢ VÀNG  [{self.cfg.hotkey_xa.upper()}]")
            self.btn_xa.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.16);"
                " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 13px; color: #F8FAFC; font-weight: 800; font-size: 12px; }"
                "QPushButton:hover { background: rgba(56,189,248,0.20); border-color: rgba(56,189,248,0.65); }"
            )
            self.row_auto_roll.setEnabled(True)
            self.row_agent_auto.setEnabled(True)
            self.row_auto_accept.setEnabled(True)
            self.row_auto_match.setEnabled(True)
            self.status_lbl.setText(f"VÀNG --  •  ECO {self.cfg.eco_threshold}")

        if self.floating_overlay:
            self.floating_overlay.set_safe_mode_visual(safe)

    def _refresh_hotkey_labels(self) -> None:
        """Refresh hotkey labels in MainWindow and FloatingOverlay without overwriting Safe Mode locks."""
        if hasattr(self, "row_auto_roll") and hasattr(self.row_auto_roll, "lbl"):
            self.row_auto_roll.lbl.setText(f"Tự đổi shop [{self.cfg.hotkey_roll.upper()}]")
        if hasattr(self, "row_overlay") and hasattr(self.row_overlay, "lbl"):
            self.row_overlay.lbl.setText(f"Hiện bảng HUD [{self.cfg.hotkey_overlay.upper()}]")
        self._apply_safe_mode_ui(self.cfg.safe_copilot_mode)
        if not self.cfg.safe_copilot_mode:
            if getattr(self.runner, "auto_running", False):
                self.btn_auto.setObjectName("danger_btn")
                self.btn_auto.setText(f"  DỪNG AUTO  [{self.cfg.hotkey_auto.upper()}]")
                self.btn_auto.setIcon(make_svg_icon("stop", "#FFFFFF", 14))
                self.btn_auto.style().unpolish(self.btn_auto)
                self.btn_auto.style().polish(self.btn_auto)
            if getattr(self.runner, "xa_running", False):
                self.btn_xa.setObjectName("amber_btn")
                self.btn_xa.setStyleSheet("")
                self.btn_xa.setText(f"  DỪNG XẢ  [{self.cfg.hotkey_xa.upper()}]")
        if self.floating_overlay and hasattr(self.floating_overlay, "refresh_hotkey_labels"):
            self.floating_overlay.refresh_hotkey_labels()

    def _on_auto_accept_toggle(self, checked: bool) -> None:
        self.cfg.auto_accept = checked
        self.cfg.save()

    def _on_auto_match_toggle(self, checked: bool) -> None:
        self.cfg.auto_match_toggle = checked
        self.cfg.save()

    def _on_season_changed(self, s: str) -> None:
        self.cfg.season = s
        self.db.season = s
        self.cfg.save()
        title = tr(self.cfg.language, "app_title", season=s)
        self.setWindowTitle(title)
        if hasattr(self, "_ed_main_lbl"):
            self._ed_main_lbl.setText(f"HEXTECH TFT  •  MÙA {s}")
        if self.tray_icon is not None:
            self.tray_icon.setToolTip(title)
        self.initialize_data_async()

    def _on_res_changed(self, r: str) -> None:
        self.cfg.resolution = r
        self.cfg.save()

    def _on_play_style_changed(self, _idx: int) -> None:
        mode = str(self.play_style_cb.currentData() or "auto")
        if hasattr(self.runner, "set_play_style_override"):
            self.runner.set_play_style_override(mode)
        else:
            setattr(self.cfg, "play_style_override", mode)
            self.cfg.save()
        if self.floating_overlay and hasattr(self.floating_overlay, "set_play_style_visual"):
            self.floating_overlay.set_play_style_visual(mode)

    def _on_eco_changed(self, val: int) -> None:
        self.cfg.eco_threshold = val
        self.cfg.save()
        self.runner._emit_status()

    def _on_roll_delay_changed(self, val: int) -> None:
        self.cfg.roll_delay_ms = val
        self.roll_spd_val.setText(f"{val / 1000:.2f} s")
        self.cfg.save()

    def _on_auto_roll_chk(self, checked: bool) -> None:
        if self.runner.auto_roll != checked:
            self.runner.toggle_roll()

    def _on_overlay_chk(self, checked: bool) -> None:
        self.cfg.show_overlay_on_start = checked
        self.cfg.save()
        if self.floating_overlay:
            self.floating_overlay._suppressed_by_dnd = False
            if checked:
                if not self.cfg.dnd_mode or self._last_is_tft_fg or self._last_is_app_fg:
                    self.floating_overlay.show()
                else:
                    self.floating_overlay.set_foreground_state(
                        self._last_is_tft_fg, self._last_is_app_fg, self.cfg.dnd_mode
                    )
            else:
                self.floating_overlay.hide()

    def _on_auto_roi_chk(self, checked: bool) -> None:
        self.cfg.auto_roi_standalone = checked
        self.cfg.save()
        self.append_log(
            "🎯 Đã bật Tự nhận Shop & Vàng (không cần kẻ F7/F8)."
            if checked
            else "✂️ Đã chuyển sang chế độ vùng kẻ tay (F7/F8)."
        )

    def _on_shadow_hud_chk(self, checked: bool) -> None:
        if self.runner.shadow_hud_enabled != checked:
            self.runner.toggle_shadow_hud()
        if self.hud_manager:
            self.hud_manager.set_shadow_hud_enabled(checked)

    def _on_agent_auto_chk(self, checked: bool) -> None:
        if self.runner.agent_autoplay_enabled != checked:
            self.runner.toggle_agent_autoplay()

    def _switch_lang(self) -> None:
        self.cfg.language = "en" if self.cfg.language == "vi" else "vi"
        self.cfg.save()
        QMessageBox.information(self, "Language", "Đã đổi ngôn ngữ! Khởi động lại Tool để áp dụng.")

    # ---- Dialog Openers ----
    def _on_comp_picker_sync_done(self, ok: bool, msg: str) -> None:
        self._comp_picker_syncing = False
        self._on_sync_done(ok, msg)
        dlg = self._active_comp_picker
        if dlg is not None:
            try:
                dlg.finish_async_sync(self.all_teams)
            except RuntimeError:
                self._active_comp_picker = None

    def open_comp_picker(self) -> None:
        def _sync_cb() -> Optional[List[MetaComp]]:
            if self._comp_picker_syncing:
                return None
            self._comp_picker_syncing = True

            def _worker() -> None:
                try:
                    ok, msg = self.db.load_or_sync(force_online=True)
                except Exception as exc:
                    ok, msg = False, f"Lỗi đồng bộ MetaTFT: {exc}"
                if not self._closing:
                    self.comp_picker_sync_done_signal.emit(
                        bool(ok),
                        msg or f"MetaTFT Mùa {self.cfg.season}: {len(self.db.comps)} đội hình.",
                    )

            threading.Thread(target=_worker, daemon=True).start()
            return None

        dlg = MetaCompPickerDialog(self.db, self.all_teams, self.active_comp, on_sync=_sync_cb, parent=self)
        dlg.comp_selected.connect(self.apply_comp)
        self._active_comp_picker = dlg
        try:
            dlg.exec()
        finally:
            if self._active_comp_picker is dlg:
                self._active_comp_picker = None

    def open_artifact_advisor(self) -> None:
        title = self.active_comp.title if self.active_comp else "Đội hình đang chọn"
        recs = self.runner.artifact_advisor.recommend(list(self.selected_champs))
        ArtifactAdvisorDialog(title, recs, parent=self).exec()

    def open_augment_advisor(self) -> None:
        if self.augment_dialog is None:
            self.augment_dialog = AugmentAdvisorDialog(
                db=self.db,
                advisor=self.runner.augment_advisor,
                runner=self.runner,
                active_comp=self.active_comp,
                season=self.cfg.season,
                stay_on_top=not self.cfg.dnd_mode,
                parent=None,
            )
            self.augment_dialog.augment_marked_picked.connect(self._on_augment_marked_picked)
        self._augment_dialog_dnd_hidden = False
        self.augment_dialog.set_active_comp(self.active_comp)
        self.augment_dialog.sync_from_runner()
        if self._latest_aug_payload:
            self.augment_dialog.update_live_payload(self._latest_aug_payload)
        self.augment_dialog.show()
        self.augment_dialog.raise_()
        self.augment_dialog.activateWindow()

    def _on_augment_marked_picked(self, name: str) -> None:
        clean = str(name or "").strip()
        if not clean:
            return
        aug_obj = self.db.resolve_augment(clean) if hasattr(self.db, "resolve_augment") else None
        disp_name = aug_obj.name if aug_obj else clean
        api_key = aug_obj.api_name if aug_obj else ""
        self.runner.state.add_augment(disp_name, canonical_key=api_key)
        self.append_log(f"⚡ Đã đánh dấu lõi đã chọn: {disp_name}")

    def _on_augment_hud_update(self, payload: Any) -> None:
        is_active = False
        best_tier = ""
        if isinstance(payload, dict) and payload.get("choices"):
            choices = [c for c in payload.get("choices", []) if isinstance(c, dict)]
            if choices:
                is_active = True
                best_idx = payload.get("best_idx")
                best_ch = None
                if best_idx is not None:
                    best_ch = next((c for c in choices if c.get("index") == best_idx), None)
                if best_ch is None:
                    best_ch = max(choices, key=lambda c: float(c.get("score") or 0.0))
                best_tier = str(best_ch.get("tier") or "").strip().upper()
        elif isinstance(payload, (list, tuple)) and len(payload) > 0:
            is_active = True

        self._latest_aug_payload = payload if is_active else None

        if self.btn_aug_advisor is not None:
            if is_active:
                self.btn_aug_advisor.setText(f"⚡ Lõi ({best_tier})" if best_tier else "⚡ Lõi • LIVE")
                self.btn_aug_advisor.setStyleSheet(
                    "QPushButton { background: rgba(245,158,11,0.34); color: #FEF08A;"
                    " border: 1.4px solid #FDE047; border-radius: 9px; padding: 2px 10px;"
                    " font-size: 11px; font-weight: 900; }"
                    "QPushButton:hover { background: rgba(245,158,11,0.52); color: #FFFFFF; }"
                )
            else:
                self.btn_aug_advisor.setText("⚡ Lõi")
                self.btn_aug_advisor.setStyleSheet(
                    "QPushButton { padding: 2px 10px; font-size: 11px; border-radius: 9px; color: #FBBF24; }"
                    "QPushButton:hover { background: rgba(245,158,11,0.24); border-color: rgba(251,191,36,0.72); color: #FFFFFF; }"
                )

        if self.floating_overlay and hasattr(self.floating_overlay, "set_augment_live_indicator"):
            self.floating_overlay.set_augment_live_indicator(is_active, best_tier)

        if self.augment_dialog is not None:
            self.augment_dialog.update_live_payload(payload)

    def open_board_panel(self) -> None:
        if self.board_dialog is None:
            self.board_dialog = TacticalBoardDialog(
                on_scan=self.runner.scan_board_now,
                on_mirror=self.runner.trigger_mirror_board,
                initial_nudge=(self.cfg.board_nudge_x, self.cfg.board_nudge_y),
                parent=None,
                stay_on_top=not self.cfg.dnd_mode,
            )
            self.board_dialog.nudge_changed.connect(self._on_board_nudge)
            self.board_dialog.grid_overlay_toggled.connect(self._on_grid_overlay_toggle)
            self.board_dialog.occupied_changed.connect(self._on_manual_board_edited)
        self._board_dialog_dnd_hidden = False
        self.board_dialog.show()
        self.board_dialog.raise_()
        self.runner.refresh_ghost_board()

    def _on_manual_board_edited(self, hexes: list) -> None:
        clean_hexes = [(int(r), int(c)) for r, c in hexes]
        if hasattr(self.runner, "set_manual_board_hexes"):
            self.runner.set_manual_board_hexes(clean_hexes)
        else:
            self.runner.detected_board_hexes = list(clean_hexes)
        if self.hud_manager and hasattr(self.hud_manager, "refresh_board_grid"):
            self.hud_manager.refresh_board_grid()

    def _on_board_nudge(self, dx: int, dy: int) -> None:
        self.cfg.board_nudge_x = dx
        self.cfg.board_nudge_y = dy
        self.cfg.save()
        self.runner.roi.set_nudge(dx, dy)
        if self.hud_manager:
            self.hud_manager.refresh_board_grid()

    def _on_grid_overlay_toggle(self, visible: bool) -> None:
        if self.hud_manager:
            self.hud_manager.set_board_grid_visible(visible)
        if visible:
            self.runner.refresh_ghost_board()

    def _on_quick_eco_changed(self, val: int) -> None:
        clamped = max(0, min(100, int(val)))
        self.cfg.eco_threshold = clamped
        if self.eco_spin.value() != clamped:
            self.eco_spin.blockSignals(True)
            self.eco_spin.setValue(clamped)
            self.eco_spin.blockSignals(False)
        self.cfg.save()
        self.runner._emit_status()

    def open_settings(self) -> None:
        if self.runner.auto_running:
            self.append_log("⚠️ TẮT AUTO trước khi mở Cài Đặt!")
            return
        dlg = SettingsDialog(self.cfg, on_roi_action=self._start_roi_capture, parent=self)
        if dlg.exec():
            self.sound.enabled = self.cfg.sound_enabled
            self.runner.register_hotkeys()
            self._refresh_hotkey_labels()

    def open_quick_settings(self) -> None:
        dlg = QuickSettingsDialog(
            self.cfg,
            on_roll_delay_changed=lambda v: self.roll_slider.setValue(v),
            on_open_full_settings=self.open_settings,
            parent=None,
            on_eco_changed=self._on_quick_eco_changed,
        )
        dlg.exec()
        self.runner.register_hotkeys()
        self._refresh_hotkey_labels()

    def open_guide(self) -> None:
        GuideDialog(self.cfg, parent=self).exec()

    # ---- ROI Selector ----
    def _start_roi_capture(self, mode: str) -> None:
        hints = {
            "roi_shop": "✂️ Kéo chuột bao trọn 5 ô tướng trong Cửa Hàng (F7)",
            "roi_gold": "✂️ Kéo chuột sát quanh ô Số Vàng (F8)",
            "roi_board": "✂️ Kéo từ TÂM ô góc TRÁI TRÊN tới TÂM ô góc PHẢI DƯỚI của Sa Bàn (F11)",
            "capture_tpl": "📸 Kéo chuột cắt ảnh khuôn mặt tướng để lưu mẫu nhận diện (F6)",
        }
        self._roi_overlay = ROISelectorOverlay(mode, hints.get(mode, "Kéo chọn vùng"))
        self._roi_overlay.region_selected.connect(self._on_roi_captured)
        self._roi_overlay.show()

    def _on_roi_captured(self, mode: str, rect: List[int]) -> None:
        if mode == "roi_shop":
            self.cfg.vung_cua_hang = rect
            self.cfg.auto_roi_standalone = False
            self.row_auto_roi.switch.setChecked(False)
            self.cfg.save()
            self.append_log(f"✅ Đã lưu vùng Cửa Hàng kẻ tay (F7): {rect}")
        elif mode == "roi_gold":
            self.cfg.vung_vang = rect
            self.cfg.auto_roi_standalone = False
            self.row_auto_roi.switch.setChecked(False)
            self.cfg.save()
            self.append_log(f"✅ Đã lưu vùng Số Vàng kẻ tay (F8): {rect}")
        elif mode == "roi_board":
            self.cfg.start_x = rect[0]
            self.cfg.start_y = rect[1]
            self.cfg.hex_w = max(40, int(rect[2] / 6.0))
            self.cfg.hex_h = max(40, int(rect[3] / 3.0))
            self.cfg.auto_roi_standalone = False
            self.row_auto_roi.switch.setChecked(False)
            self.cfg.save()
            self.append_log(f"✅ Đã lưu tọa độ Sa Bàn tay (F11): X={self.cfg.start_x}, Y={self.cfg.start_y}")
        elif mode == "capture_tpl":
            n_c, _ = self.runner.reload_vision_templates()
            self.append_log(f"✅ Đã lưu ảnh mẫu tướng mới (tổng {n_c} mẫu trong RAM).")

    # ---- Runtime Signal Slots ----
    def _on_status_update(self, st: dict) -> None:
        if "dnd_mode" in st and bool(st["dnd_mode"]) != bool(self.cfg.dnd_mode):
            self._apply_dnd_state(bool(st["dnd_mode"]))
        if "play_style_override" in st and hasattr(self, "play_style_cb"):
            ps_mode = str(st.get("play_style_override") or "auto")
            idx_ps = self.play_style_cb.findData(ps_mode)
            if idx_ps >= 0 and self.play_style_cb.currentIndex() != idx_ps:
                self.play_style_cb.blockSignals(True)
                self.play_style_cb.setCurrentIndex(idx_ps)
                self.play_style_cb.blockSignals(False)
            if self.floating_overlay and hasattr(self.floating_overlay, "set_play_style_visual"):
                self.floating_overlay.set_play_style_visual(ps_mode)
        g_str = str(st["gold"]) if st["gold"] is not None else "--"
        if st.get("safe_mode"):
            badge_txt = f"🛡️ SAFE CO-PILOT  •  VÀNG {g_str}  •  ECO {st['eco']}"
            if badge_txt != self._last_status_badge:
                self._last_status_badge = badge_txt
                self.status_lbl.setText(badge_txt)
            self.row_shadow_hud.switch.setChecked(bool(st.get("shadow_hud", True)))
            if self.floating_overlay:
                self.floating_overlay.update_status(st)
            return
        if st.get("lmb_held"):
            badge_txt = f"✋ NHƯỜNG CHUỘT • VÀNG {g_str}"
        elif st.get("xa"):
            badge_txt = f"🔥 XẢ VÀNG  •  VÀNG {g_str}  •  LV {st['level']}"
        elif st.get("auto"):
            badge_txt = f"🟢 AUTO BẬT  •  VÀNG {g_str}  •  ECO {st['eco']}"
        else:
            badge_txt = f"VÀNG {g_str}  •  ECO {st['eco']}"
        if badge_txt != self._last_status_badge:
            self._last_status_badge = badge_txt
            self.status_lbl.setText(badge_txt)

        auto_on = bool(st.get("auto"))
        auto_vis = (auto_on, self.cfg.hotkey_auto.upper())
        if auto_vis != self._last_auto_btn_visual:
            self._last_auto_btn_visual = auto_vis
            if auto_on:
                self.btn_auto.setObjectName("danger_btn")
                self.btn_auto.setText(f"  DỪNG AUTO  [{auto_vis[1]}]")
                self.btn_auto.setIcon(make_svg_icon("stop", "#FFFFFF", 14))
            else:
                self.btn_auto.setObjectName("primary_btn")
                self.btn_auto.setText(f"  BẮT ĐẦU AUTO  [{auto_vis[1]}]")
                self.btn_auto.setIcon(make_svg_icon("play", "#061222", 15))
            self.btn_auto.style().unpolish(self.btn_auto)
            self.btn_auto.style().polish(self.btn_auto)

        xa_on = bool(st.get("xa"))
        xa_vis = (xa_on, self.cfg.hotkey_xa.upper())
        if xa_vis != self._last_xa_btn_visual:
            self._last_xa_btn_visual = xa_vis
            if xa_on:
                self.btn_xa.setObjectName("amber_btn")
                self.btn_xa.setStyleSheet("")
                self.btn_xa.setText(f"  DỪNG XẢ  [{xa_vis[1]}]")
            else:
                self.btn_xa.setObjectName("")
                self.btn_xa.setStyleSheet(
                    "QPushButton { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.16);"
                    " border-top: 1px solid rgba(255,255,255,0.28); border-radius: 13px; color: #F8FAFC; font-weight: 800; font-size: 12px; }"
                    "QPushButton:hover { background: rgba(56,189,248,0.20); border-color: rgba(56,189,248,0.65); }"
                )
                self.btn_xa.setText(f"  XẢ VÀNG  [{xa_vis[1]}]")

        self.row_auto_roll.switch.setChecked(bool(st.get("roll", False)))
        self.row_shadow_hud.switch.setChecked(bool(st.get("shadow_hud", True)))
        self.row_agent_auto.switch.setChecked(bool(st.get("agent_auto", False)))
        if self.floating_overlay:
            self.floating_overlay.update_status(st)

    def _on_riot_status(self, info: dict) -> None:
        self.riot_id_lbl.setText(f"👤 {info.get('riot_id', 'Chưa mở')}")
        self.riot_phase_lbl.setText(info.get("status_text", ""))
        mismatch = bool(info.get("uipi_mismatch", False))
        self.btn_elevate_admin.setVisible(mismatch)
        if mismatch and info.get("uipi_msg"):
            self.btn_elevate_admin.setToolTip(info["uipi_msg"])

    def _on_pool_hud_update(self, summary: dict) -> None:
        if self._closing:
            return
        if self.isVisible() and not self.isMinimized() and self._cards:
            pool = self.runner.live_pool
            lock = getattr(pool, "_lock", None)
            own_fn = getattr(pool, "_effective_own_copies_locked", None)
            enemy_map = getattr(pool, "live_enemy_copies", None)
            holders_map = getattr(pool, "enemy_holders", None)
            if lock is not None and callable(own_fn) and enemy_map is not None and holders_map is not None:
                dirty_cards: List[Tuple[ChampionCard, int, int]] = []
                with lock:
                    for ck, card in self._cards.items():
                        total = card.info.pool_size
                        own = int(own_fn(ck))
                        enemy = max(0, int(enemy_map.get(ck, 0)))
                        taken = min(total, own + enemy)
                        remaining = max(0, total - taken)
                        contested = len(holders_map.get(ck) or ())
                        sig = (remaining, taken, contested, own)
                        if self._card_pool_cache.get(ck) != sig:
                            self._card_pool_cache[ck] = sig
                            dirty_cards.append((card, remaining, own))
                for card, remaining, own in dirty_cards:
                    card.set_pool_remaining(remaining, own)
            else:
                for ck, card in self._cards.items():
                    pinfo = pool.get_pool_info(ck)
                    rem = int(pinfo.get("remaining", 0))
                    taken = int(pinfo.get("taken", 0))
                    contested = int(pinfo.get("contesters", 0))
                    own = int(pinfo.get("own_copies", 0))
                    sig = (rem, taken, contested, own)
                    if self._card_pool_cache.get(ck) != sig:
                        self._card_pool_cache[ck] = sig
                        card.set_pool_remaining(rem, own)
        if self.floating_overlay:
            self.floating_overlay.update_pool_summary(summary)

    def _on_board_scanned(self, hexes: list) -> None:
        if self.board_dialog:
            self.board_dialog.canvas.set_occupied(hexes)

    def _on_ghost_board_update(self, ghost_map: dict) -> None:
        if self.board_dialog:
            self.board_dialog.canvas.set_ghost_map(ghost_map)
        if self.hud_manager:
            self.hud_manager.set_ghost_board(ghost_map)

    def _on_hotkey_ui_action(self, action: str) -> None:
        if self._closing:
            return
        if action == "toggle_overlay":
            if self.floating_overlay:
                if getattr(self.floating_overlay, "_suppressed_by_dnd", False):
                    vis = not bool(self.cfg.show_overlay_on_start)
                else:
                    vis = not self.floating_overlay.isVisible()
                self.cfg.show_overlay_on_start = vis
                self.cfg.save()
                if self.cfg.dnd_mode and hasattr(self.floating_overlay, "set_foreground_state"):
                    self.floating_overlay.set_foreground_state(
                        self._last_is_tft_fg,
                        self._last_is_app_fg,
                        self.cfg.dnd_mode,
                    )
                else:
                    self.floating_overlay._suppressed_by_dnd = False
                    self.floating_overlay.setVisible(vis)
                self.row_overlay.switch.blockSignals(True)
                self.row_overlay.switch.setChecked(vis)
                self.row_overlay.switch.blockSignals(False)
        elif action in ("roi_shop", "roi_gold", "roi_board", "capture_tpl"):
            self._start_roi_capture(action)
        elif action in ("prev_team", "next_team") and self.all_teams:
            step = -1 if action == "prev_team" else 1
            self.active_team_idx = (self.active_team_idx + step) % len(self.all_teams)
            self.apply_comp(self.all_teams[self.active_team_idx])

    def append_log(self, msg: str) -> None:
        if self._closing:
            return
        ts = time.strftime("%H:%M:%S")
        raw_msg = str(msg)
        safe_msg = html.escape(raw_msg)
        self.last_log_lbl.setText(f"[{ts}] {raw_msg}")
        self.log_console.append(f"<span style='color:#64748B;'>[{ts}]</span> {safe_msg}")

    def _disconnect_runner_signals(self) -> None:
        if self._runner_signals_disconnected:
            return
        self._runner_signals_disconnected = True
        for sig_name, slot in (
            ("log_signal", self.append_log),
            ("status_signal", self._on_status_update),
            ("riot_status_signal", self._on_riot_status),
            ("pool_hud_signal", self._on_pool_hud_update),
            ("augment_hud_signal", self._on_augment_hud_update),
            ("board_scan_signal", self._on_board_scanned),
            ("ghost_board_signal", self._on_ghost_board_update),
            ("teamplanner_changed_signal", self._on_teamplanner_saved),
            ("hotkey_action_signal", self._on_hotkey_ui_action),
            ("auto_pivot_signal", self._on_auto_pivot),
            ("foreground_signal", self._on_foreground_changed),
            ("step_guide_signal", self._on_step_guide_update),
        ):
            sig = getattr(self.runner, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def closeEvent(self, ev) -> None:
        self._closing = True
        app = QGuiApplication.instance()
        if app is not None:
            try:
                app.applicationStateChanged.disconnect(self._on_app_state_changed)
            except (RuntimeError, TypeError):
                pass
        try:
            stop_ev = getattr(self.runner, "_stop_event", None)
            if stop_ev is None or not stop_ev.is_set():
                self.runner.stop()
        except Exception:
            pass
        self._disconnect_runner_signals()
        if self.floating_overlay:
            if self._overlay_signals_connected:
                self._overlay_signals_connected = False
                sig = getattr(self.floating_overlay, "dnd_toggled_signal", None)
                if sig is not None:
                    try:
                        sig.disconnect(self._apply_dnd_state)
                    except (RuntimeError, TypeError):
                        pass
            if self._overlay_open_aug_connected:
                self._overlay_open_aug_connected = False
                sig = getattr(self.floating_overlay, "open_augments_signal", None)
                if sig is not None:
                    try:
                        sig.disconnect(self.open_augment_advisor)
                    except (RuntimeError, TypeError):
                        pass
        if self.tray_icon:
            self.tray_icon.hide()
        if self.board_dialog:
            self.board_dialog.close()
        if self.augment_dialog:
            self.augment_dialog.close()
        if self.floating_overlay:
            self.floating_overlay.close()
        if self.hud_manager:
            self.hud_manager.close_all()
        super().closeEvent(ev)
