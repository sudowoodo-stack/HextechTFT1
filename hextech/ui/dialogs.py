"""Liquid Glass Dialogs: Meta Comp Picker, Ornn Artifact Advisor, Settings, Quick Settings, Guide, and Screen ROI Selector."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
from PySide6.QtCore import QModelIndex, QPoint, QRect, QRectF, QSortFilterProxyModel, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QGuiApplication,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import CUSTOM_TEMPLATES_DIR, BotConfig, ensure_dirs
from ..data.game_constants import ITEM_VI_NAMES, normalize_item_key, strip_accents
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except ImportError:
    def get_tier_s_blueprint(_comp_or_key: Any) -> Optional[Dict[str, Any]]:
        return None
from ..theme import COST_COLORS, TIER_COLORS
from ..vision.capture import close_mss, grab_region_bgr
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
_extract_unlock_text = extract_unlock_text
_fmt_rate_pct = fmt_rate_pct

_picker_is_tier_s = is_tier_s_comp
_picker_tier_s_rank = get_tier_s_rank
_picker_order_tier_s_first = order_teams_tier_s_first
_picker_fmt_pct = fmt_rate_pct


def _make_avatar_pixmap(db: MetaTFTDatabase, champ_key: str, size: int = 38) -> QPixmap:
    p = db.get_champ_icon_path(champ_key)
    if p and p.exists():
        px = QPixmap(str(p))
        if not px.isNull():
            return px.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    px = QPixmap(size, size)
    px.fill(QColor("#162338"))
    painter = QPainter(px)
    painter.setPen(QColor("#7DD3FC"))
    ch = db.champions.get(champ_key)
    initials = (ch.name[:2] if ch else champ_key[:2]).upper()
    painter.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, initials)
    painter.end()
    return px


# ---------------------------------------------------------------------------
# 1. Meta Comp Picker Dialog
# ---------------------------------------------------------------------------
def _picker_extract_stats_unlock(comp: MetaComp) -> Tuple[str, str, str]:
    bp = getattr(comp, "build_path", None) or getattr(comp, "build_plan", None) or getattr(comp, "comp_build_path", None)
    tier_bp = get_tier_s_blueprint(comp)
    top4_s = ""
    win_s = ""
    for src in (comp, bp, tier_bp):
        if src is None:
            continue
        if not top4_s:
            for attr in ("top4_rate", "top4_pct", "top4", "top_4_rate"):
                raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
                top4_s = fmt_rate_pct(raw)
                if top4_s:
                    break
        if not win_s:
            for attr in ("win_rate", "win_pct", "win", "first_rate"):
                raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
                win_s = fmt_rate_pct(raw)
                if win_s:
                    break
    return top4_s, win_s, extract_unlock_text(comp)


def _picker_plan_preview(comp: MetaComp, db: MetaTFTDatabase, is_tier_s: bool, unlock_s: str) -> str:
    bp = getattr(comp, "build_path", None) or getattr(comp, "build_plan", None) or getattr(comp, "comp_build_path", None)
    tier_bp = get_tier_s_blueprint(comp)
    plan_s = ""
    if bp is not None:
        for attr in ("plan_preview_vi", "summary_vi", "roadmap_vi", "banner_vi"):
            raw = bp.get(attr) if isinstance(bp, dict) else getattr(bp, attr, None)
            if isinstance(raw, str) and raw.strip():
                plan_s = raw.strip()
                break
        if not plan_s:
            stages = bp.get("stages") or bp.get("steps") if isinstance(bp, dict) else (getattr(bp, "stages", None) or getattr(bp, "steps", None))
            if isinstance(stages, (list, tuple)) and stages:
                segs: List[str] = []
                for st in stages[:4]:
                    if isinstance(st, str) and st.strip():
                        segs.append(st.strip())
                    elif isinstance(st, dict):
                        lbl = str(st.get("badge") or st.get("label") or st.get("timing") or "").strip()
                        note = str(st.get("summary_vi") or st.get("note_vi") or "").strip()
                        segs.append(f"{lbl}: {note}" if (lbl and note and len(note) <= 26) else (lbl or note))
                    else:
                        lbl = str(getattr(st, "badge", "") or getattr(st, "label", "") or getattr(st, "timing", "") or "").strip()
                        note = str(getattr(st, "summary_vi", "") or getattr(st, "note_vi", "") or "").strip()
                        segs.append(f"{lbl}: {note}" if (lbl and note and len(note) <= 26) else (lbl or note))
                plan_s = " → ".join(s for s in segs if s)

    if not plan_s and isinstance(tier_bp, dict) and tier_bp:
        lt = tier_bp.get("level_timings") or getattr(comp, "level_timings", None) or {}
        t6 = lt.get(6)
        t6_s = f"Lv6 @ {int(t6[0])}-{int(t6[1])}" if isinstance(t6, (tuple, list)) and len(t6) >= 2 else "Lv6 @ 3-2"
        t7 = lt.get(7)
        t7_s = f"Lv7 @ {int(t7[0])}-{int(t7[1])}" if isinstance(t7, (tuple, list)) and len(t7) >= 2 else "Lv7 @ 4-5"
        cap_add = tier_bp.get("cap_additions") or {}
        cap_names = [
            (db.champions[cap_add[lv][0]].name if cap_add[lv][0] in db.champions else cap_add[lv][0].title())
            for lv in (7, 8, 9)
            if cap_add.get(lv)
        ]
        if tier_bp.get("dual_roll_split"):
            r6 = "/".join((db.champions[c].name if c in db.champions else c.title()) for c in (tier_bp.get("lvl6_3stars") or [])[:2])
            r7 = "/".join((db.champions[c].name if c in db.champions else c.title()) for c in (tier_bp.get("lvl7_3stars") or [])[:2])
            plan_s = f"{t6_s} Roll {r6} → {t7_s} Roll {r7}" + (f" → Cap {'/'.join(cap_names[:2])}" if cap_names else "")
        elif tier_bp.get("require_superstar_4x3star"):
            plan_s = f"{t6_s} Slow-Roll 4×3★ Siêu Sao" + (f" → {' → '.join(cap_names[:3])}" if cap_names else "")
        else:
            mand = "/".join((db.champions[c].name if c in db.champions else c.title()) for c in (tier_bp.get("mandatory_3stars") or [])[:3])
            plan_s = f"{t6_s} Slow-Roll 3★ ({mand})" + (f" → {' → '.join(cap_names[:2])}" if cap_names else "")

    if not plan_s and is_tier_s:
        ps_low = str(comp.play_style or "Fast 8").lower()
        stars = list(getattr(comp, "stars", None) or [])
        star_names = ", ".join(
            (db.champions[k].name if k in db.champions else k.title()) for k in stars[:3]
        )
        high_c = [
            db.champions[k].name for k in (comp.champs or [])
            if k in db.champions and db.champions[k].cost >= 4
        ][:2]
        cap_s = ", ".join(high_c)
        if "lvl 5" in ps_low or "lv5" in ps_low:
            plan_s = f"S2 Mở bài → Lv5 @ 3-1 Slow-Roll 3★ ({star_names or comp.title}) → Cap ({cap_s or 'Lv8'})"
        elif "lvl 6" in ps_low or "lv6" in ps_low:
            plan_s = f"S2 Mở bài → Lv6 @ 3-2 Slow-Roll 3★ ({star_names or comp.title}) → Cap ({cap_s or 'Lv8-9'})"
        elif "lvl 7" in ps_low or "lv7" in ps_low:
            plan_s = f"S2 Mở bài → Lv7 @ 4-1 Slow-Roll 3★ ({star_names or comp.title}) → Cap ({cap_s or 'Lv8-9'})"
        elif "fast 9" in ps_low or "fast9" in ps_low:
            plan_s = f"S2 Giữ chuỗi → Lv8 @ 4-2 Ổn định → Lv9 @ 5-1 Cap ({cap_s or '5v'})"
        else:
            plan_s = f"S2 Mở bài → Lv6 @ 3-2 Cầu nối → Lv8 @ 4-2 Roll ({cap_s or comp.title})"

    if unlock_s and plan_s:
        short_u = unlock_s if len(unlock_s) <= 48 else (unlock_s[:47] + "…")
        u_txt = short_u if short_u.startswith("🔓") else f"🔓 {short_u}"
        if unlock_s.lower() in plan_s.lower():
            return plan_s if plan_s.startswith(("📋", "🔓")) else f"📋 {plan_s}"
        return f"{u_txt}  •  📋 {plan_s}"
    if unlock_s:
        short_u = unlock_s if len(unlock_s) <= 88 else (unlock_s[:87] + "…")
        return short_u if short_u.startswith("🔓") else f"🔓 Mở khóa Mùa 19: {short_u}"
    if plan_s:
        short_p = plan_s if len(plan_s) <= 92 else (plan_s[:91] + "…")
        return short_p if short_p.startswith("📋") else f"📋 {short_p}"
    return ""


class MetaCompPickerDialog(QDialog):
    comp_selected = Signal(object)  # MetaComp

    def __init__(
        self,
        db: MetaTFTDatabase,
        all_comps: List[MetaComp],
        active_comp: Optional[MetaComp] = None,
        on_sync: Optional[Callable[[], List[MetaComp]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.all_comps = all_comps
        self.active_comp = active_comp
        self.on_sync = on_sync
        self._filter_mode = "all"
        self._syncing: bool = False

        self.setWindowTitle("📋 Bảng Chọn Đội Hình Meta TFT")
        self.resize(940, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        t = QLabel("🎯 DANH SÁCH ĐỘI HÌNH META & ĐỀ XUẤT")
        t.setStyleSheet("font-size: 16px; font-weight: 800; color: #7DD3FC;")
        sub = QLabel("Bấm chọn bất kỳ đội hình nào để tự động đánh dấu toàn bộ tướng và đồng bộ HUD")
        sub.setStyleSheet("font-size: 11px; color: #94A3B8;")
        title_box.addWidget(t)
        title_box.addWidget(sub)
        hdr.addLayout(title_box, 1)

        self.sync_btn = QPushButton("🌐 Đồng bộ MetaTFT")
        self.sync_btn.setObjectName("primary_btn")
        self.sync_btn.clicked.connect(self._handle_sync)
        hdr.addWidget(self.sync_btn)
        root.addLayout(hdr)

        # Search + quick filter pills
        bar = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("🔍 Tìm kiếm tên đội hình hoặc tướng (VD: Draven, Ahri, Vệ Sĩ...)")
        self.search_edit.textChanged.connect(self._render_list)
        bar.addWidget(self.search_edit, 1)

        self._pill_btns: Dict[str, QPushButton] = {}
        for key, label in [("all", "Tất cả"), ("S", "⭐ S-Tier"), ("trending", "🔥 Thịnh hành"), ("fast", "Fast 8/9"), ("reroll", "Reroll")]:
            b = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(key == "all")
            b.clicked.connect(lambda _c, k=key: self._set_filter(k))
            self._pill_btns[key] = b
            bar.addWidget(b)
        root.addLayout(bar)

        self.count_lbl = QLabel("")
        self.count_lbl.setStyleSheet("font-size: 11px; color: #94A3B8;")
        root.addWidget(self.count_lbl)

        # Scroll area for comp cards
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.viewport().setObjectName("scroll_vp")
        self.scroll.viewport().setStyleSheet("QWidget#scroll_vp { background: transparent; }")
        self.list_container = QWidget()
        self.list_container.setObjectName("list_container")
        self.list_container.setStyleSheet("QWidget#list_container { background: transparent; }")
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setSpacing(8)
        self.list_layout.setContentsMargins(2, 2, 6, 2)
        self.scroll.setWidget(self.list_container)
        root.addWidget(self.scroll, 1)

        self._render_list()

    def _set_filter(self, key: str) -> None:
        self._filter_mode = key
        for k, b in self._pill_btns.items():
            b.setChecked(k == key)
        self._render_list()

    def finish_async_sync(self, comps: Optional[List[MetaComp]] = None) -> None:
        """Called on GUI thread once an async on_sync worker completes."""
        self._syncing = False
        if comps is not None:
            self.all_comps = list(comps)
        self.sync_btn.setEnabled(True)
        self.sync_btn.setText("🌐 Đồng bộ MetaTFT")
        self._render_list()

    def _handle_sync(self) -> None:
        if not self.on_sync or self._syncing:
            return
        self._syncing = True
        self.sync_btn.setEnabled(False)
        self.sync_btn.setText("⏳ Đang tải...")
        try:
            res = self.on_sync()
        except Exception:
            self.finish_async_sync(None)
            return
        if isinstance(res, list):
            self.finish_async_sync(res)

    def _render_list(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        q = strip_accents(self.search_edit.text().strip()).lower()
        filtered: List[MetaComp] = []
        for c in self.all_comps:
            if self._filter_mode == "S" and not _picker_is_tier_s(c):
                continue
            if self._filter_mode == "trending" and not c.is_trending:
                continue
            if self._filter_mode == "fast" and "fast" not in c.play_style.lower():
                continue
            if self._filter_mode == "reroll" and "lvl" not in c.play_style.lower():
                continue
            if q:
                hay = strip_accents(
                    f"{c.title} {' '.join(c.champs)} {' '.join(c.traits)} {c.play_style}"
                ).lower()
                if q not in hay:
                    continue
            filtered.append(c)

        filtered = _picker_order_tier_s_first(filtered)
        self.count_lbl.setText(f"Hiển thị {len(filtered)} / {len(self.all_comps)} đội hình")

        if not filtered:
            empty = QLabel("⚠️ Chưa có đội hình nào khớp bộ lọc. Hãy bấm nút 'Đồng bộ MetaTFT' ở trên.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet("padding: 40px; color: #94A3B8; font-size: 13px;")
            self.list_layout.addWidget(empty)
            self.list_layout.addStretch()
            return

        s_rank_counter = 0
        for comp in filtered[:80]:
            s_rank = 0
            if _picker_is_tier_s(comp):
                s_rank_counter += 1
                s_rank = _picker_tier_s_rank(comp, s_rank_counter)
            card = self._build_comp_card(comp, tier_s_rank=s_rank)
            self.list_layout.addWidget(card)
        self.list_layout.addStretch()

    def _build_comp_card(self, comp: MetaComp, tier_s_rank: int = 0) -> QFrame:
        is_tier_s = _picker_is_tier_s(comp)
        is_sel = False
        if self.active_comp is not None:
            act_ck = str(getattr(self.active_comp, "cluster_key", "") or "").strip()
            cur_ck = str(getattr(comp, "cluster_key", "") or "").strip()
            if self.active_comp is comp:
                is_sel = True
            elif act_ck and cur_ck:
                is_sel = act_ck == cur_ck and getattr(self.active_comp, "source", "") == getattr(comp, "source", "")
            else:
                is_sel = self.active_comp.title == comp.title
        card = QFrame()
        card.setObjectName("comp_card")
        if is_sel:
            card.setStyleSheet(
                "QFrame#comp_card { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(16,185,129,0.28), stop:1 rgba(56,189,248,0.20));"
                " border: 1.5px solid rgba(52,211,153,0.88); border-radius: 12px; }"
            )
        elif is_tier_s:
            card.setStyleSheet(
                "QFrame#comp_card { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                " stop:0 rgba(245,158,11,0.18), stop:0.55 rgba(251,191,36,0.08), stop:1 rgba(15,23,42,0.58));"
                " border: 1.5px solid rgba(251,191,36,0.68); border-top: 1.5px solid rgba(253,224,71,0.86);"
                " border-radius: 12px; }"
                "QFrame#comp_card:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                " stop:0 rgba(245,158,11,0.28), stop:1 rgba(56,189,248,0.16)); border-color: #FDE047; }"
            )
        else:
            card.setStyleSheet(
                "QFrame#comp_card { background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.10); border-radius: 12px; }"
                "QFrame#comp_card:hover { background: rgba(56,189,248,0.10); border-color: rgba(56,189,248,0.48); }"
            )

        lay = QHBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(12)

        # Tier badge
        disp_tier = "S" if is_tier_s else comp.tier
        t_color = "#FDE047" if is_tier_s else TIER_COLORS.get(comp.tier, "#94A3B8")
        tier_lbl = QLabel(disp_tier)
        tier_lbl.setFixedSize(34, 34)
        tier_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if is_tier_s:
            tier_lbl.setStyleSheet(
                "background: rgba(245,158,11,0.24); color: #FDE047; border: 2px solid #FDE047;"
                " border-radius: 10px; font-size: 16px; font-weight: 900;"
            )
        else:
            tier_lbl.setStyleSheet(
                f"background: rgba(15,23,42,0.85); color: {t_color}; border: 1.5px solid {t_color};"
                " border-radius: 10px; font-size: 15px; font-weight: 900;"
            )
        lay.addWidget(tier_lbl)

        # Middle info + champion portraits
        mid = QVBoxLayout()
        mid.setSpacing(5)
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        title_lbl = QLabel(comp.title)
        title_lbl.setStyleSheet(
            "font-size: 14px; font-weight: 900; color: #FEF9C3;"
            if is_tier_s
            else "font-size: 14px; font-weight: 800; color: #F8FAFC;"
        )
        top_row.addWidget(title_lbl)

        if is_tier_s:
            rank_num = tier_s_rank if tier_s_rank > 0 else _picker_tier_s_rank(comp, 1)
            s_pill = QLabel(f"⭐ S-TIER #{rank_num}")
            s_pill.setStyleSheet(
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(245,158,11,0.42), stop:1 rgba(251,191,36,0.24));"
                " color: #FEF08A; border: 1px solid rgba(253,224,71,0.82); border-radius: 7px;"
                " padding: 1px 8px; font-size: 10px; font-weight: 900; letter-spacing: 0.3px;"
            )
            top_row.addWidget(s_pill)

        if comp.is_trending:
            tr_lbl = QLabel("🔥 HOT")
            tr_lbl.setToolTip("Đội hình đang thịnh hành! Tỉ lệ chọn tăng mạnh")
            tr_lbl.setStyleSheet("background: rgba(249,115,22,0.25); color: #FDBA74; border-radius: 6px; padding: 1px 6px; font-size: 10px; font-weight: 800;")
            top_row.addWidget(tr_lbl)

        ps_lbl = QLabel(comp.play_style)
        ps_lbl.setStyleSheet("background: rgba(56,189,248,0.18); color: #7DD3FC; border-radius: 6px; padding: 1px 7px; font-size: 10px; font-weight: 700;")
        top_row.addWidget(ps_lbl)

        top4_s, win_s, unlock_s = _picker_extract_stats_unlock(comp)
        stat_parts: List[str] = []
        if comp.avg_place:
            stat_parts.append(f"Avg {comp.avg_place}")
        if top4_s:
            stat_parts.append(f"Top4 {top4_s}")
        if win_s:
            stat_parts.append(f"Win {win_s}")
        elif comp.count:
            stat_parts.append(f"{comp.count:,} trận")
        if not stat_parts:
            stat_parts.append(f"{len(comp.champs)} tướng")
        stat_lbl = QLabel(" • ".join(stat_parts))
        stat_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stat_lbl.setStyleSheet(
            "color: #FDE68A; font-size: 11px; font-weight: 700;"
            if is_tier_s
            else "color: #94A3B8; font-size: 11px; font-weight: 600;"
        )
        top_row.addWidget(stat_lbl, 1)
        mid.addLayout(top_row)

        preview_txt = _picker_plan_preview(comp, self.db, is_tier_s=is_tier_s, unlock_s=unlock_s)
        if preview_txt:
            prev_lbl = QLabel(preview_txt)
            prev_lbl.setWordWrap(True)
            prev_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            prev_lbl.setStyleSheet(
                "color: #FDE68A; font-size: 10px; font-weight: 700;"
                if unlock_s
                else "color: #BAE6FD; font-size: 10px; font-weight: 600;"
            )
            mid.addWidget(prev_lbl)

        # Portraits row
        champs_row = QHBoxLayout()
        champs_row.setSpacing(6)
        for ck in comp.champs[:10]:
            ch = self.db.champions.get(ck)
            cost = ch.cost if ch else 1
            cc = COST_COLORS.get(cost, "#94A3B8")
            ucol = QVBoxLayout()
            ucol.setSpacing(2)
            av = QLabel()
            av.setFixedSize(40, 40)
            av.setPixmap(_make_avatar_pixmap(self.db, ck, 36))
            av.setAlignment(Qt.AlignmentFlag.AlignCenter)
            av.setStyleSheet(f"border: 2px solid {cc}; border-radius: 7px; background: #0B1526;")
            bis = comp.items.get(ck, [])
            bis_txt = ", ".join(ITEM_VI_NAMES.get(normalize_item_key(x), x) for x in bis)
            av.setToolTip(f"{ch.name if ch else ck.title()} ({cost}g)" + (f"\nĐồ chuẩn: {bis_txt}" if bis_txt else ""))
            ucol.addWidget(av, alignment=Qt.AlignmentFlag.AlignCenter)

            nm = QLabel((ch.name if ch else ck.title())[:8])
            nm.setAlignment(Qt.AlignmentFlag.AlignCenter)
            nm.setStyleSheet("font-size: 9px; color: #CBD5E1; font-weight: 600;")
            ucol.addWidget(nm)
            champs_row.addLayout(ucol)
        champs_row.addStretch()
        mid.addLayout(champs_row)
        lay.addLayout(mid, 1)

        btn = QPushButton("✔ ĐANG CHỌN" if is_sel else "CHỌN")
        btn.setFixedWidth(104)
        if not is_sel:
            btn.setObjectName("primary_btn")
        btn.clicked.connect(lambda _c, cp=comp: self._choose(cp))
        lay.addWidget(btn)
        return card

    def _choose(self, comp: MetaComp) -> None:
        self.comp_selected.emit(comp)
        self.accept()


CompPickerDialog = MetaCompPickerDialog


# ---------------------------------------------------------------------------
# 2. Ornn Artifact Advisor Dialog
# ---------------------------------------------------------------------------
class ArtifactAdvisorDialog(QDialog):
    def __init__(self, comp_title: str, recommendations: List[Dict], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("👑 Gợi Ý Cổ Vật / Tạo Tác Tối Ưu")
        self.resize(560, 520)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        hdr = QLabel(f"🏆 CỔ VẬT ĐƯỢC KHUYÊN DÙNG CHO: {comp_title}")
        hdr.setStyleSheet("font-size: 14px; font-weight: 800; color: #FDE68A;")
        lay.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setObjectName("art_vp")
        scroll.viewport().setStyleSheet("QWidget#art_vp { background: transparent; }")
        body = QWidget()
        body.setObjectName("art_body")
        body.setStyleSheet("QWidget#art_body { background: transparent; }")
        bl = QVBoxLayout(body)
        bl.setSpacing(8)

        if not recommendations:
            empty = QLabel("Vui lòng chọn đội hình trước để xem gợi ý Cổ Vật!")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet("color: #94A3B8; padding: 30px;")
            bl.addWidget(empty)
        else:
            for rec in recommendations:
                card = QFrame()
                card.setObjectName("glass_card")
                cl = QVBoxLayout(card)
                cl.setContentsMargins(12, 9, 12, 9)
                cl.setSpacing(3)
                top = QHBoxLayout()
                n_lbl = QLabel(f"👑 {rec['name']}")
                n_lbl.setStyleSheet("font-size: 13px; font-weight: 800; color: #FDE68A;")
                r_lbl = QLabel(rec["role"])
                r_lbl.setStyleSheet("background: rgba(56,189,248,0.20); color: #7DD3FC; border-radius: 6px; padding: 1px 7px; font-size: 10px; font-weight: 800;")
                top.addWidget(n_lbl)
                top.addStretch()
                top.addWidget(r_lbl)
                cl.addLayout(top)

                desc = QLabel(rec["desc"])
                desc.setWordWrap(True)
                desc.setStyleSheet("font-size: 11px; color: #CBD5E1;")
                cl.addWidget(desc)

                holders = QLabel(f"Tướng cầm đẹp nhất: {', '.join(rec['holders'])}")
                holders.setStyleSheet("font-size: 11px; font-weight: 700; color: #34D399;")
                cl.addWidget(holders)
                bl.addWidget(card)

        bl.addStretch()
        scroll.setWidget(body)
        lay.addWidget(scroll, 1)

        close_btn = QPushButton("ĐÓNG")
        close_btn.setObjectName("primary_btn")
        close_btn.clicked.connect(self.accept)
        lay.addWidget(close_btn)


# ---------------------------------------------------------------------------
# 3. Advanced Settings Dialog & Hotkey Validation Helpers
# ---------------------------------------------------------------------------
_ALL_HOTKEY_SPECS: Tuple[Tuple[str, str], ...] = (
    ("hotkey_auto", "Phím Bật/Tắt Auto (F2):"),
    ("hotkey_xa", "Phím Xả Vàng (F3):"),
    ("hotkey_roll", "Phím Bật/Tắt Roll (F4):"),
    ("hotkey_scout", "Phím Soi 7 Nhà (F5):"),
    ("hotkey_cat", "Phím Cắt Ảnh Tướng (F6):"),
    ("hotkey_dinh_vi", "Định Vị Cửa Hàng (F7):"),
    ("hotkey_dinh_vi_vang", "Định Vị Vàng (F8):"),
    ("hotkey_overlay", "Bật/Tắt Overlay (F9):"),
    ("hotkey_dao", "Phím Đảo Bài (F10):"),
    ("hotkey_dinh_vi_bc", "Định Vị Bàn Cờ (F11):"),
    ("hotkey_prev_team", "Đội Hình Trước (F12):"),
    ("hotkey_next_team", "Đội Hình Sau (PageDown):"),
    ("hotkey_panic", "Dừng Khẩn Cấp (Pause):"),
)

_HOTKEY_LABELS: Dict[str, str] = {attr: lbl.rstrip(":") for attr, lbl in _ALL_HOTKEY_SPECS}


def _canonicalize_hotkey(raw: str) -> Tuple[Optional[str], Optional[str]]:
    """Validate and canonicalize a hotkey string for `keyboard.add_hotkey()`."""
    text = str(raw or "").strip()
    if not text:
        return None, "không được để trống"
    if "," in text:
        return None, "không hỗ trợ chuỗi phím cách nhau bằng dấu phẩy"

    if text == "+":
        raw_parts = ["+"]
    else:
        raw_parts = [p.strip() for p in text.split("+")]
        if any(not p for p in raw_parts):
            return None, f"cú pháp tổ hợp phím không hợp lệ ('{text}')"

    try:
        import keyboard as _kb

        norm_parts = [_kb.normalize_name(p) for p in raw_parts]
        canonical = "+".join(norm_parts)
        parsed = _kb.parse_hotkey(canonical)
        if not parsed or not any(step for step in parsed):
            return None, f"phím không hợp lệ ('{text}')"
        return canonical, None
    except ImportError:
        canonical = "+".join(p.lower() for p in raw_parts)
        if not re.fullmatch(r"[a-z0-9_+ \-]+", canonical):
            return None, f"phím không hợp lệ ('{text}')"
        return canonical, None
    except Exception:
        return None, f"phím '{text}' không tồn tại hoặc không được hỗ trợ"


def _hotkey_dedup_key(canonical: str) -> Tuple[str, ...]:
    """Order-insensitive chord key so 'ctrl+f2' and 'f2+ctrl' are detected as duplicates."""
    parts = [p.strip().lower() for p in canonical.split("+") if p.strip()]
    return tuple(sorted(parts))


def _validate_hotkey_updates(
    cfg: BotConfig,
    inputs: Dict[str, QLineEdit],
) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Validate all edited hotkeys are non-empty, canonical, and unique across all active bindings."""
    validated: Dict[str, str] = {}
    seen: Dict[Tuple[str, ...], Tuple[str, str]] = {}

    for attr, inp in inputs.items():
        label = _HOTKEY_LABELS.get(attr, attr)
        canonical, err = _canonicalize_hotkey(inp.text())
        if canonical is None:
            return None, f"Phím tắt [{label}] {err}."
        dkey = _hotkey_dedup_key(canonical)
        if dkey in seen:
            other_label, _other_hk = seen[dkey]
            return None, f"Phím tắt '{canonical.upper()}' bị trùng giữa [{other_label}] và [{label}]."
        seen[dkey] = (label, canonical)
        validated[attr] = canonical

    # Also guard against collisions with other existing hotkeys not present in this dialog (e.g. QuickSettings)
    for attr, raw_lbl in _ALL_HOTKEY_SPECS:
        if attr in validated:
            continue
        existing_raw = str(getattr(cfg, attr, "") or "").strip()
        if not existing_raw:
            continue
        canonical, _err = _canonicalize_hotkey(existing_raw)
        if canonical is None:
            continue
        dkey = _hotkey_dedup_key(canonical)
        if dkey in seen:
            conflict_label, _ = seen[dkey]
            other_label = raw_lbl.rstrip(":")
            return (
                None,
                f"Phím tắt '{canonical.upper()}' của [{conflict_label}] đang trùng với [{other_label}].",
            )

    return validated, None


class SettingsDialog(QDialog):
    def __init__(
        self,
        cfg: BotConfig,
        on_roi_action: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.on_roi_action = on_roi_action
        self.setWindowTitle("Cài Đặt Nâng Cao")
        self.resize(520, 650)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QLabel("⚙️ TÙY CHỈNH HỆ THỐNG & PHÍM TẮT")
        hdr.setStyleSheet("font-size: 15px; font-weight: 800; color: #7DD3FC;")
        lay.addWidget(hdr)

        hk_card = QFrame()
        hk_card.setObjectName("glass_card")
        grid = QGridLayout(hk_card)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setSpacing(8)

        self._inputs: Dict[str, QLineEdit] = {}
        for row, (attr, label) in enumerate(_ALL_HOTKEY_SPECS):
            lbl = QLabel(label)
            inp = QLineEdit(str(getattr(cfg, attr, "")))
            inp.setObjectName("hk_input")
            inp.setFixedWidth(120)
            grid.addWidget(lbl, row, 0)
            grid.addWidget(inp, row, 1)
            self._inputs[attr] = inp
        lay.addWidget(hk_card)

        # Manual ROI calibration card
        roi_card = QFrame()
        roi_card.setObjectName("glass_card")
        rl = QVBoxLayout(roi_card)
        rl.setContentsMargins(14, 10, 14, 10)
        rl.setSpacing(6)
        rl.addWidget(QLabel("📐 ĐỊNH VỊ THỦ CÔNG (Nếu tắt Tự nhận TFT Standalone)"))

        btn_row = QHBoxLayout()
        for code, txt in [("roi_shop", "Cửa Hàng (F7)"), ("roi_gold", "Số Vàng (F8)"), ("roi_board", "Bàn Cờ (F11)")]:
            b = QPushButton(txt)
            b.clicked.connect(lambda _c, k=code: self._trigger_roi(k))
            btn_row.addWidget(b)
        rl.addLayout(btn_row)

        # Vision threshold & sound
        thr_row = QHBoxLayout()
        self.thr_lbl = QLabel(f"Ngưỡng nhận diện Shop: {int(cfg.match_threshold * 100)}%")
        self.thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.thr_slider.setRange(55, 92)
        self.thr_slider.setValue(int(cfg.match_threshold * 100))
        self.thr_slider.valueChanged.connect(lambda v: self.thr_lbl.setText(f"Ngưỡng nhận diện Shop: {v}%"))
        thr_row.addWidget(self.thr_lbl)
        thr_row.addWidget(self.thr_slider, 1)
        rl.addLayout(thr_row)

        self.sound_chk = QCheckBox("Bật âm thanh chọn / di chuột tướng")
        self.sound_chk.setChecked(cfg.sound_enabled)
        rl.addWidget(self.sound_chk)
        lay.addWidget(roi_card)

        # Save button
        save_btn = QPushButton("💾 LƯU CÀI ĐẶT")
        save_btn.setObjectName("primary_btn")
        save_btn.clicked.connect(self._save)
        lay.addWidget(save_btn)

    def _trigger_roi(self, action: str) -> None:
        self.accept()
        if self.on_roi_action:
            self.on_roi_action(action)

    def _save(self) -> None:
        validated, err = _validate_hotkey_updates(self.cfg, self._inputs)
        if validated is None:
            QMessageBox.warning(
                self,
                "Phím tắt không hợp lệ",
                f"{err}\n\nVui lòng sửa lại phím tắt hợp lệ và không trùng lặp trước khi lưu.",
            )
            return
        for attr, canonical in validated.items():
            setattr(self.cfg, attr, canonical)
            self._inputs[attr].setText(canonical)
        self.cfg.match_threshold = round(self.thr_slider.value() / 100.0, 2)
        self.cfg.sound_enabled = self.sound_chk.isChecked()
        self.cfg.save()
        QMessageBox.information(self, "Thành công", "Đã lưu Cài Đặt thành công!")
        self.accept()


# ---------------------------------------------------------------------------
# 4. Quick Settings Dialog (from Floating Overlay)
# ---------------------------------------------------------------------------
class QuickSettingsDialog(QDialog):
    def __init__(
        self,
        cfg: BotConfig,
        on_roll_delay_changed: Optional[Callable[[int], None]] = None,
        on_open_full_settings: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
        on_eco_changed: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.on_roll_delay_changed = on_roll_delay_changed
        self.on_open_full_settings = on_open_full_settings
        self.on_eco_changed = on_eco_changed
        self._dirty: bool = False
        self.setWindowTitle("Điều Khiển Nhanh")
        if not getattr(cfg, "dnd_mode", True):
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(390, 310)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        tabs = QTabWidget()

        # Tab 1: Speed & Eco
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        init_delay = max(300, min(2000, int(cfg.roll_delay_ms)))
        self.spd_lbl = QLabel(f"TỐC ĐỘ ROLL: {init_delay} ms")
        self.spd_lbl.setStyleSheet("font-weight: 800; color: #7DD3FC;")
        self.spd_slider = QSlider(Qt.Orientation.Horizontal)
        self.spd_slider.setRange(300, 2000)
        self.spd_slider.setValue(init_delay)
        self.spd_slider.valueChanged.connect(self._on_speed)
        l1.addWidget(self.spd_lbl)
        l1.addWidget(self.spd_slider)

        init_eco = max(0, min(100, int(cfg.eco_threshold)))
        self.eco_lbl = QLabel(f"NGƯỠNG ECO: {init_eco} vàng")
        self.eco_slider = QSlider(Qt.Orientation.Horizontal)
        self.eco_slider.setRange(0, 100)
        self.eco_slider.setValue(init_eco)
        self.eco_slider.valueChanged.connect(self._on_eco)
        l1.addWidget(self.eco_lbl)
        l1.addWidget(self.eco_slider)
        l1.addStretch()
        tabs.addTab(t1, "Tốc Độ & ECO")

        # Tab 2: Quick Hotkeys
        t2 = QWidget()
        g2 = QGridLayout(t2)
        self._mini: Dict[str, QLineEdit] = {}
        for r, (attr, lbl) in enumerate([
            ("hotkey_auto", "Phím Auto (F2):"),
            ("hotkey_xa", "Phím Xả Vàng (F3):"),
            ("hotkey_roll", "Phím Roll (F4):"),
            ("hotkey_overlay", "Bật/Tắt HUD (F9):"),
        ]):
            g2.addWidget(QLabel(lbl), r, 0)
            ed = QLineEdit(getattr(cfg, attr))
            ed.setObjectName("mini_hk")
            g2.addWidget(ed, r, 1)
            self._mini[attr] = ed
        save_hk = QPushButton("LƯU PHÍM TẮT")
        save_hk.setObjectName("primary_btn")
        save_hk.clicked.connect(self._save_mini)
        g2.addWidget(save_hk, 4, 0, 1, 2)
        tabs.addTab(t2, "Phím Tắt")

        lay.addWidget(tabs, 1)

        more_btn = QPushButton("⚙️ Cài Đặt Khác...")
        more_btn.clicked.connect(self._open_full)
        lay.addWidget(more_btn)

    def _on_speed(self, val: int) -> None:
        clamped = max(300, min(2000, int(val)))
        self.spd_lbl.setText(f"TỐC ĐỘ ROLL: {clamped} ms")
        self.cfg.roll_delay_ms = clamped
        self._dirty = True
        if self.on_roll_delay_changed:
            self.on_roll_delay_changed(clamped)
        else:
            self.cfg.save()

    def _on_eco(self, val: int) -> None:
        clamped = max(0, min(100, int(val)))
        self.eco_lbl.setText(f"NGƯỠNG ECO: {clamped} vàng")
        self.cfg.eco_threshold = clamped
        self._dirty = True
        self.cfg.save()
        if self.on_eco_changed:
            self.on_eco_changed(clamped)

    def _save_mini(self) -> None:
        validated, err = _validate_hotkey_updates(self.cfg, self._mini)
        if validated is None:
            QMessageBox.warning(
                self,
                "Phím tắt không hợp lệ",
                f"{err}\n\nVui lòng sửa lại phím tắt hợp lệ và không trùng lặp trước khi lưu.",
            )
            return
        for attr, canonical in validated.items():
            setattr(self.cfg, attr, canonical)
            self._mini[attr].setText(canonical)
        self.cfg.save()
        self._dirty = False
        self.accept()

    def done(self, r: int) -> None:
        if self._dirty:
            self.cfg.save()
            self._dirty = False
        super().done(r)

    def _open_full(self) -> None:
        self.accept()
        if self.on_open_full_settings:
            self.on_open_full_settings()


# ---------------------------------------------------------------------------
# 5. User Guide Dialog
# ---------------------------------------------------------------------------
class GuideDialog(QDialog):
    def __init__(self, cfg: BotConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("📖 Hướng Dẫn Sử Dụng Hextech TFT")
        self.resize(580, 560)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        hdr = QLabel("📘 CẨM NANG SỬ DỤNG HEXTECH TFT")
        hdr.setStyleSheet("font-size: 16px; font-weight: 900; color: #7DD3FC;")
        lay.addWidget(hdr)

        card = QFrame()
        card.setObjectName("glass_card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(10)

        guide_html = f"""
        <p><b style="color:#38BDF8;">💡 BƯỚC 1: ĐỊNH VỊ KHUNG TRƯỚC KHI CHƠI</b><br/>
        • Mặc định <b>Tự nhận Shop &amp; Vàng (Auto-ROI)</b> tự bám cửa sổ TFT Standalone ở mọi độ phân giải.<br/>
        • Nếu muốn căn tay: bấm <b>[{cfg.hotkey_dinh_vi.upper()}]</b> kéo khung 5 ô cửa hàng, <b>[{cfg.hotkey_dinh_vi_vang.upper()}]</b> kéo sát ô số vàng, <b>[{cfg.hotkey_dinh_vi_bc.upper()}]</b> căn 28 ô sa bàn.</p>

        <p><b style="color:#34D399;">💡 BƯỚC 2: SỬ DỤNG TRONG TRẬN ĐẤU</b><br/>
        • Chọn đội hình MetaTFT hoặc bấm <b>[ĐỒNG BỘ ĐỘI HÌNH]</b> từ Riot / nhập mã Team Planner.<br/>
        • Bấm <b>[{cfg.hotkey_auto.upper()}]</b> để Bật / Tắt Auto bot tự quét và mua tướng.<br/>
        • Bấm <b>[{cfg.hotkey_roll.upper()}]</b> để Bật / Tắt Tự động Roll giữ lãi (chỉ roll khi Vàng &gt; ECO).<br/>
        • Bấm <b>[{cfg.hotkey_xa.upper()}]</b> để Xả Vàng tốc hành (bỏ qua ECO, tự dừng sau 3 lần hết tiền).<br/>
        • Bấm <b>[{cfg.hotkey_scout.upper()}]</b> để Soi 7 Nhà báo tranh bài &amp; cánh địch.<br/>
        • Bấm <b>[{cfg.hotkey_dao.upper()}]</b> để Đảo Bài đối xứng trái ⇄ phải né Carry địch.<br/>
        • Bấm <b>[{cfg.hotkey_overlay.upper()}]</b> để Ẩn / Hiện Bảng Overlay trượt ở mép trên màn hình.<br/>
        • Giữ chuột trái bất kỳ lúc nào để bot lập tức nhường tay 100%.</p>

        <p><b style="color:#C084FC;">🤖 COMPUTER-USE AGENT (22+ THAO TÁC) &amp; SAFE CO-PILOT</b><br/>
        • Mặc định <b>Safe Co-Pilot = BẬT</b>: khóa cứng 100% chuột/phím tự động. Bật <b>Mũi tên Agent (Shadow HUD)</b> để xem trực tiếp mũi tên kế hoạch (Mua/Khóa Shop, Kéo lên sân, Xếp bài MetaTFT, Ghép 2 mảnh BIS, Mở gói rèn, Dùng Nam Châm/Búa Rèn/Máy Nhân Bản, Đổi/Chọn Lõi, Nhặt hộp, Đi Chợ) với <b>0 click Win32</b>.<br/>
        • Khi tắt Safe Mode, Agent tự động nhường tay khi bạn giữ chuột trái hoặc vừa di chuyển chuột trong <b>1.5s</b> (hoặc 350ms khi tắt DND), xác minh lại thị giác sau hành động và tự khóa vòng lặp 5s nếu thất bại 3 lần.</p>

        <p><b style="color:#A5B4FC;">🌙 CHẾ ĐỘ KHÔNG LÀM PHIỀN (DND — MẶC ĐỊNH BẬT)</b><br/>
        • Tự động ẩn toàn bộ Overlay &amp; 7 lớp HUD, tắt âm thanh giao diện và chặn phím tắt toàn cục khi bạn Alt-Tab ra ngoài TFT (Chrome, VS Code, ứng dụng làm việc).<br/>
        • Thu gọn cửa sổ sẽ ẩn gọn xuống <b>Khay hệ thống (System Tray)</b> không hiện thông báo pop-up. Bấm biểu tượng khay hoặc nút <b>🌙 DND</b> để bật/tắt nhanh bất kỳ lúc nào.</p>

        <p><b style="color:#FBBF24;">⚠️ LƯU Ý KỸ THUẬT</b><br/>
        • Đặt game TFT ở chế độ <b>Không Viền (Borderless)</b> hoặc Cửa sổ để lớp phủ Overlay nổi mượt mà.<br/>
        • Bấm <b>[{cfg.hotkey_cat.upper()}]</b> để cắt nhanh ảnh thẻ tướng vào bộ nhận diện tùy chỉnh nếu cần.</p>
        """
        lbl = QLabel(guide_html)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("font-size: 12px; line-height: 1.5; color: #E2E8F0;")
        cl.addWidget(lbl)
        lay.addWidget(card, 1)

        ok_btn = QPushButton("ĐÃ HIỂU")
        ok_btn.setObjectName("primary_btn")
        ok_btn.clicked.connect(self.accept)
        lay.addWidget(ok_btn)


# ---------------------------------------------------------------------------
# 6. Full-Screen Rubber-Band ROI Selector Overlay (F6 / F7 / F8 / F11)
# ---------------------------------------------------------------------------
class ROISelectorOverlay(QWidget):
    """Translucent full-screen selector to draw Shop (F7), Gold (F8), Board (F11), or Custom Template (F6)."""

    region_selected = Signal(str, list)  # (mode, [x, y, w, h])

    def __init__(self, mode: str, hint_text: str) -> None:
        super().__init__(None)
        self.mode = mode
        self.hint_text = hint_text
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        # Anchor to a single target screen to prevent Windows mixed-DPI virtualGeometry dead gaps
        scr = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self._target_screen = scr
        if scr is not None:
            if self.windowHandle() is not None:
                self.windowHandle().setScreen(scr)
            self.setGeometry(scr.geometry())

    def showEvent(self, ev) -> None:
        if self._target_screen is not None and self.windowHandle() is not None:
            self.windowHandle().setScreen(self._target_screen)
        super().showEvent(ev)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(6, 12, 24, 110))
        p.setPen(QColor("#7DD3FC"))
        p.drawText(QRect(0, 36, self.width(), 40), Qt.AlignmentFlag.AlignHCenter, f"{self.hint_text}  (ESC để hủy)")

        if self._origin and self._current:
            r = QRect(self._origin, self._current).normalized()
            p.fillRect(r, QColor(56, 189, 248, 45))
            p.setPen(QPen(QColor("#38BDF8"), 2))
            p.drawRect(r)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(r.topLeft() + QPoint(4, -6), f"{r.width()}×{r.height()}")

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._origin = ev.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, ev) -> None:
        if self._origin is not None:
            self._current = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._origin and self._current:
            r = QRect(self._origin, self._current).normalized()
            g_pos = self.mapToGlobal(r.topLeft())
            scr = self._target_screen or QGuiApplication.primaryScreen()
            if scr is not None:
                geo = scr.geometry()
                phys_l = geo.x()
                phys_t = geo.y()
                dpr = max(1.0, float(scr.devicePixelRatio() or 1.0))
                px = phys_l + int(round((g_pos.x() - phys_l) * dpr))
                py = phys_t + int(round((g_pos.y() - phys_t) * dpr))
                pw = int(round(r.width() * dpr))
                ph = int(round(r.height() * dpr))
            else:
                dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
                px = int(round(g_pos.x() * dpr))
                py = int(round(g_pos.y() * dpr))
                pw = int(round(r.width() * dpr))
                ph = int(round(r.height() * dpr))
            self._origin = None
            self._current = None
            self.hide()
            if pw >= 10 and ph >= 10:
                rect_list = [px, py, pw, ph]
                if self.mode == "capture_tpl":
                    # Defer capture 80ms after hide() so DWM finishes compositing away translucent overlay tint
                    QTimer.singleShot(80, lambda rl=rect_list: self._deferred_capture_template(rl))
                    return
                else:
                    self.region_selected.emit(self.mode, rect_list)
            self.close()

    def _deferred_capture_template(self, rect_list: List[int]) -> None:
        try:
            self._save_custom_template(rect_list)
        finally:
            self.close()

    def _save_custom_template(self, rect_list: List[int]) -> None:
        try:
            bgr = grab_region_bgr(rect_list)
        finally:
            close_mss()
        if bgr is None or getattr(bgr, "size", 0) == 0:
            QMessageBox.warning(
                None,
                "Lỗi Chụp Ảnh Tướng (F6)",
                "Không thể chụp được vùng màn hình đã chọn. Hãy thử kéo lại vùng ảnh tướng.",
            )
            return
        name, ok = QInputDialog.getText(None, "Lưu Ảnh Tướng (F6)", "Nhập tên tướng (VD: 4_Ahri hoặc Draven):")
        if not ok or not name.strip():
            return
        ensure_dirs()
        safe = "".join(ch for ch in name.strip() if ch.isalnum() or ch in "_-")
        if not safe:
            safe = "custom_champ"
        out_p = CUSTOM_TEMPLATES_DIR / f"{safe}.png"
        try:
            enc_ok, enc = cv2.imencode(".png", bgr)
            if not enc_ok or enc is None:
                raise RuntimeError("cv2.imencode('.png') thất bại.")
            out_p.write_bytes(enc.tobytes())
        except Exception as exc:
            QMessageBox.warning(
                None,
                "Lỗi Lưu Ảnh Tướng (F6)",
                f"Không thể lưu ảnh mẫu '{out_p.name}':\n{exc}",
            )
            return
        self.region_selected.emit("capture_tpl", rect_list)

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.close()


# ---------------------------------------------------------------------------
# 7. Interactive Augment Advisor Dialog (Apple Liquid Glass — Set 19)
# ---------------------------------------------------------------------------
_DARK_POPUP_QSS = (
    "QAbstractItemView {"
    " background-color: #0B1526; color: #F8FAFC;"
    " border: 1px solid rgba(56, 189, 248, 0.55); border-radius: 8px;"
    " selection-background-color: rgba(56, 189, 248, 0.32); selection-color: #FFFFFF;"
    " padding: 3px; font-size: 11px; outline: none; }"
    "QAbstractItemView::item { padding: 4px 8px; border-radius: 5px; color: #F8FAFC; }"
    "QAbstractItemView::item:hover { background: rgba(56, 189, 248, 0.22); }"
)

_AUG_DLG_RARITY_META: Dict[str, Tuple[str, str, str]] = {
    "silver": ("Silver", "Bạc", "#CBD5E1"),
    "bac": ("Silver", "Bạc", "#CBD5E1"),
    "1": ("Silver", "Bạc", "#CBD5E1"),
    "gold": ("Gold", "Vàng", "#FBBF24"),
    "vang": ("Gold", "Vàng", "#FBBF24"),
    "2": ("Gold", "Vàng", "#FBBF24"),
    "prismatic": ("Prismatic", "Kim Cương", "#E879F9"),
    "kim cuong": ("Prismatic", "Kim Cương", "#E879F9"),
    "3": ("Prismatic", "Kim Cương", "#E879F9"),
}

_AUG_DLG_CAT_META: Dict[str, Tuple[str, str, str]] = {
    "econ": ("econ", "Kinh tế", "#FBBF24"),
    "economy": ("econ", "Kinh tế", "#FBBF24"),
    "kinh te": ("econ", "Kinh tế", "#FBBF24"),
    "combat": ("combat", "Giao tranh", "#FB7185"),
    "giao tranh": ("combat", "Giao tranh", "#FB7185"),
    "item": ("item", "Trang bị", "#38BDF8"),
    "items": ("item", "Trang bị", "#38BDF8"),
    "trang bi": ("item", "Trang bị", "#38BDF8"),
    "emblem": ("emblem", "Ấn Tộc/Hệ", "#C084FC"),
    "trait": ("emblem", "Ấn Tộc/Hệ", "#C084FC"),
    "an": ("emblem", "Ấn Tộc/Hệ", "#C084FC"),
    "an toc/he": ("emblem", "Ấn Tộc/Hệ", "#C084FC"),
    "reroll": ("reroll", "Roll", "#34D399"),
    "roll": ("reroll", "Roll", "#34D399"),
    "hero": ("hero", "Anh hùng", "#FDE047"),
    "anh hung": ("hero", "Anh hùng", "#FDE047"),
}

_TIER_ORDER: Dict[str, int] = {"S+": 6, "S": 5, "A": 4, "B": 3, "C": 2, "D": 1}


def _clean_aug_desc(desc: Any) -> str:
    txt = str(desc or "")
    txt = re.sub(r"<br\s*/?>", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _norm_rarity_info(raw: Any) -> Tuple[str, str, str]:
    key = strip_accents(str(raw or "")).strip().lower()
    return _AUG_DLG_RARITY_META.get(key, ("Gold", "Vàng", "#FBBF24"))


def _norm_cat_info(raw: Any) -> Tuple[str, str, str]:
    txt = str(raw or "").strip()
    key = strip_accents(txt).lower()
    if key in _AUG_DLG_CAT_META:
        return _AUG_DLG_CAT_META[key]
    for k, val in _AUG_DLG_CAT_META.items():
        if len(k) > 2 and k in key:
            return val
    return (key, txt[:12] or "Đa dụng", "#7DD3FC")


def _infer_categories_from_text(
    name: str,
    en_name: str,
    desc: str,
    traits: List[str],
    grants_emblem: bool = False,
) -> List[str]:
    dl = strip_accents(f"{name} {en_name} {desc}").lower()
    name_low = (name or "").lower()
    cats: List[str] = []
    if (
        traits
        or bool(grants_emblem)
        or any(k in dl for k in ("emblem", "crest", "crown", "circlet", "huy hieu", "vuong mien", "vong tron"))
        or bool(re.search(r"(?:^|\s)ấn(?:\s|$)", name_low))
    ):
        cats.append("Ấn Tộc/Hệ")
    if any(k in dl for k in ("vang", "gold", "loi tuc", "interest", "xp", "kinh nghiem")):
        cats.append("Kinh tế")
    if any(k in dl for k in ("doi lai", "reroll", "mien phi", "ticket", "luot doi")):
        cats.append("Roll")
    if any(k in dl for k in ("trang bi", "manh", "tao tac", "anh sang", "pandora", "gang dao tac", "anvil", "goi trang bi")):
        cats.append("Trang bị")
    if any(k in dl for k in ("sat thuong", "giap", "khang phep", "hoi mau", "hut mau", "toc do danh", "la chan", "mau toi da", "chi mang")):
        cats.append("Giao tranh")
    return cats[:3] or ["Đa dụng"]


def _parse_avg_num(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(str(val).strip().lstrip("#"))
        if 1.0 <= f <= 8.5:
            return f
    except (TypeError, ValueError):
        pass
    return None


def _breakdown_color_hex(line: str) -> str:
    s = line.lstrip()
    if s.startswith(("✓", "+", "★", "✅")):
        return "#6EE7B7"
    if s.startswith(("-", "✕", "✖", "↻")):
        return "#FDA4AF"
    if s.startswith("⚠"):
        return "#FBBF24"
    return "#CBD5E1"


class _AccentFilterProxy(QSortFilterProxyModel):
    """Accent-insensitive Vietnamese/English substring filter over QStandardItemModel."""

    SEARCH_ROLE = Qt.ItemDataRole.UserRole
    NAME_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._query = ""

    def set_query(self, text: str) -> None:
        self._query = strip_accents(str(text or "")).strip().lower()
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        if not self._query:
            return True
        idx = self.sourceModel().index(source_row, 0, source_parent)
        hay = str(idx.data(self.SEARCH_ROLE) or "")
        return all(tok in hay for tok in self._query.split())


class _ScoreGradientBar(QWidget):
    """Crisp QPainter horizontal gradient score bar (0..100)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._score: float = 0.0
        self.setFixedHeight(8)

    def set_score(self, score: float) -> None:
        self._score = max(0.0, min(100.0, float(score or 0.0)))
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 23, 42, 210))
        p.drawRoundedRect(r, 4.0, 4.0)

        fw = max(0.0, r.width() * (self._score / 100.0))
        if fw >= 3.0:
            grad = QLinearGradient(0.0, 0.0, r.width(), 0.0)
            grad.setColorAt(0.0, QColor("#EF4444"))
            grad.setColorAt(0.45, QColor("#F59E0B"))
            grad.setColorAt(0.76, QColor("#34D399"))
            grad.setColorAt(1.0, QColor("#FDE047"))
            p.setBrush(grad)
            p.drawRoundedRect(QRectF(0.0, 0.0, fw, r.height()), 4.0, 4.0)


class _AugmentCompareCard(QFrame):
    """Side-by-side Liquid Glass comparison card for Tab 1 (So sánh 3 Lõi)."""

    marked_picked = Signal(str)

    def __init__(self, slot_idx: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.slot_idx = slot_idx
        self._aug_name = ""
        self.setObjectName("aug_cmp_card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 11, 12, 11)
        lay.setSpacing(7)

        # Top row: Rank + Tier + Score + Meta + Rarity
        top = QHBoxLayout()
        top.setSpacing(5)
        self.rank_lbl = QLabel(f"#{slot_idx + 1}")
        self.rank_lbl.setStyleSheet(
            "background: rgba(255,255,255,0.10); color: #CBD5E1; border-radius: 7px;"
            " padding: 2px 7px; font-size: 11px; font-weight: 900;"
        )
        top.addWidget(self.rank_lbl)

        self.tier_lbl = QLabel("--")
        self.tier_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tier_lbl.setFixedSize(30, 24)
        top.addWidget(self.tier_lbl)

        self.score_lbl = QLabel("--đ")
        self.score_lbl.setStyleSheet("font-size: 14px; font-weight: 900; color: #F8FAFC;")
        top.addWidget(self.score_lbl)

        self.meta_lbl = QLabel("")
        self.meta_lbl.setStyleSheet(
            "background: rgba(30,58,138,0.45); color: #BAE6FD; border: 1px solid rgba(56,189,248,0.38);"
            " border-radius: 6px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
        )
        self.meta_lbl.setVisible(False)
        top.addWidget(self.meta_lbl)

        top.addStretch()

        self.rarity_lbl = QLabel("")
        self.rarity_lbl.setVisible(False)
        top.addWidget(self.rarity_lbl)
        lay.addLayout(top)

        # VI + EN Name
        self.name_lbl = QLabel(f"Ô Lõi #{slot_idx + 1} (trống)")
        self.name_lbl.setWordWrap(True)
        self.name_lbl.setStyleSheet("font-size: 14px; font-weight: 900; color: #F8FAFC;")
        lay.addWidget(self.name_lbl)

        self.en_lbl = QLabel("")
        self.en_lbl.setStyleSheet("font-size: 10px; color: #94A3B8; font-weight: 600;")
        self.en_lbl.setVisible(False)
        lay.addWidget(self.en_lbl)

        # Action badge pill
        self.action_lbl = QLabel("Chọn lõi ở ô trên để phân tích")
        self.action_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.action_lbl.setFixedHeight(25)
        lay.addWidget(self.action_lbl)

        # Category chips + trait tags row
        self.tags_wrap = QHBoxLayout()
        self.tags_wrap.setSpacing(4)
        self.tags_wrap.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.tags_wrap)

        # Custom gradient score bar
        self.score_bar = _ScoreGradientBar()
        lay.addWidget(self.score_bar)

        # Dark inset breakdown box (2-3 VI reasons)
        self.bd_box = QFrame()
        self.bd_box.setObjectName("bd_inset")
        self.bd_box.setStyleSheet(
            "QFrame#bd_inset { background: rgba(6, 11, 22, 0.78);"
            " border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 9px; }"
        )
        self.bd_lay = QVBoxLayout(self.bd_box)
        self.bd_lay.setContentsMargins(9, 7, 9, 7)
        self.bd_lay.setSpacing(3)
        lay.addWidget(self.bd_box)

        # Compact resolved description (full in tooltip)
        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setMaximumHeight(64)
        self.desc_lbl.setStyleSheet("font-size: 10.5px; color: #94A3B8;")
        lay.addWidget(self.desc_lbl)

        # Reroll EV hint
        self.ev_lbl = QLabel("")
        self.ev_lbl.setStyleSheet("font-size: 10.5px; font-weight: 700; color: #94A3B8;")
        self.ev_lbl.setVisible(False)
        lay.addWidget(self.ev_lbl)

        lay.addStretch(1)

        # Mark picked button
        self.btn_pick = QPushButton("✓ Đánh dấu đã lấy")
        self.btn_pick.setFixedHeight(30)
        self.btn_pick.setEnabled(False)
        self.btn_pick.clicked.connect(self._on_mark_picked)
        lay.addWidget(self.btn_pick)

        self.set_empty()

    def _clear_layout(self, layout: QHBoxLayout | QVBoxLayout) -> None:
        while layout.count():
            it = layout.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _on_mark_picked(self) -> None:
        if self._aug_name:
            self.marked_picked.emit(self._aug_name)

    def set_empty(self) -> None:
        self._aug_name = ""
        self.setStyleSheet(
            "QFrame#aug_cmp_card { background: rgba(15, 23, 42, 0.44);"
            " border: 1px dashed rgba(148, 163, 184, 0.28); border-radius: 14px; }"
        )
        self.rank_lbl.setText(f"Ô #{self.slot_idx + 1}")
        self.rank_lbl.setStyleSheet(
            "background: rgba(255,255,255,0.08); color: #94A3B8; border-radius: 7px;"
            " padding: 2px 7px; font-size: 10px; font-weight: 800;"
        )
        self.tier_lbl.setText("--")
        self.tier_lbl.setStyleSheet(
            "background: rgba(15,23,42,0.80); color: #64748B; border: 1px solid rgba(148,163,184,0.30);"
            " border-radius: 7px; font-size: 11px; font-weight: 900;"
        )
        self.score_lbl.setText("--đ")
        self.meta_lbl.setVisible(False)
        self.rarity_lbl.setVisible(False)
        self.name_lbl.setText(f"Ô Lõi #{self.slot_idx + 1}")
        self.name_lbl.setStyleSheet("font-size: 14px; font-weight: 800; color: #64748B;")
        self.en_lbl.setVisible(False)
        self.action_lbl.setText("Nhập tên lõi hoặc chờ OCR trong trận")
        self.action_lbl.setStyleSheet(
            "background: rgba(255,255,255,0.04); color: #64748B; border: 1px solid rgba(255,255,255,0.08);"
            " border-radius: 8px; font-size: 10px; font-weight: 700;"
        )
        self._clear_layout(self.tags_wrap)
        self.score_bar.set_score(0.0)
        self._clear_layout(self.bd_lay)
        ph = QLabel("• Chọn lõi ở ô tìm kiếm phía trên để xem phân tích chi tiết.")
        ph.setWordWrap(True)
        ph.setStyleSheet("font-size: 10.5px; color: #64748B;")
        self.bd_lay.addWidget(ph)
        self.desc_lbl.setText("")
        self.desc_lbl.setToolTip("")
        self.ev_lbl.setVisible(False)
        self.btn_pick.setEnabled(False)

    def set_choice(self, ch: Dict[str, Any], rank: int) -> None:
        name = str(ch.get("name") or ch.get("raw") or "").strip()
        if not name:
            self.set_empty()
            return
        self._aug_name = name
        en_name = str(ch.get("en_name") or "").strip()
        tier = str(ch.get("tier") or "B").upper()
        tier_hex = TIER_COLORS.get(tier, "#38BDF8")
        try:
            score = float(ch.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        is_best = bool(ch.get("is_best")) or (rank == 1 and not bool(ch.get("reroll_recommended")))
        reroll = bool(ch.get("reroll_recommended"))
        pivot = str(ch.get("pivot_comp_title") or "").strip()

        # Card outer styling
        if is_best and not reroll:
            self.setStyleSheet(
                "QFrame#aug_cmp_card {"
                " background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 rgba(253,224,71,0.14), stop:0.35 rgba(15,23,42,0.80), stop:1 rgba(7,12,24,0.92));"
                " border: 1.8px solid rgba(253,224,71,0.85); border-radius: 14px; }"
            )
            self.rank_lbl.setText("#1 ★")
            self.rank_lbl.setStyleSheet(
                "background: rgba(245,158,11,0.92); color: #061222; border-radius: 7px;"
                " padding: 2px 8px; font-size: 11px; font-weight: 900;"
            )
        elif reroll:
            self.setStyleSheet(
                "QFrame#aug_cmp_card {"
                " background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 rgba(225,29,72,0.12), stop:0.4 rgba(15,23,42,0.78), stop:1 rgba(7,12,24,0.90));"
                " border: 1.4px solid rgba(251,113,133,0.62); border-radius: 14px; }"
            )
            self.rank_lbl.setText(f"#{rank}")
            self.rank_lbl.setStyleSheet(
                "background: rgba(251,113,133,0.22); color: #FDA4AF; border-radius: 7px;"
                " padding: 2px 8px; font-size: 11px; font-weight: 900;"
            )
        else:
            self.setStyleSheet(
                "QFrame#aug_cmp_card {"
                " background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 rgba(255,255,255,0.07), stop:1 rgba(10,18,34,0.84));"
                " border: 1px solid rgba(255,255,255,0.15); border-top: 1px solid rgba(255,255,255,0.28); border-radius: 14px; }"
            )
            self.rank_lbl.setText(f"#{rank}")
            self.rank_lbl.setStyleSheet(
                "background: rgba(56,189,248,0.20); color: #7DD3FC; border-radius: 7px;"
                " padding: 2px 8px; font-size: 11px; font-weight: 900;"
            )

        self.tier_lbl.setText(tier)
        self.tier_lbl.setStyleSheet(
            f"background: rgba(10,18,34,0.90); color: {tier_hex}; border: 1.5px solid {tier_hex};"
            " border-radius: 7px; font-size: 12px; font-weight: 900;"
        )
        self.score_lbl.setText(f"{score:.0f}đ")

        avg_num = _parse_avg_num(ch.get("avg_place"))
        meta_tier = str(ch.get("meta_tier") or "").strip().upper()
        if avg_num is not None:
            self.meta_lbl.setText(f"#{avg_num:.2f}")
            self.meta_lbl.setToolTip(f"Meta {meta_tier} • Avg #{avg_num:.2f}" if meta_tier else f"Avg #{avg_num:.2f}")
            self.meta_lbl.setVisible(True)
        elif meta_tier:
            self.meta_lbl.setText(f"Meta {meta_tier}")
            self.meta_lbl.setToolTip(f"Meta Tier {meta_tier}")
            self.meta_lbl.setVisible(True)
        else:
            self.meta_lbl.setVisible(False)

        _, rar_vi, rar_hex = _norm_rarity_info(ch.get("rarity"))
        self.rarity_lbl.setText(rar_vi)
        self.rarity_lbl.setStyleSheet(
            f"background: rgba(15,23,42,0.85); color: {rar_hex}; border: 1px solid {rar_hex};"
            " border-radius: 6px; padding: 1px 7px; font-size: 10px; font-weight: 800;"
        )
        self.rarity_lbl.setVisible(True)

        self.name_lbl.setText(name)
        self.name_lbl.setStyleSheet("font-size: 14px; font-weight: 900; color: #F8FAFC;")
        if en_name and en_name.lower() != name.lower():
            self.en_lbl.setText(en_name)
            self.en_lbl.setVisible(True)
        else:
            self.en_lbl.setVisible(False)

        # Action badge
        badge_txt = str(ch.get("badge") or "").strip()
        if reroll:
            b_txt = badge_txt if ("đổi" in badge_txt.lower() or "reroll" in badge_txt.lower()) else "↻ NÊN ĐỔI Ô NÀY"
            b_col, b_bg = "#FDA4AF", "rgba(225,29,72,0.26)"
        elif pivot:
            b_txt = badge_txt or f"🔄 XOAY BÀI: {pivot[:16]}"
            b_col, b_bg = "#E9D5FF", "rgba(168,85,247,0.26)"
        elif is_best and tier in ("S+", "S"):
            b_txt = badge_txt or "★ CHỌN NGAY"
            b_col, b_bg = "#FEF08A", "rgba(245,158,11,0.28)"
        elif tier == "S":
            b_txt = badge_txt or "★ RẤT MẠNH"
            b_col, b_bg = "#FDE68A", "rgba(245,158,11,0.22)"
        elif tier == "A":
            b_txt = badge_txt or "✓ NÊN LẤY"
            b_col, b_bg = "#6EE7B7", "rgba(16,185,129,0.22)"
        else:
            b_txt = badge_txt or "△ TẠM ĐƯỢC"
            b_col, b_bg = "#7DD3FC", "rgba(56,189,248,0.18)"

        self.action_lbl.setText(b_txt)
        self.action_lbl.setStyleSheet(
            f"background: {b_bg}; color: {b_col}; border: 1px solid {b_col};"
            " border-radius: 8px; font-size: 11px; font-weight: 900; padding: 0px 8px;"
        )

        # Category chips + Trait tags
        self._clear_layout(self.tags_wrap)
        cats = ch.get("categories") or []
        if isinstance(cats, str):
            cats = [cats]
        traits = ch.get("traits") or []
        shown = 0
        for c in list(cats)[:3]:
            _, c_vi, c_hex = _norm_cat_info(c)
            pill = QLabel(c_vi)
            pill.setStyleSheet(
                f"background: rgba(15,23,42,0.82); color: {c_hex}; border: 1px solid {c_hex};"
                " border-radius: 6px; padding: 1px 6px; font-size: 9.5px; font-weight: 800;"
            )
            self.tags_wrap.addWidget(pill)
            shown += 1
        for tr_name in list(traits)[:max(0, 4 - shown)]:
            tp = QLabel(f"⬡ {tr_name}")
            tp.setStyleSheet(
                "background: rgba(168,85,247,0.18); color: #E9D5FF; border: 1px solid rgba(192,132,252,0.52);"
                " border-radius: 6px; padding: 1px 6px; font-size: 9.5px; font-weight: 700;"
            )
            self.tags_wrap.addWidget(tp)
        self.tags_wrap.addStretch()

        self.score_bar.set_score(score)

        # Breakdown box (2-3 VI lines)
        self._clear_layout(self.bd_lay)
        bd_lines: List[str] = []
        raw_bd = ch.get("breakdown")
        if isinstance(raw_bd, (list, tuple)):
            for it in raw_bd:
                txt = str(it.get("text") or it.get("label") or it.get("reason") or "").strip() if isinstance(it, dict) else str(it or "").strip()
                if txt:
                    bd_lines.append(txt)
        elif isinstance(raw_bd, str) and raw_bd.strip():
            bd_lines.extend([x.strip() for x in raw_bd.splitlines() if x.strip()])
        reason = str(ch.get("reason") or "").strip()
        if reason and not any(reason.lower() in b.lower() for b in bd_lines):
            bd_lines.append(reason)
        if pivot and not any(pivot.lower() in b.lower() for b in bd_lines):
            bd_lines.append(f"✓ Gợi ý xoay bài: {pivot}")
        if not bd_lines:
            bd_lines.append("• Lõi đa dụng cân bằng")

        for ln in bd_lines[:3]:
            display_ln = ln if ln[0] in ("✓", "+", "★", "✅", "⚠", "-", "✕", "✖", "↻", "•") else f"• {ln}"
            lbl = QLabel(display_ln)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"font-size: 10.5px; font-weight: 600; color: {_breakdown_color_hex(display_ln)};")
            self.bd_lay.addWidget(lbl)

        # Compact resolved description + full tooltip
        full_desc = _clean_aug_desc(ch.get("desc"))
        short_desc = (full_desc[:108] + "…") if len(full_desc) > 110 else full_desc
        self.desc_lbl.setText(short_desc or "Chưa có mô tả chi tiết cho lõi này.")
        self.desc_lbl.setToolTip(full_desc or name)

        # Reroll EV hint
        reroll_ev = ch.get("reroll_ev")
        reroll_avail = ch.get("reroll_available", True)
        ev_val: Optional[float] = None
        if reroll_ev is not None:
            try:
                ev_val = float(reroll_ev)
            except (TypeError, ValueError):
                ev_val = None

        if reroll and reroll_avail:
            if ev_val is not None and ev_val > 0.0:
                ev_str = f"+EV {ev_val:.1f}đ" if ev_val < 25.0 else f"EV ~{ev_val:.0f}đ"
                self.ev_lbl.setText(f"↻ Nên đổi ô này ({ev_str})")
            else:
                self.ev_lbl.setText("↻ Nên đổi ô này nếu còn lượt")
            self.ev_lbl.setStyleSheet("font-size: 10.5px; font-weight: 800; color: #FDA4AF;")
            self.ev_lbl.setVisible(True)
        elif ev_val is not None and ev_val > 0.0:
            ev_str = f"+EV {ev_val:.1f}đ" if ev_val < 25.0 else f"EV ~{ev_val:.0f}đ"
            self.ev_lbl.setText(f"• Đổi ô này: {ev_str} • Giữ lượt nếu đã có lõi mạnh")
            self.ev_lbl.setStyleSheet("font-size: 10px; font-weight: 600; color: #94A3B8;")
            self.ev_lbl.setVisible(True)
        else:
            self.ev_lbl.setVisible(False)

        self.btn_pick.setEnabled(True)
        self.btn_pick.setObjectName("primary_btn" if (is_best and not reroll) else "")
        self.btn_pick.style().unpolish(self.btn_pick)
        self.btn_pick.style().polish(self.btn_pick)


class _AugmentTierRow(QFrame):
    """Single row in Tab 2 (Bảng Xếp Hạng Lõi Mùa 19) with rarity strip, tier badge, breakdown & '+ So sánh'."""

    add_to_compare = Signal(str)

    def __init__(self, row_data: Dict[str, Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._aug_name = str(row_data.get("name") or "").strip()
        self.setObjectName("aug_tier_row")
        self.setStyleSheet(
            "QFrame#aug_tier_row { background: rgba(255, 255, 255, 0.042);"
            " border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 11px; }"
            "QFrame#aug_tier_row:hover { background: rgba(56, 189, 248, 0.10);"
            " border-color: rgba(56, 189, 248, 0.45); }"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 7, 10, 7)
        lay.setSpacing(10)

        # Left rarity accent strip
        _, rar_vi, rar_hex = _norm_rarity_info(row_data.get("rarity"))
        strip = QFrame()
        strip.setFixedWidth(4)
        strip.setStyleSheet(f"background: {rar_hex}; border-radius: 2px; border: none;")
        lay.addWidget(strip)

        # Tier badge
        tier = str(row_data.get("tier") or "B").upper()
        t_hex = TIER_COLORS.get(tier, "#38BDF8")
        tier_lbl = QLabel(tier)
        tier_lbl.setFixedSize(34, 34)
        tier_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tier_lbl.setStyleSheet(
            f"background: rgba(10,18,34,0.88); color: {t_hex}; border: 1.5px solid {t_hex};"
            " border-radius: 9px; font-size: 13px; font-weight: 900;"
        )
        lay.addWidget(tier_lbl)

        # Center text block (wrapped in Ignored-width host so long names/tags NEVER push '+ So sánh' off-edge)
        mid_host = QWidget()
        mid_host.setMinimumWidth(0)
        mid_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        mid_host.setStyleSheet("background: transparent;")
        mid = QVBoxLayout(mid_host)
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(2)

        top = QHBoxLayout()
        top.setSpacing(5)
        nm_disp = (self._aug_name[:24] + "…") if len(self._aug_name) > 26 else self._aug_name
        nm_lbl = QLabel(nm_disp)
        nm_lbl.setMinimumWidth(0)
        nm_lbl.setStyleSheet("font-size: 12.5px; font-weight: 800; color: #F8FAFC;")
        top.addWidget(nm_lbl)

        en_name = str(row_data.get("en_name") or "").strip()
        if en_name and en_name.lower() != self._aug_name.lower() and len(self._aug_name) <= 22:
            en_disp = (en_name[:18] + "…") if len(en_name) > 20 else en_name
            en_lbl = QLabel(f"({en_disp})")
            en_lbl.setMinimumWidth(0)
            en_lbl.setStyleSheet("font-size: 10px; color: #64748B; font-weight: 600;")
            top.addWidget(en_lbl)

        rar_pill = QLabel(rar_vi)
        rar_pill.setStyleSheet(
            f"background: rgba(15,23,42,0.80); color: {rar_hex}; border: 1px solid {rar_hex};"
            " border-radius: 5px; padding: 0px 6px; font-size: 9.5px; font-weight: 800;"
        )
        top.addWidget(rar_pill)

        cats = row_data.get("categories") or []
        if isinstance(cats, str):
            cats = [cats]
        for c in list(cats)[:2]:
            _, c_vi, c_hex = _norm_cat_info(c)
            cp = QLabel(c_vi)
            cp.setStyleSheet(
                f"background: rgba(15,23,42,0.75); color: {c_hex}; border: 1px solid {c_hex};"
                " border-radius: 5px; padding: 0px 5px; font-size: 9.5px; font-weight: 700;"
            )
            top.addWidget(cp)

        for tr_n in list(row_data.get("traits") or [])[:1]:
            tp = QLabel(f"⬡ {tr_n}")
            tp.setStyleSheet(
                "background: rgba(168,85,247,0.16); color: #E9D5FF; border-radius: 5px;"
                " padding: 0px 5px; font-size: 9.5px; font-weight: 700;"
            )
            top.addWidget(tp)
        top.addStretch()
        mid.addLayout(top)

        # 1-line synergy breakdown
        bd = row_data.get("breakdown")
        syn_line = ""
        if isinstance(bd, (list, tuple)) and bd:
            first = bd[0]
            syn_line = str(first.get("text") or first.get("label") or "") if isinstance(first, dict) else str(first)
        if not syn_line:
            syn_line = str(row_data.get("reason") or "Lõi đa dụng cân bằng")
        syn_line = syn_line.strip()
        if syn_line and syn_line[0] not in ("✓", "+", "★", "✅", "⚠", "-", "✕", "✖", "↻", "•"):
            syn_line = f"• {syn_line}"
        syn_short = (syn_line[:78] + "…") if len(syn_line) > 80 else syn_line
        syn_lbl = QLabel(syn_short)
        syn_lbl.setMinimumWidth(0)
        syn_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        syn_lbl.setStyleSheet(f"font-size: 10.5px; font-weight: 600; color: {_breakdown_color_hex(syn_line)};")
        mid.addWidget(syn_lbl)

        # Short description
        full_desc = _clean_aug_desc(row_data.get("desc"))
        if full_desc:
            short_d = (full_desc[:84] + "…") if len(full_desc) > 86 else full_desc
            d_lbl = QLabel(short_d)
            d_lbl.setMinimumWidth(0)
            d_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            d_lbl.setStyleSheet("font-size: 10px; color: #94A3B8;")
            d_lbl.setToolTip(full_desc)
            mid.addWidget(d_lbl)
            self.setToolTip(f"{self._aug_name}\n{full_desc}")

        lay.addWidget(mid_host, 1)

        # Right metrics (Score + Meta Tier/Avg)
        right = QVBoxLayout()
        right.setSpacing(2)
        right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        try:
            sc_val = float(row_data.get("score") or 0.0)
        except (TypeError, ValueError):
            sc_val = 0.0
        sc_lbl = QLabel(f"{sc_val:.0f}đ")
        sc_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        sc_lbl.setStyleSheet(f"font-size: 14px; font-weight: 900; color: {t_hex};")
        right.addWidget(sc_lbl)

        avg_num = _parse_avg_num(row_data.get("avg_place"))
        meta_tier = str(row_data.get("meta_tier") or "").strip().upper()
        meta_parts: List[str] = []
        if meta_tier:
            meta_parts.append(f"Meta {meta_tier}")
        if avg_num is not None:
            meta_parts.append(f"#{avg_num:.2f}")
        if meta_parts:
            ml = QLabel(" • ".join(meta_parts))
            ml.setAlignment(Qt.AlignmentFlag.AlignRight)
            ml.setStyleSheet("font-size: 10px; font-weight: 700; color: #94A3B8;")
            right.addWidget(ml)
        lay.addLayout(right)

        # + So sánh button
        btn_cmp = QPushButton("+ So sánh")
        btn_cmp.setFixedSize(86, 30)
        btn_cmp.setStyleSheet(
            "QPushButton { background: rgba(56,189,248,0.18); color: #7DD3FC;"
            " border: 1px solid rgba(56,189,248,0.52); border-radius: 9px; font-size: 11px; font-weight: 800; padding: 2px 6px; }"
            "QPushButton:hover { background: rgba(56,189,248,0.36); color: #FFFFFF; }"
        )
        btn_cmp.clicked.connect(lambda _c, nm=self._aug_name: self.add_to_compare.emit(nm))
        lay.addWidget(btn_cmp)


class AugmentAdvisorDialog(QDialog):
    """Modeless Apple Liquid Glass Interactive Augment Advisor Dialog (980x720, Tab 1 Compare + Tab 2 Tier List)."""

    augment_marked_picked = Signal(str)

    def __init__(
        self,
        db: MetaTFTDatabase,
        advisor: Any,
        runner: Any = None,
        active_comp: Optional[MetaComp] = None,
        season: str = "19",
        stay_on_top: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.advisor = advisor
        self.runner = runner
        self.active_comp = active_comp
        self.season = str(season or getattr(db, "season", "19") or "19")

        self._stage: str = "2-1"
        self._live_active: bool = False
        self._live_payload: Optional[Dict[str, Any]] = None
        self._rarity_filter: str = ""
        self._stage_filter: str = ""
        self._category_filter: str = ""
        self._cached_rank_key: Optional[Tuple] = None
        self._cached_rank_rows: List[Dict[str, Any]] = []
        self._aug_lookup: Dict[str, Any] = {}

        self.setWindowTitle(f"⚡ Cố Vấn Lõi Nâng Cấp — Mùa {self.season}")
        if stay_on_top:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(980, 720)
        self.setMinimumSize(860, 620)
        self.setModal(False)

        # Shared autocomplete source model (VI + EN accent-insensitive)
        self._aug_model = QStandardItemModel(self)

        self._build_ui()
        self.refresh_augment_index()
        self.sync_from_runner()

    # ---- UI Construction ----
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # 1) Header Row
        hdr = QHBoxLayout()
        hdr.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.title_lbl = QLabel(f"⚡ CỐ VẤN LÕI NÂNG CẤP — MÙA {self.season}")
        self.title_lbl.setStyleSheet("font-size: 16px; font-weight: 900; color: #FDE047; letter-spacing: 0.4px;")
        self.subtitle_lbl = QLabel("Đội hình: Linh hoạt • Đã chọn: 0 lõi")
        self.subtitle_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; font-weight: 600;")
        title_col.addWidget(self.title_lbl)
        title_col.addWidget(self.subtitle_lbl)
        hdr.addLayout(title_col, 1)

        self.live_pill = QLabel("○ CHẾ ĐỘ THỦ CÔNG")
        self.live_pill.setFixedHeight(28)
        self.live_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._set_live_pill_visual(False, 0)
        hdr.addWidget(self.live_pill)

        self.btn_sync = QPushButton("🔄 Đồng bộ từ trận")
        self.btn_sync.setFixedHeight(30)
        self.btn_sync.clicked.connect(self.sync_from_runner)
        hdr.addWidget(self.btn_sync)
        root.addLayout(hdr)

        # 2) Shared Match Context Bar (QFrame#glass_card)
        ctx_card = QFrame()
        ctx_card.setObjectName("glass_card")
        cl = QHBoxLayout(ctx_card)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(8)

        lbl_st = QLabel("Vòng:")
        lbl_st.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8;")
        cl.addWidget(lbl_st)

        self._stage_btns: Dict[str, QPushButton] = {}
        for st in ("2-1", "3-2", "4-2"):
            b = QPushButton(st)
            b.setCheckable(True)
            b.setChecked(st == self._stage)
            b.setFixedSize(44, 26)
            b.clicked.connect(lambda _c, s=st: self._set_stage(s))
            self._stage_btns[st] = b
            cl.addWidget(b)
        self._style_stage_pills()

        lbl_hp = QLabel("HP:")
        lbl_hp.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8;")
        cl.addWidget(lbl_hp)
        self.hp_spin = QSpinBox()
        self.hp_spin.setRange(1, 100)
        self.hp_spin.setValue(100)
        self.hp_spin.setFixedSize(56, 28)
        self.hp_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hp_spin.valueChanged.connect(self._on_context_changed)
        cl.addWidget(self.hp_spin)

        lbl_g = QLabel("Vàng:")
        lbl_g.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8;")
        cl.addWidget(lbl_g)
        self.gold_spin = QSpinBox()
        self.gold_spin.setRange(0, 200)
        self.gold_spin.setValue(10)
        self.gold_spin.setFixedSize(58, 28)
        self.gold_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gold_spin.valueChanged.connect(self._on_context_changed)
        cl.addWidget(self.gold_spin)

        self._picked_combos: List[QComboBox] = []
        self._picked_proxies: List[_AccentFilterProxy] = []
        for idx, lbl_txt in enumerate(("Lõi 1:", "Lõi 2:")):
            l_p = QLabel(lbl_txt)
            l_p.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8;")
            cl.addWidget(l_p)
            cb = QComboBox()
            cb.setEditable(True)
            cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            cb.setFixedHeight(28)
            cb.setMinimumWidth(145)
            cb.view().setStyleSheet(_DARK_POPUP_QSS)
            le = cb.lineEdit()
            if le is not None:
                le.setPlaceholderText(f"Lõi {idx + 1} (chưa chọn)...")
                proxy = self._attach_dark_completer(le, on_chosen=self._on_context_changed)
                self._picked_proxies.append(proxy)
            cb.currentTextChanged.connect(self._on_context_changed)
            self._picked_combos.append(cb)
            cl.addWidget(cb, 1)

        btn_reset = QPushButton("↺")
        btn_reset.setToolTip("Đặt lại ngữ cảnh trận đấu về mặc định")
        btn_reset.setFixedSize(30, 28)
        btn_reset.clicked.connect(self._reset_context)
        cl.addWidget(btn_reset)
        root.addWidget(ctx_card)

        # 3) Main Tabs
        self.tabs = QTabWidget()
        self._build_compare_tab()
        self._build_ranking_tab()
        root.addWidget(self.tabs, 1)

    def _build_compare_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # 3 searchable slot pickers
        slots_row = QHBoxLayout()
        slots_row.setSpacing(10)
        self._slot_edits: List[QLineEdit] = []
        self._slot_proxies: List[_AccentFilterProxy] = []

        for idx in range(3):
            col = QVBoxLayout()
            col.setSpacing(4)
            lbl = QLabel(f"Ô LÕI #{idx + 1}")
            lbl.setStyleSheet("font-size: 10px; font-weight: 900; color: #7DD3FC; letter-spacing: 0.5px;")
            col.addWidget(lbl)

            inp_row = QHBoxLayout()
            inp_row.setSpacing(4)
            ed = QLineEdit()
            ed.setPlaceholderText(f"🔍 Gõ tên lõi #{idx + 1} (Việt/Anh)...")
            ed.setFixedHeight(32)
            proxy = self._attach_dark_completer(ed, on_chosen=self._on_manual_slot_changed)
            ed.textChanged.connect(self._on_manual_slot_changed)
            inp_row.addWidget(ed, 1)

            btn_clr = QPushButton("✕")
            btn_clr.setToolTip(f"Xóa Ô Lõi #{idx + 1}")
            btn_clr.setFixedSize(28, 32)
            btn_clr.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.06); color: #94A3B8; border-radius: 8px; padding: 0px; }"
                "QPushButton:hover { background: rgba(239,68,68,0.28); color: #FFFFFF; border-color: rgba(251,113,133,0.65); }"
            )
            btn_clr.clicked.connect(lambda _c, e=ed: e.clear())
            inp_row.addWidget(btn_clr)

            col.addLayout(inp_row)
            slots_row.addLayout(col, 1)
            self._slot_edits.append(ed)
            self._slot_proxies.append(proxy)
        lay.addLayout(slots_row)

        # Prominent Verdict Pill
        self.verdict_frame = QFrame()
        self.verdict_frame.setObjectName("verdict_pill")
        self.verdict_frame.setStyleSheet(
            "QFrame#verdict_pill {"
            " background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(245,158,11,0.24), stop:0.55 rgba(14,116,144,0.28), stop:1 rgba(16,185,129,0.22));"
            " border: 1px solid rgba(253,224,71,0.58); border-radius: 11px; }"
        )
        vl = QHBoxLayout(self.verdict_frame)
        vl.setContentsMargins(14, 7, 14, 7)
        self.verdict_lbl = QLabel("⚡ Chọn tối đa 3 lõi ở trên hoặc mở chọn Lõi trong TFT để nhận phân tích tức thì.")
        self.verdict_lbl.setWordWrap(True)
        self.verdict_lbl.setStyleSheet("font-size: 12.5px; font-weight: 800; color: #FEF9C3;")
        vl.addWidget(self.verdict_lbl)
        lay.addWidget(self.verdict_frame)

        # 3 Side-by-Side Comparison Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)
        self._cmp_cards: List[_AugmentCompareCard] = []
        for idx in range(3):
            card = _AugmentCompareCard(idx)
            card.marked_picked.connect(self._on_card_marked_picked)
            cards_row.addWidget(card, 1)
            self._cmp_cards.append(card)
        lay.addLayout(cards_row, 1)

        self.tabs.addTab(tab, "⚖️ So sánh 3 Lõi")

    def _build_ranking_tab(self) -> None:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 10)
        lay.setSpacing(8)

        # Search + Sort + Count
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.rank_search = QLineEdit()
        self.rank_search.setPlaceholderText("🔍 Tìm tên lõi Việt/Anh, tộc/hệ, hiệu ứng...")
        self.rank_search.setFixedHeight(32)
        self.rank_search.textChanged.connect(self._render_ranking_list)
        r1.addWidget(self.rank_search, 1)

        self.sort_cb = QComboBox()
        self.sort_cb.setFixedHeight(32)
        self.sort_cb.setMinimumWidth(165)
        self.sort_cb.addItems(["Điểm hợp đội hình ↓", "Meta Tier ↓", "Tên A-Z"])
        self.sort_cb.view().setStyleSheet(_DARK_POPUP_QSS)
        self.sort_cb.currentIndexChanged.connect(self._render_ranking_list)
        r1.addWidget(self.sort_cb)

        self.rank_count_lbl = QLabel("0 lõi")
        self.rank_count_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8;")
        r1.addWidget(self.rank_count_lbl)
        lay.addLayout(r1)

        # Filter pills row (Rarity | Stage | Category)
        r2 = QHBoxLayout()
        r2.setSpacing(6)

        lbl_rar = QLabel("Bậc:")
        lbl_rar.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 700;")
        r2.addWidget(lbl_rar)
        self._rar_btns: Dict[str, QPushButton] = {}
        for key, label in [("", "Tất cả"), ("Silver", "Bạc"), ("Gold", "Vàng"), ("Prismatic", "Kim Cương")]:
            b = self._make_filter_pill(label, key == "")
            b.clicked.connect(lambda _c, k=key: self._set_rarity_filter(k))
            self._rar_btns[key] = b
            r2.addWidget(b)

        r2.addWidget(self._make_vsep())

        lbl_stg = QLabel("Vòng:")
        lbl_stg.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 700;")
        r2.addWidget(lbl_stg)
        self._stg_filter_btns: Dict[str, QPushButton] = {}
        for key, label in [("", "Mọi vòng"), ("2-1", "2-1"), ("3-2", "3-2"), ("4-2", "4-2")]:
            b = self._make_filter_pill(label, key == "")
            b.clicked.connect(lambda _c, k=key: self._set_stage_filter(k))
            self._stg_filter_btns[key] = b
            r2.addWidget(b)
        r2.addStretch()
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        r3.setSpacing(6)
        lbl_cat = QLabel("Loại:")
        lbl_cat.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 700;")
        r3.addWidget(lbl_cat)
        self._cat_btns: Dict[str, QPushButton] = {}
        for key, label in [
            ("", "Tất cả"),
            ("econ", "Kinh tế"),
            ("combat", "Giao tranh"),
            ("item", "Trang bị"),
            ("emblem", "Ấn Tộc/Hệ"),
            ("reroll", "Roll"),
            ("hero", "Anh hùng"),
        ]:
            b = self._make_filter_pill(label, key == "")
            b.clicked.connect(lambda _c, k=key: self._set_category_filter(k))
            self._cat_btns[key] = b
            r3.addWidget(b)
        r3.addStretch()
        lay.addLayout(r3)

        # Transparent QScrollArea listing up to 100 matching _AugmentTierRow items
        self.rank_scroll = QScrollArea()
        self.rank_scroll.setWidgetResizable(True)
        self.rank_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.rank_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.rank_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.rank_scroll.viewport().setObjectName("aug_rank_vp")
        self.rank_scroll.viewport().setAutoFillBackground(False)
        self.rank_scroll.viewport().setStyleSheet("QWidget#aug_rank_vp { background: transparent; }")
        self.rank_body = QWidget()
        self.rank_body.setObjectName("aug_rank_body")
        self.rank_body.setAutoFillBackground(False)
        self.rank_body.setStyleSheet("QWidget#aug_rank_body { background: transparent; }")
        self.rank_lay = QVBoxLayout(self.rank_body)
        self.rank_lay.setContentsMargins(2, 2, 6, 4)
        self.rank_lay.setSpacing(6)
        self.rank_scroll.setWidget(self.rank_body)
        lay.addWidget(self.rank_scroll, 1)

        self.tabs.addTab(tab, f"🏆 Bảng Xếp Hạng Lõi Mùa {self.season}")

    # ---- Helper Styling & Completer ----
    @staticmethod
    def _make_vsep() -> QLabel:
        sep = QLabel("|")
        sep.setStyleSheet("color: rgba(148,163,184,0.35); font-weight: 700; padding: 0px 2px;")
        return sep

    @staticmethod
    def _make_filter_pill(label: str, checked: bool) -> QPushButton:
        b = QPushButton(label)
        b.setCheckable(True)
        b.setChecked(checked)
        b.setFixedHeight(25)
        AugmentAdvisorDialog._apply_pill_style(b, checked)
        return b

    @staticmethod
    def _apply_pill_style(b: QPushButton, active: bool) -> None:
        if active:
            b.setStyleSheet(
                "QPushButton { background: rgba(56,189,248,0.30); color: #F0F9FF;"
                " border: 1px solid rgba(56,189,248,0.78); border-radius: 9px;"
                " font-size: 10.5px; font-weight: 800; padding: 1px 8px; }"
            )
        else:
            b.setStyleSheet(
                "QPushButton { background: rgba(255,255,255,0.05); color: #94A3B8;"
                " border: 1px solid rgba(255,255,255,0.12); border-radius: 9px;"
                " font-size: 10.5px; font-weight: 700; padding: 1px 8px; }"
                "QPushButton:hover { color: #FFFFFF; border-color: rgba(56,189,248,0.55); }"
            )

    def _style_stage_pills(self) -> None:
        for st, b in self._stage_btns.items():
            active = st == self._stage
            b.setChecked(active)
            if active:
                b.setStyleSheet(
                    "QPushButton { background: rgba(245,158,11,0.34); color: #FEF08A;"
                    " border: 1px solid rgba(253,224,71,0.80); border-radius: 9px;"
                    " font-size: 11px; font-weight: 900; padding: 0px; }"
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: rgba(255,255,255,0.05); color: #94A3B8;"
                    " border: 1px solid rgba(255,255,255,0.12); border-radius: 9px;"
                    " font-size: 11px; font-weight: 700; padding: 0px; }"
                    "QPushButton:hover { color: #FFFFFF; border-color: rgba(56,189,248,0.55); }"
                )

    def _set_live_pill_visual(self, active: bool, count: int = 0) -> None:
        self._live_active = bool(active)
        if active:
            self.live_pill.setText(f"● LIVE OCR: {count} LÕI")
            self.live_pill.setStyleSheet(
                "background: rgba(16,185,129,0.24); color: #6EE7B7;"
                " border: 1px solid rgba(52,211,153,0.72); border-radius: 11px;"
                " padding: 2px 11px; font-size: 10.5px; font-weight: 900;"
            )
        else:
            self.live_pill.setText("○ CHẾ ĐỘ THỦ CÔNG")
            self.live_pill.setStyleSheet(
                "background: rgba(15,23,42,0.72); color: #94A3B8;"
                " border: 1px solid rgba(148,163,184,0.32); border-radius: 11px;"
                " padding: 2px 11px; font-size: 10.5px; font-weight: 800;"
            )

    def _attach_dark_completer(
        self,
        line_edit: QLineEdit,
        on_chosen: Optional[Callable[[], None]] = None,
    ) -> _AccentFilterProxy:
        proxy = _AccentFilterProxy(line_edit)
        proxy.setSourceModel(self._aug_model)
        comp = QCompleter(proxy, line_edit)
        comp.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        comp.setMaxVisibleItems(10)
        popup = comp.popup()
        if popup is not None:
            popup.setStyleSheet(_DARK_POPUP_QSS)
        line_edit.setCompleter(comp)
        line_edit.textEdited.connect(proxy.set_query)

        def _on_activated(idx: QModelIndex) -> None:
            name = str(idx.data(_AccentFilterProxy.NAME_ROLE) or idx.data() or "").strip()
            if name:
                def _apply() -> None:
                    line_edit.blockSignals(True)
                    line_edit.setText(name)
                    line_edit.blockSignals(False)
                    if on_chosen:
                        on_chosen()
                QTimer.singleShot(0, _apply)

        comp.activated[QModelIndex].connect(_on_activated)
        return proxy

    # ---- Context & Data Helpers ----
    def _picked_augments_list(self) -> List[str]:
        out: List[str] = []
        for cb in self._picked_combos:
            txt = cb.currentText().strip()
            if txt:
                # Strip optional " — English" display suffix if pasted
                clean = txt.split(" — ")[0].strip()
                if clean and clean not in out:
                    out.append(clean)
        return out

    def _update_subtitle(self) -> None:
        comp_title = self.active_comp.title if self.active_comp is not None else "Linh hoạt (Chưa chọn bài)"
        picked = self._picked_augments_list()
        self.subtitle_lbl.setText(f"Đội hình: {comp_title}  •  Đã chọn: {len(picked)} lõi")

    def _build_context(self) -> Any:
        """Build an AugmentContext (when available) or context dict merged with UI Match Context Bar overrides."""
        try:
            from ..engine.planners import AugmentContext
        except Exception:
            AugmentContext = None  # type: ignore[assignment]

        raw_live: Any = None
        if self.runner is not None:
            get_ctx = getattr(self.runner, "get_live_augment_context", None)
            if callable(get_ctx):
                try:
                    raw_live = get_ctx()
                except Exception:
                    raw_live = None
            if raw_live is None:
                st = getattr(self.runner, "state", None)
                if st is not None and hasattr(st, "to_dict"):
                    try:
                        raw_live = st.to_dict()
                    except Exception:
                        raw_live = None

        picked = self._picked_augments_list()
        ui_stage = self._stage
        ui_hp = int(self.hp_spin.value())
        ui_gold = int(self.gold_spin.value())

        if AugmentContext is not None:
            live_ctx = (
                raw_live.get("ctx")
                if isinstance(raw_live, dict) and isinstance(raw_live.get("ctx"), AugmentContext)
                else raw_live
            )
            if isinstance(live_ctx, AugmentContext):
                return AugmentContext(
                    stage=ui_stage,
                    hp=ui_hp,
                    gold=ui_gold,
                    level=int(getattr(live_ctx, "level", 4) or 4),
                    streak=int(getattr(live_ctx, "streak", 0) or 0),
                    picked_augments=list(picked),
                    board_units=list(getattr(live_ctx, "board_units", []) or []),
                    bench_units=list(getattr(live_ctx, "bench_units", []) or []),
                    item_bench=list(getattr(live_ctx, "item_bench", []) or []),
                    equipped_counts=dict(getattr(live_ctx, "equipped_counts", {}) or {}),
                    live_players=list(getattr(live_ctx, "live_players", []) or []),
                    overall_win_chance=float(getattr(live_ctx, "overall_win_chance", 50.0) or 50.0),
                    contested_count=int(getattr(live_ctx, "contested_count", 0) or 0),
                    round_timer_s=getattr(live_ctx, "round_timer_s", None),
                )
            sd = dict(raw_live) if isinstance(raw_live, dict) else {}
            sd["stage"] = ui_stage
            sd["hp"] = ui_hp
            sd["gold"] = ui_gold
            sd["augments"] = list(picked)
            if hasattr(AugmentContext, "from_state_dict"):
                return AugmentContext.from_state_dict(sd)
            return AugmentContext(stage=ui_stage, hp=ui_hp, gold=ui_gold, picked_augments=list(picked))

        ctx_dict: Dict[str, Any] = dict(raw_live) if isinstance(raw_live, dict) else {}
        ctx_dict["stage"] = ui_stage
        ctx_dict["hp"] = ui_hp
        ctx_dict["gold"] = ui_gold
        ctx_dict["picked_augments"] = list(picked)
        ctx_dict["augments"] = list(picked)
        if self.active_comp is not None:
            ctx_dict["comp_title"] = self.active_comp.title
            ctx_dict["play_style"] = self.active_comp.play_style
        return ctx_dict

    def _find_aug_meta(self, name: str, en_name: str = "", api_name: str = "") -> Optional[Any]:
        for key in (
            str(api_name or "").strip().lower(),
            strip_accents(str(name or "")).strip().lower(),
            strip_accents(str(en_name or "")).strip().lower(),
        ):
            if key and key in self._aug_lookup:
                return self._aug_lookup[key]
        return None

    def _enrich_choice(self, ch: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(ch)
        meta = self._find_aug_meta(
            str(out.get("name") or out.get("raw") or ""),
            str(out.get("en_name") or ""),
            str(out.get("api_name") or ""),
        )
        if meta is not None:
            out.setdefault("name", getattr(meta, "name", out.get("raw", "")))
            if not out.get("en_name"):
                out["en_name"] = getattr(meta, "en_name", "")
            if not out.get("api_name"):
                out["api_name"] = getattr(meta, "api_name", "")
            if not out.get("desc"):
                out["desc"] = getattr(meta, "desc", "")
            if not out.get("rarity"):
                out["rarity"] = getattr(meta, "rarity", None) or getattr(meta, "tier", "Gold")
            if not out.get("traits"):
                out["traits"] = list(getattr(meta, "traits", []) or [])
            if out.get("avg_place") is None and getattr(meta, "avg_place", None) is not None:
                out["avg_place"] = getattr(meta, "avg_place")
            if not out.get("meta_tier") and getattr(meta, "meta_tier", ""):
                out["meta_tier"] = getattr(meta, "meta_tier")
            if not out.get("categories") and getattr(meta, "categories", None):
                out["categories"] = list(getattr(meta, "categories"))
            if not out.get("grants_emblem") and getattr(meta, "grants_emblem", False):
                out["grants_emblem"] = True
        if not out.get("rarity"):
            out["rarity"] = "Gold"
        if not out.get("categories"):
            out["categories"] = _infer_categories_from_text(
                str(out.get("name") or ""),
                str(out.get("en_name") or ""),
                str(out.get("desc") or ""),
                list(out.get("traits") or []),
                grants_emblem=bool(out.get("grants_emblem", False)),
            )
        return out

    def _call_score_choices(self, raw_titles: List[str], ctx: Any) -> Dict[str, Any]:
        if self.advisor is None or not hasattr(self.advisor, "score_choices"):
            return {"best_idx": 0, "choices": []}
        fn = self.advisor.score_choices
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs: Dict[str, Any] = {}
            if "stage" in params or has_var_kw:
                kwargs["stage"] = self._stage
            if "ctx" in params or has_var_kw:
                kwargs["ctx"] = ctx
            if ("comp_selector" in params or has_var_kw) and self.runner is not None:
                kwargs["comp_selector"] = getattr(self.runner, "comp_selector", None)
            return fn(raw_titles, self.active_comp, **kwargs)
        except TypeError:
            return fn(raw_titles, self.active_comp, self._stage)

    def _fallback_rank_all(self, ctx: Any, rarity_filter: str, stage_filter: str, category_filter: str) -> List[Dict[str, Any]]:
        """Fast O(N) fallback when AugmentAdvisor.rank_all_augments is not yet present."""
        augs = list(getattr(self.db, "augments", []) or [])
        comp = self.active_comp
        comp_traits = {strip_accents(t).lower() for t in (comp.traits if comp else [])}
        play_style = (comp.play_style if comp else "Fast 8").lower()
        ctx_stage = ctx.get("stage") if isinstance(ctx, dict) else getattr(ctx, "stage", None)
        ctx_hp = ctx.get("hp") if isinstance(ctx, dict) else getattr(ctx, "hp", 100)
        st_use = stage_filter or str(ctx_stage or self._stage or "2-1")
        is_early = st_use.startswith("2")
        is_late = st_use.startswith("4")
        hp = int(ctx_hp if ctx_hp is not None else 100)
        rar_f_norm = _norm_rarity_info(rarity_filter)[0] if rarity_filter else ""
        cat_f_norm = _norm_cat_info(category_filter)[0] if category_filter else ""

        rows: List[Dict[str, Any]] = []
        for aug in augs:
            rar_en, _, _ = _norm_rarity_info(getattr(aug, "rarity", None) or getattr(aug, "tier", "Gold"))
            if rar_f_norm and rar_en != rar_f_norm:
                continue
            aug_stages = getattr(aug, "rounds", None) or getattr(aug, "stages", None)
            if stage_filter and isinstance(aug_stages, (list, tuple, set)) and aug_stages:
                if stage_filter not in {str(s).strip() for s in aug_stages}:
                    continue
            traits = list(getattr(aug, "traits", []) or [])
            desc = str(getattr(aug, "desc", "") or "")
            name = str(getattr(aug, "name", "") or "")
            en_name = str(getattr(aug, "en_name", "") or "")
            vi_cats_fn = getattr(aug, "vi_categories", None)
            cats = (
                list(vi_cats_fn())
                if callable(vi_cats_fn)
                else (
                    list(getattr(aug, "categories", []) or [])
                    or _infer_categories_from_text(
                        name,
                        en_name,
                        desc,
                        traits,
                        grants_emblem=bool(getattr(aug, "grants_emblem", False)),
                    )
                )
            )
            cat_keys = {_norm_cat_info(c)[0] for c in cats}
            if cat_f_norm and cat_f_norm not in cat_keys:
                continue

            score = 64.0
            bd: List[str] = []
            aug_traits = {strip_accents(t).lower() for t in traits}
            dl = strip_accents(f"{name} {en_name} {desc}").lower()
            if aug_traits:
                if aug_traits & comp_traits:
                    score += 24.0
                    bd.append(f"✓ Đúng tộc/hệ bài ({', '.join(traits)})")
                elif comp_traits:
                    score -= 18.0
                    bd.append(f"⚠ Khác tộc/hệ ({', '.join(traits)})")
            if "econ" in cat_keys:
                if is_early:
                    score += 15.0 if "fast" in play_style else 10.0
                    bd.append("✓ Kinh tế mạnh đầu trận" + (" (hợp Fast 8/9)" if "fast" in play_style else ""))
                elif is_late:
                    score -= 6.0
                    bd.append("⚠ Kinh tế muộn vòng 4-2")
            if "reroll" in cat_keys:
                if "lvl" in play_style:
                    score += 17.0
                    bd.append("✓ Rất hợp đội hình Slow Roll")
                else:
                    score += 5.0
                    bd.append("• Tiết kiệm lượt roll")
            if "combat" in cat_keys:
                bonus = 14.0 if (is_late or hp <= 45) else 9.0
                score += bonus
                bd.append("✓ Tăng sức mạnh giao tranh trực tiếp")
            if "item" in cat_keys:
                score += 10.0
                bd.append("✓ Bổ sung trang bị cho carry/tank")

            avg_p = _parse_avg_num(getattr(aug, "avg_place", None))
            meta_t = str(getattr(aug, "meta_tier", "") or "").upper()
            if avg_p is not None:
                score += max(-10.0, min(12.0, (4.45 - avg_p) * 14.0))

            score = max(25.0, min(99.0, round(score, 1)))
            if score >= 92:
                tier = "S+"
            elif score >= 84:
                tier = "S"
            elif score >= 73:
                tier = "A"
            elif score >= 61:
                tier = "B"
            elif score >= 48:
                tier = "C"
            else:
                tier = "D"

            rows.append({
                "name": name,
                "en_name": en_name,
                "api_name": str(getattr(aug, "api_name", "") or ""),
                "desc": desc,
                "rarity": rar_en,
                "tier": tier,
                "score": score,
                "avg_place": avg_p,
                "meta_tier": meta_t,
                "categories": cats,
                "traits": traits,
                "breakdown": bd[:3] or ["• Lõi đa dụng cân bằng"],
                "reason": bd[0] if bd else "Lõi đa dụng cân bằng",
            })

        rows.sort(key=lambda r: (float(r.get("score") or 0.0), r.get("name", "")), reverse=True)
        return rows

    def _get_ranked_augments(self) -> List[Dict[str, Any]]:
        ctx = self._build_context()
        cache_key = (
            self.active_comp.title if self.active_comp else "",
            self._stage,
            int(self.hp_spin.value()),
            int(self.gold_spin.value()),
            tuple(self._picked_augments_list()),
            self._rarity_filter,
            self._stage_filter,
            self._category_filter,
            len(getattr(self.db, "augments", []) or []),
        )
        if self._cached_rank_key == cache_key:
            return self._cached_rank_rows

        rows: List[Dict[str, Any]] = []
        rank_fn = getattr(self.advisor, "rank_all_augments", None)
        if callable(rank_fn):
            try:
                sig = inspect.signature(rank_fn)
                params = sig.parameters
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kwargs: Dict[str, Any] = {}
                if "ctx" in params or has_var_kw:
                    kwargs["ctx"] = ctx
                if "rarity_filter" in params or has_var_kw:
                    kwargs["rarity_filter"] = self._rarity_filter
                if "stage_filter" in params or has_var_kw:
                    kwargs["stage_filter"] = self._stage_filter
                if "category_filter" in params or has_var_kw:
                    kwargs["category_filter"] = self._category_filter
                raw_rows = rank_fn(self.active_comp, **kwargs) or []
                rows = [self._enrich_choice(r) for r in raw_rows if isinstance(r, dict)]
            except Exception:
                rows = self._fallback_rank_all(ctx, self._rarity_filter, self._stage_filter, self._category_filter)
        else:
            rows = self._fallback_rank_all(ctx, self._rarity_filter, self._stage_filter, self._category_filter)

        self._cached_rank_key = cache_key
        self._cached_rank_rows = rows
        return rows

    # ---- Filter & Context Slots ----
    def _set_stage(self, st: str) -> None:
        self._stage = st
        self._style_stage_pills()
        self._on_context_changed()

    def _set_rarity_filter(self, key: str) -> None:
        self._rarity_filter = key
        for k, b in self._rar_btns.items():
            b.setChecked(k == key)
            self._apply_pill_style(b, k == key)
        self._cached_rank_key = None
        self._render_ranking_list()

    def _set_stage_filter(self, key: str) -> None:
        self._stage_filter = key
        for k, b in self._stg_filter_btns.items():
            b.setChecked(k == key)
            self._apply_pill_style(b, k == key)
        self._cached_rank_key = None
        self._render_ranking_list()

    def _set_category_filter(self, key: str) -> None:
        self._category_filter = key
        for k, b in self._cat_btns.items():
            b.setChecked(k == key)
            self._apply_pill_style(b, k == key)
        self._cached_rank_key = None
        self._render_ranking_list()

    def _reset_context(self) -> None:
        self._stage = "2-1"
        self._style_stage_pills()
        self.hp_spin.blockSignals(True)
        self.gold_spin.blockSignals(True)
        self.hp_spin.setValue(100)
        self.gold_spin.setValue(10)
        self.hp_spin.blockSignals(False)
        self.gold_spin.blockSignals(False)
        for cb in self._picked_combos:
            cb.blockSignals(True)
            cb.setCurrentText("")
            cb.blockSignals(False)
        self._on_context_changed()

    def _on_context_changed(self, *_args) -> None:
        self._live_payload = None
        self._cached_rank_key = None
        self._update_subtitle()
        self._recompute_comparison()
        self._render_ranking_list()

    def _on_manual_slot_changed(self, *_args) -> None:
        self._live_payload = None
        self._recompute_comparison()

    def _on_card_marked_picked(self, aug_name: str) -> None:
        clean = str(aug_name or "").strip()
        if not clean:
            return
        # Populate first empty Lõi 1 / Lõi 2 context picker if not already recorded
        existing = self._picked_augments_list()
        if clean not in existing:
            for cb in self._picked_combos:
                if not cb.currentText().strip():
                    cb.blockSignals(True)
                    cb.setCurrentText(clean)
                    cb.blockSignals(False)
                    break
        self._live_payload = None
        self._update_subtitle()
        self._cached_rank_key = None
        self.augment_marked_picked.emit(clean)
        self._recompute_comparison()
        self._render_ranking_list()

    def _on_add_to_compare(self, aug_name: str) -> None:
        clean = str(aug_name or "").strip()
        if not clean:
            return
        # Avoid duplicate slot; otherwise pick first empty slot or replace slot #3
        existing_texts = [e.text().strip() for e in self._slot_edits]
        if clean not in existing_texts:
            target_idx = next((i for i, t in enumerate(existing_texts) if not t), 2)
            ed = self._slot_edits[target_idx]
            ed.blockSignals(True)
            ed.setText(clean)
            ed.blockSignals(False)
        self._live_payload = None
        self._recompute_comparison()
        self.tabs.setCurrentIndex(0)

    # ---- Render Tab 1 Comparison & Tab 2 Ranking ----
    def _recompute_comparison(self) -> None:
        raw_inputs = [e.text().strip() for e in self._slot_edits]
        filled_indices = [i for i, t in enumerate(raw_inputs) if t]

        if not filled_indices:
            for card in self._cmp_cards:
                card.set_empty()
            self.verdict_lbl.setText("⚡ Chọn tối đa 3 lõi ở trên hoặc mở bảng chọn Lõi trong TFT để nhận phân tích tức thì.")
            return

        # Use rich live payload choices if matching current slots; else rescore via advisor
        slot_choices: Dict[int, Dict[str, Any]] = {}
        reroll_plan = ""

        def _extract_rp_text(rp_obj: Any) -> str:
            if isinstance(rp_obj, dict):
                return str(rp_obj.get("reason") or "").strip()
            return str(rp_obj or "").strip()

        if self._live_payload and isinstance(self._live_payload.get("choices"), list):
            for pos, ch in enumerate(self._live_payload["choices"][:3]):
                if isinstance(ch, dict):
                    idx = int(ch.get("index", pos))
                    if 0 <= idx < 3:
                        slot_choices[idx] = self._enrich_choice(ch)
            reroll_plan = _extract_rp_text(self._live_payload.get("reroll_plan"))
        else:
            ctx = self._build_context()
            titles_to_score = [raw_inputs[i] for i in filled_indices]
            res = self._call_score_choices(titles_to_score, ctx) or {}
            reroll_plan = _extract_rp_text(res.get("reroll_plan"))
            scored = list(res.get("choices") or [])
            for slot_i, ch in zip(filled_indices, scored):
                if isinstance(ch, dict):
                    ec = self._enrich_choice(ch)
                    ec["index"] = slot_i
                    slot_choices[slot_i] = ec

        # Rank populated slots by score descending
        ranked_slots = sorted(
            slot_choices.keys(),
            key=lambda i: float(slot_choices[i].get("score") or 0.0),
            reverse=True,
        )
        rank_map = {slot_i: r + 1 for r, slot_i in enumerate(ranked_slots)}

        # Ensure #1 non-reroll is marked best if advisor didn't explicitly flag
        if ranked_slots and not any(bool(slot_choices[i].get("is_best")) for i in ranked_slots):
            top_i = ranked_slots[0]
            if not bool(slot_choices[top_i].get("reroll_recommended")):
                slot_choices[top_i]["is_best"] = True

        for idx in range(3):
            if idx in slot_choices:
                self._cmp_cards[idx].set_choice(slot_choices[idx], rank_map.get(idx, idx + 1))
            else:
                self._cmp_cards[idx].set_empty()

        # Update prominent Verdict Pill
        if ranked_slots:
            best_i = next((i for i in ranked_slots if bool(slot_choices[i].get("is_best"))), ranked_slots[0])
            best_ch = slot_choices[best_i]
            best_name = str(best_ch.get("name") or best_ch.get("raw") or "")
            best_tier = str(best_ch.get("tier") or "A")
            best_score = float(best_ch.get("score") or 0.0)
            reroll_slots = [i + 1 for i in sorted(slot_choices.keys()) if bool(slot_choices[i].get("reroll_recommended"))]

            parts = [f"★ CHỌN Ô #{best_i + 1}: {best_name} ({best_tier} • {best_score:.0f}đ)"]
            if reroll_plan:
                parts.append(reroll_plan)
            elif reroll_slots:
                rs_str = ", ".join(f"Ô #{n}" for n in reroll_slots)
                parts.append(f"Đổi {rs_str} nếu còn lượt")
            self.verdict_lbl.setText("  •  ".join(parts))

    def _render_ranking_list(self) -> None:
        while self.rank_lay.count():
            it = self.rank_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        all_rows = self._get_ranked_augments()
        q = strip_accents(self.rank_search.text().strip()).lower()
        q_tokens = q.split() if q else []

        filtered: List[Dict[str, Any]] = []
        for r in all_rows:
            if q_tokens:
                hay = strip_accents(
                    f"{r.get('name', '')} {r.get('en_name', '')} {r.get('desc', '')} "
                    f"{' '.join(r.get('traits') or [])} {' '.join(r.get('categories') or [])}"
                ).lower()
                if not all(tok in hay for tok in q_tokens):
                    continue
            filtered.append(r)

        sort_idx = self.sort_cb.currentIndex()
        if sort_idx == 1:  # Meta Tier ↓
            filtered.sort(
                key=lambda r: (
                    _TIER_ORDER.get(str(r.get("meta_tier") or r.get("tier") or "C").upper(), 0),
                    -(_parse_avg_num(r.get("avg_place")) or 9.0),
                    float(r.get("score") or 0.0),
                ),
                reverse=True,
            )
        elif sort_idx == 2:  # Tên A-Z
            filtered.sort(key=lambda r: strip_accents(str(r.get("name") or "")).lower())
        else:  # Điểm hợp đội hình ↓
            filtered.sort(key=lambda r: (float(r.get("score") or 0.0), str(r.get("name") or "")), reverse=True)

        total_augs = len(getattr(self.db, "augments", []) or [])
        shown = filtered[:100]
        self.rank_count_lbl.setText(f"Hiển thị {len(shown)} / {len(filtered)} (tổng {total_augs} lõi)")

        if not shown:
            empty = QLabel("⚠️ Không tìm thấy lõi nào khớp bộ lọc hiện tại.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet("padding: 36px; color: #94A3B8; font-size: 13px;")
            self.rank_lay.addWidget(empty)
            self.rank_lay.addStretch()
            return

        for r in shown:
            row_w = _AugmentTierRow(r)
            row_w.add_to_compare.connect(self._on_add_to_compare)
            self.rank_lay.addWidget(row_w)
        self.rank_lay.addStretch()

    # ---- Public API ----
    def refresh_augment_index(self) -> None:
        """Rebuild autocomplete models and lookup maps from MetaTFTDatabase.augments."""
        self.season = str(getattr(self.db, "season", self.season) or self.season)
        self.setWindowTitle(f"⚡ Cố Vấn Lõi Nâng Cấp — Mùa {self.season}")
        self.title_lbl.setText(f"⚡ CỐ VẤN LÕI NÂNG CẤP — MÙA {self.season}")
        self.tabs.setTabText(1, f"🏆 Bảng Xếp Hạng Lõi Mùa {self.season}")

        augs = sorted(
            list(getattr(self.db, "augments", []) or []),
            key=lambda a: strip_accents(str(getattr(a, "name", "") or "")).lower(),
        )
        self._aug_model.clear()
        self._aug_lookup.clear()
        combo_names: List[str] = [""]

        for aug in augs:
            vi = str(getattr(aug, "name", "") or "").strip()
            en = str(getattr(aug, "en_name", "") or "").strip()
            api = str(getattr(aug, "api_name", "") or "").strip()
            if not vi:
                continue
            disp = f"{vi} — {en}" if (en and en.lower() != vi.lower()) else vi
            item = QStandardItem(disp)
            item.setData(strip_accents(f"{vi} {en}").lower(), _AccentFilterProxy.SEARCH_ROLE)
            item.setData(vi, _AccentFilterProxy.NAME_ROLE)
            self._aug_model.appendRow(item)
            combo_names.append(vi)

            if api:
                self._aug_lookup[api.lower()] = aug
            self._aug_lookup[strip_accents(vi).lower()] = aug
            if en:
                self._aug_lookup[strip_accents(en).lower()] = aug

        for cb in self._picked_combos:
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(combo_names)
            cb.setCurrentText(cur)
            cb.blockSignals(False)

        self._cached_rank_key = None
        self._update_subtitle()
        self._recompute_comparison()
        self._render_ranking_list()

    def set_active_comp(self, comp: Optional[MetaComp]) -> None:
        """Update target MetaComp and re-score both Compare and Tier List tabs."""
        self.active_comp = comp
        self._live_payload = None
        self._cached_rank_key = None
        self._update_subtitle()
        self._recompute_comparison()
        self._render_ranking_list()

    def update_live_payload(self, payload: Any) -> None:
        """Accept live BotRunner.augment_hud_signal payload (dict with choices or empty)."""
        if isinstance(payload, dict) and payload.get("choices"):
            choices = [c for c in payload.get("choices", []) if isinstance(c, dict)]
            if not choices:
                self._set_live_pill_visual(False, 0)
                return
            self._live_payload = dict(payload)
            self._set_live_pill_visual(True, len(choices))

            # Sync stage / HP / gold / picked from live payload if present (normalize any stage like 2-5/3-5/6-1)
            stg = str(payload.get("stage") or "").strip()
            if stg:
                stg_num = int(stg.split("-", 1)[0]) if stg.split("-", 1)[0].isdigit() else 2
                self._stage = "2-1" if stg_num <= 2 else ("3-2" if stg_num == 3 else "4-2")
                self._style_stage_pills()
            if payload.get("hp") is not None:
                try:
                    self.hp_spin.blockSignals(True)
                    self.hp_spin.setValue(max(1, min(100, int(payload["hp"]))))
                    self.hp_spin.blockSignals(False)
                except (TypeError, ValueError):
                    pass
            if payload.get("gold") is not None:
                try:
                    self.gold_spin.blockSignals(True)
                    self.gold_spin.setValue(max(0, min(200, int(payload["gold"]))))
                    self.gold_spin.blockSignals(False)
                except (TypeError, ValueError):
                    pass
            picked = payload.get("picked_augments")
            if isinstance(picked, (list, tuple)):
                for i, cb in enumerate(self._picked_combos):
                    cb.blockSignals(True)
                    cb.setCurrentText(str(picked[i]) if i < len(picked) else "")
                    cb.blockSignals(False)

            # Populate 3 slot inputs without clearing live_payload
            for ed in self._slot_edits:
                ed.blockSignals(True)
                ed.clear()
                ed.blockSignals(False)
            for pos, ch in enumerate(choices[:3]):
                idx = int(ch.get("index", pos))
                if 0 <= idx < 3:
                    nm = str(ch.get("name") or ch.get("raw") or "").strip()
                    self._slot_edits[idx].blockSignals(True)
                    self._slot_edits[idx].setText(nm)
                    self._slot_edits[idx].blockSignals(False)

            self._update_subtitle()
            self._recompute_comparison()
        else:
            self._set_live_pill_visual(False, 0)

    def sync_from_runner(self) -> None:
        """Pull live stage, HP, gold, picked augments, active comp, and latest augment payload from BotRunner."""
        if self.runner is None:
            return
        ctx: Dict[str, Any] = {}
        get_ctx = getattr(self.runner, "get_live_augment_context", None)
        if callable(get_ctx):
            try:
                raw = get_ctx()
                if isinstance(raw, dict):
                    ctx = dict(raw)
                elif raw is not None:
                    ctx = {
                        "stage": getattr(raw, "stage", "2-1"),
                        "hp": getattr(raw, "hp", 100),
                        "gold": getattr(raw, "gold", 0),
                        "picked_augments": list(getattr(raw, "picked_augments", []) or []),
                    }
            except Exception:
                ctx = {}
        if not ctx:
            st = getattr(self.runner, "state", None)
            if st is not None and hasattr(st, "to_dict"):
                try:
                    ctx = dict(st.to_dict())
                except Exception:
                    ctx = {}

        runner_comp = ctx.get("target_comp") if isinstance(ctx, dict) else None
        if runner_comp is None:
            runner_comp = getattr(self.runner, "active_comp", None)
        if runner_comp is not None and self.active_comp is None:
            self.active_comp = runner_comp

        # Map any stage (including 2-5, 3-5, 6-1+) -> nearest augment round button
        raw_stage = str(ctx.get("stage") or "").strip()
        if raw_stage:
            head = raw_stage.split("-", 1)[0]
            stg_num = int(head) if head.isdigit() else 2
            self._stage = "2-1" if stg_num <= 2 else ("3-2" if stg_num == 3 else "4-2")
        self._style_stage_pills()

        if ctx.get("hp") is not None:
            try:
                self.hp_spin.blockSignals(True)
                self.hp_spin.setValue(max(1, min(100, int(ctx["hp"]))))
                self.hp_spin.blockSignals(False)
            except (TypeError, ValueError):
                pass

        gold_val = ctx.get("gold")
        if gold_val is None:
            gold_val = getattr(self.runner, "current_gold", None)
        if gold_val is not None:
            try:
                self.gold_spin.blockSignals(True)
                self.gold_spin.setValue(max(0, min(200, int(gold_val))))
                self.gold_spin.blockSignals(False)
            except (TypeError, ValueError):
                pass

        picked = ctx.get("picked_augments") or ctx.get("augments") or []
        if isinstance(picked, (list, tuple)):
            for i, cb in enumerate(self._picked_combos):
                cb.blockSignals(True)
                cb.setCurrentText(str(picked[i]) if i < len(picked) else "")
                cb.blockSignals(False)

        live_payload = ctx.get("latest_payload") if isinstance(ctx, dict) else None
        if isinstance(live_payload, dict) and live_payload.get("choices"):
            self.update_live_payload(live_payload)
        else:
            latest_titles = ctx.get("latest_titles") if isinstance(ctx, dict) else None
            if not latest_titles and isinstance(live_payload, dict):
                latest_titles = [
                    str(c.get("name") or c.get("raw") or "")
                    for c in (live_payload.get("choices") or [])
                    if isinstance(c, dict)
                ]
            if not latest_titles:
                modal_lock = getattr(self.runner, "_modal_lock", None)
                if modal_lock is not None:
                    with modal_lock:
                        latest_titles = list(getattr(self.runner, "_latest_aug_titles", None) or [])
                else:
                    latest_titles = list(getattr(self.runner, "_latest_aug_titles", None) or [])
            if latest_titles:
                for i, ed in enumerate(self._slot_edits):
                    ed.blockSignals(True)
                    ed.setText(str(latest_titles[i]) if i < len(latest_titles) else "")
                    ed.blockSignals(False)
            self._live_payload = None
            self._cached_rank_key = None
            self._update_subtitle()
            self._recompute_comparison()
            self._render_ranking_list()
