"""Liquid Glass Dialogs: Meta Comp Picker, Ornn Artifact Advisor, Settings, Quick Settings, Guide, and Screen ROI Selector."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import cv2
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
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
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import CUSTOM_TEMPLATES_DIR, BotConfig, ensure_dirs
from ..data.game_constants import ITEM_VI_NAMES, normalize_item_key, strip_accents
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..theme import COST_COLORS, TIER_COLORS
from ..vision.capture import grab_region_bgr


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
        for key, label in [("all", "Tất cả"), ("S", "S-Tier"), ("trending", "🔥 Thịnh hành"), ("fast", "Fast 8/9"), ("reroll", "Reroll")]:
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

    def _handle_sync(self) -> None:
        if self.on_sync:
            self.sync_btn.setEnabled(False)
            self.sync_btn.setText("⏳ Đang tải...")
            QGuiApplication.processEvents()
            try:
                self.all_comps = self.on_sync()
            finally:
                self.sync_btn.setEnabled(True)
                self.sync_btn.setText("🌐 Đồng bộ MetaTFT")
            self._render_list()

    def _render_list(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        q = strip_accents(self.search_edit.text().strip()).lower()
        filtered: List[MetaComp] = []
        for c in self.all_comps:
            if self._filter_mode == "S" and c.tier != "S":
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

        self.count_lbl.setText(f"Hiển thị {len(filtered)} / {len(self.all_comps)} đội hình")

        if not filtered:
            empty = QLabel("⚠️ Chưa có đội hình nào khớp bộ lọc. Hãy bấm nút 'Đồng bộ MetaTFT' ở trên.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet("padding: 40px; color: #94A3B8; font-size: 13px;")
            self.list_layout.addWidget(empty)
            self.list_layout.addStretch()
            return

        for comp in filtered[:80]:
            card = self._build_comp_card(comp)
            self.list_layout.addWidget(card)
        self.list_layout.addStretch()

    def _build_comp_card(self, comp: MetaComp) -> QFrame:
        is_sel = self.active_comp is not None and self.active_comp.title == comp.title
        card = QFrame()
        card.setObjectName("comp_card")
        if is_sel:
            card.setStyleSheet(
                "QFrame#comp_card { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(16,185,129,0.28), stop:1 rgba(56,189,248,0.20));"
                " border: 1px solid rgba(52,211,153,0.82); border-radius: 12px; }"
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
        t_color = TIER_COLORS.get(comp.tier, "#94A3B8")
        tier_lbl = QLabel(comp.tier)
        tier_lbl.setFixedSize(34, 34)
        tier_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tier_lbl.setStyleSheet(
            f"background: rgba(15,23,42,0.85); color: {t_color}; border: 1.5px solid {t_color};"
            " border-radius: 10px; font-size: 15px; font-weight: 900;"
        )
        lay.addWidget(tier_lbl)

        # Middle info + champion portraits
        mid = QVBoxLayout()
        mid.setSpacing(6)
        top_row = QHBoxLayout()
        title_lbl = QLabel(comp.title)
        title_lbl.setStyleSheet("font-size: 14px; font-weight: 800; color: #F8FAFC;")
        top_row.addWidget(title_lbl)

        if comp.is_trending:
            tr_lbl = QLabel("🔥 HOT")
            tr_lbl.setToolTip("Đội hình đang thịnh hành! Tỉ lệ chọn tăng mạnh")
            tr_lbl.setStyleSheet("background: rgba(249,115,22,0.25); color: #FDBA74; border-radius: 6px; padding: 1px 6px; font-size: 10px; font-weight: 800;")
            top_row.addWidget(tr_lbl)

        ps_lbl = QLabel(comp.play_style)
        ps_lbl.setStyleSheet("background: rgba(56,189,248,0.18); color: #7DD3FC; border-radius: 6px; padding: 1px 7px; font-size: 10px; font-weight: 700;")
        top_row.addWidget(ps_lbl)

        stat_lbl = QLabel(f"Avg {comp.avg_place}  •  {comp.count:,} trận" if comp.count else f"{len(comp.champs)} tướng")
        stat_lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        top_row.addWidget(stat_lbl)
        top_row.addStretch()
        mid.addLayout(top_row)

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
# 3. Advanced Settings Dialog
# ---------------------------------------------------------------------------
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
        self.resize(520, 620)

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

        hk_specs = [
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
        ]
        self._inputs: Dict[str, QLineEdit] = {}
        for row, (attr, label) in enumerate(hk_specs):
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
        for attr, inp in self._inputs.items():
            val = inp.text().strip().lower()
            if val:
                setattr(self.cfg, attr, val)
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
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.on_roll_delay_changed = on_roll_delay_changed
        self.on_open_full_settings = on_open_full_settings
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
        self.spd_lbl = QLabel(f"TỐC ĐỘ ROLL: {cfg.roll_delay_ms} ms")
        self.spd_lbl.setStyleSheet("font-weight: 800; color: #7DD3FC;")
        self.spd_slider = QSlider(Qt.Orientation.Horizontal)
        self.spd_slider.setRange(120, 800)
        self.spd_slider.setValue(cfg.roll_delay_ms)
        self.spd_slider.valueChanged.connect(self._on_speed)
        l1.addWidget(self.spd_lbl)
        l1.addWidget(self.spd_slider)

        self.eco_lbl = QLabel(f"NGƯỠNG ECO: {cfg.eco_threshold} vàng")
        self.eco_slider = QSlider(Qt.Orientation.Horizontal)
        self.eco_slider.setRange(0, 100)
        self.eco_slider.setValue(cfg.eco_threshold)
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
        self.spd_lbl.setText(f"TỐC ĐỘ ROLL: {val} ms")
        self.cfg.roll_delay_ms = val
        if self.on_roll_delay_changed:
            self.on_roll_delay_changed(val)

    def _on_eco(self, val: int) -> None:
        self.eco_lbl.setText(f"NGƯỠNG ECO: {val} vàng")
        self.cfg.eco_threshold = val

    def _save_mini(self) -> None:
        for attr, ed in self._mini.items():
            if ed.text().strip():
                setattr(self.cfg, attr, ed.text().strip().lower())
        self.cfg.save()
        self.accept()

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
            self.hide()
            if pw >= 10 and ph >= 10:
                rect_list = [px, py, pw, ph]
                if self.mode == "capture_tpl":
                    self._save_custom_template(rect_list)
                else:
                    self.region_selected.emit(self.mode, rect_list)
            self.close()

    def _save_custom_template(self, rect_list: List[int]) -> None:
        bgr = grab_region_bgr(rect_list)
        if bgr is None:
            return
        name, ok = QInputDialog.getText(None, "Lưu Ảnh Tướng (F6)", "Nhập tên tướng (VD: 4_Ahri hoặc Draven):")
        if ok and name.strip():
            ensure_dirs()
            safe = "".join(ch for ch in name.strip() if ch.isalnum() or ch in "_-")
            out_p = CUSTOM_TEMPLATES_DIR / f"{safe}.png"
            cv2.imwrite(str(out_p), bgr)
            self.region_selected.emit("capture_tpl", rect_list)

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.close()
