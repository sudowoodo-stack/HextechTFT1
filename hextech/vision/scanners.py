"""High-speed Hybrid OpenCV + Cost-Border + Nameplate OCR Scanners for TFT PC Shop, Board, Items & Orbs."""

from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..config import CUSTOM_TEMPLATES_DIR, ICONS_CHAMP_DIR, ICONS_ITEM_DIR
from ..data.game_constants import (
    ARTIFACT_ITEM_KEYS,
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    ITEM_ROLE_MAP,
    ITEM_VI_NAMES,
    ORNN_ARTIFACTS,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from .ocr import TFTOcrEngine


class ShopTemplateScanner:
    """Hybrid 3-Signal TFT PC Shop Card Recognizer:
      1) HSV Cost-Border Tier Classifier (<0.15ms: 1g Gray / 2g Green / 3g Blue / 4g Purple / 5g Gold)
      2) Multi-scale Grayscale Face-Core Template Matching (custom F6 full cards + MetaTFT portraits)
      3) Bottom-Left Nameplate OCR via ddddocr for 94 Set 19 VI/EN champion names (high accuracy across 1440x900/1080p/1440p)
    """

    _SHOP_COARSE_PH = 26
    _SHOP_COARSE_SPECS = ((9, 1), (12, 1), (15, 2), (20, 2))
    _SHOP_FINE_PH = 52
    _SHOP_FINE_SZS = (16, 18, 20, 22, 24, 26, 28, 31, 34, 36, 40, 44)
    _SHOP_FINE_BRACKETS: Dict[int, Tuple[int, ...]] = {
        9: (16, 18, 20),
        12: (22, 24, 26, 28),
        15: (28, 31, 34),
        20: (36, 40, 44),
    }
    _SLOT_CACHE_TTL_SEC = 15.0

    def __init__(self, ocr: Optional[TFTOcrEngine] = None) -> None:
        self.ocr = ocr
        self._lock = threading.RLock()
        self._cache_gen: int = 0
        self._templates: Dict[str, np.ndarray] = {}      # champ_key -> grayscale core
        self._bgr_templates: Dict[str, np.ndarray] = {}  # champ_key -> BGR portrait icon (CDN trimmed 6%)
        self._custom_keys: set[str] = set()              # user F6-captured exact templates
        self._champ_costs: Dict[str, int] = {}           # champ_key -> 1..7
        self._name_index: List[Tuple[str, str, int]] = []  # [(champ_key, norm_name, cost)]
        self._resize_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._blas_keys: List[str] = []
        self._blas_key_to_idx: Dict[str, int] = {}
        self._blas_mats_bgr: Dict[int, np.ndarray] = {}
        self._blas_mats_gray: Dict[int, np.ndarray] = {}
        self._fine_bgr_cache: Dict[Tuple[str, int], np.ndarray] = {}
        self._fine_gray_cache: Dict[Tuple[str, int], np.ndarray] = {}
        self._blas_cost_arr: Optional[np.ndarray] = None
        self._slot_cache: Dict[int, Dict[str, Any]] = {}

    def clear_shop_cache(self) -> None:
        """Clear per-slot pixel-diff cache (invalidated on metadata/template reload or manual shop change)."""
        with self._lock:
            self._cache_gen += 1
            self._slot_cache.clear()

    def _rebuild_blas_cost_array(self) -> None:
        with self._lock:
            if not self._blas_keys:
                self._blas_cost_arr = None
                return
            self._blas_cost_arr = np.array(
                [int(self._champ_costs.get(k, 0) or 0) for k in self._blas_keys],
                dtype=np.int32,
            )

    def set_champion_metadata(self, champions: Dict) -> None:
        """Register Set 19 champion names (VI + EN) and costs for border filtering & nameplate OCR."""
        new_costs: Dict[str, int] = {}
        new_index: List[Tuple[str, str, int]] = []
        seen: set[Tuple[str, str]] = set()
        for ck, info in champions.items():
            cost = int(getattr(info, "cost", 1) or 1)
            new_costs[ck] = cost
            for raw_name in (getattr(info, "name", ""), getattr(info, "en_name", ""), ck):
                norm = re.sub(r"[^a-z0-9]", "", strip_accents(str(raw_name)).lower())
                if norm and (ck, norm) not in seen:
                    seen.add((ck, norm))
                    new_index.append((ck, norm, cost))
        with self._lock:
            self._champ_costs = new_costs
            self._name_index = new_index
            self._rebuild_blas_cost_array()
            self.clear_shop_cache()

    def load_templates(self, dirs: Optional[List[Path]] = None) -> int:
        search_dirs = dirs or [CUSTOM_TEMPLATES_DIR, ICONS_CHAMP_DIR]
        with self._lock:
            known_costs = dict(self._champ_costs)
        new_templates: Dict[str, np.ndarray] = {}
        new_bgr_templates: Dict[str, np.ndarray] = {}
        new_custom_keys: set[str] = set()
        exact_loaded: set[str] = set()
        loaded = 0
        for d in search_dirs:
            if not d.exists():
                continue
            is_custom = (d == CUSTOM_TEMPLATES_DIR)
            # Load exact canonical stems (e.g. akali.png) before skin/variant files (e.g. akalikda.png)
            # so variants never overwrite canonical champion portraits.
            png_files = sorted(
                d.glob("*.png"),
                key=lambda fp: (0 if fp.stem.lower() == normalize_champ_key(fp.stem) else 1, fp.name.lower()),
            )
            for p in png_files:
                ck = normalize_champ_key(p.stem)
                if not ck:
                    continue
                if ck in new_custom_keys and not is_custom:
                    continue
                if not is_custom:
                    if known_costs and ck not in known_costs:
                        continue
                    is_exact_stem = p.stem.lower() == ck
                    if ck in exact_loaded and not is_exact_stem:
                        continue
                img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img_bgr is None or img_bgr.size == 0:
                    continue
                img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                h, w = img_gray.shape[:2]
                # Full portrait face crop (trim 6% rounded corners) for MetaTFT square icons;
                # wider crop for custom F6 full shop card captures.
                if is_custom:
                    core_g = img_gray[int(h * 0.08) : int(h * 0.88), int(w * 0.08) : int(w * 0.92)]
                    core_b = img_bgr[int(h * 0.08) : int(h * 0.88), int(w * 0.08) : int(w * 0.92)]
                    new_custom_keys.add(ck)
                else:
                    core_g = img_gray[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)]
                    core_b = img_bgr[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)]
                if core_g.size > 0 and core_b.size > 0:
                    was_new = ck not in new_templates
                    new_templates[ck] = core_g
                    new_bgr_templates[ck] = core_b
                    if not is_custom and p.stem.lower() == ck:
                        exact_loaded.add(ck)
                    if was_new:
                        loaded += 1

        # Prebuild vectorized BLAS coarse matrices for all standard square CDN portrait icons (<15ms build once)
        cdn_keys = sorted(k for k in new_bgr_templates.keys() if k not in new_custom_keys)
        new_key_to_idx = {k: idx for idx, k in enumerate(cdn_keys)}
        mats_b: Dict[int, np.ndarray] = {}
        mats_g: Dict[int, np.ndarray] = {}
        if cdn_keys:
            for sz, _stride in self._SHOP_COARSE_SPECS:
                cols_b: List[np.ndarray] = []
                cols_g: List[np.ndarray] = []
                for ck in cdn_keys:
                    rb = cv2.resize(new_bgr_templates[ck], (sz, sz), interpolation=cv2.INTER_AREA)
                    vb = rb.astype(np.float32).ravel()
                    vb -= float(vb.mean())
                    nb = float(np.linalg.norm(vb))
                    cols_b.append(vb / (nb if nb > 1e-5 else 1.0))

                    rg = cv2.cvtColor(rb, cv2.COLOR_BGR2GRAY)
                    vg = rg.astype(np.float32).ravel()
                    vg -= float(vg.mean())
                    ng = float(np.linalg.norm(vg))
                    cols_g.append(vg / (ng if ng > 1e-5 else 1.0))
                mats_b[sz] = np.ascontiguousarray(np.stack(cols_b, axis=1))
                mats_g[sz] = np.ascontiguousarray(np.stack(cols_g, axis=1))

        with self._lock:
            self._templates = new_templates
            self._bgr_templates = new_bgr_templates
            self._custom_keys = new_custom_keys
            self._resize_cache = {}
            self._fine_bgr_cache = {}
            self._fine_gray_cache = {}
            self._blas_keys = cdn_keys
            self._blas_key_to_idx = new_key_to_idx
            self._blas_mats_bgr = mats_b
            self._blas_mats_gray = mats_g
            self._rebuild_blas_cost_array()
            self.clear_shop_cache()
        return loaded

    def _get_fine_shop_template(
        self,
        ck: str,
        sz: int,
        grayscale: bool,
        bgr_templates_snap: Optional[Dict[str, np.ndarray]] = None,
        expected_gen: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        key = (ck, sz)
        with self._lock:
            cache = self._fine_gray_cache if grayscale else self._fine_bgr_cache
            tmpl = cache.get(key)
            if tmpl is not None and (expected_gen is None or self._cache_gen == expected_gen):
                return tmpl
            src = bgr_templates_snap.get(ck) if bgr_templates_snap is not None else self._bgr_templates.get(ck)
            gen_snap = self._cache_gen if expected_gen is None else expected_gen
        if src is None or src.size == 0:
            return None
        rb = cv2.resize(src, (sz, sz), interpolation=cv2.INTER_AREA)
        rg = cv2.cvtColor(rb, cv2.COLOR_BGR2GRAY)
        with self._lock:
            if self._cache_gen == gen_snap:
                if len(self._fine_bgr_cache) >= 2048:
                    self._fine_bgr_cache.clear()
                    self._fine_gray_cache.clear()
                self._fine_bgr_cache[key] = rb
                self._fine_gray_cache[key] = rg
        return rg if grayscale else rb

    @property
    def template_count(self) -> int:
        with self._lock:
            return len(self._templates)

    @staticmethod
    def is_slot_empty(slot_bgr: np.ndarray) -> bool:
        """Detect an already-purchased dark low-contrast empty shop slot (ignoring outer border bleed)."""
        if slot_bgr is None or slot_bgr.size == 0:
            return True
        sh, sw = slot_bgr.shape[:2]
        iy0, iy1 = int(sh * 0.12), max(int(sh * 0.12) + 1, int(sh * 0.76))
        ix0, ix1 = int(sw * 0.10), max(int(sw * 0.10) + 1, int(sw * 0.90))
        inner = slot_bgr[iy0:iy1, ix0:ix1]
        if inner.size == 0:
            return True
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        if not (float(gray.std()) < 16.0 and float(gray.mean()) < 48.0):
            return False
        # Double-check bottom nameplate text strip so very dark-art champions aren't falsely treated as empty
        ny0, ny1 = int(sh * 0.80), max(int(sh * 0.80) + 1, int(sh * 0.96))
        nx0, nx1 = int(sw * 0.06), max(int(sw * 0.06) + 1, int(sw * 0.74))
        name_strip = slot_bgr[ny0:ny1, nx0:nx1]
        if name_strip.size > 0:
            nhsv = cv2.cvtColor(name_strip, cv2.COLOR_BGR2HSV)
            txt_ratio = float(((nhsv[:, :, 2] >= 115) & (nhsv[:, :, 1] <= 105)).mean())
            if txt_ratio >= 0.025:
                return False
        return True

    @staticmethod
    def is_sell_banner(shop_bgr: np.ndarray) -> bool:
        """Detect 'Sell for Xg' overlay (legacy red/amber OR UE 5.7 dark slate-teal flat banner with centered text)."""
        if shop_bgr is None or shop_bgr.size == 0:
            return False
        sh, sw = shop_bgr.shape[:2]
        if sh < 20 or sw < 100:
            return False
        hsv = cv2.cvtColor(shop_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red_amber = ((h_ch <= 20) | (h_ch >= 165)) & (s_ch >= 75) & (v_ch >= 35) & (v_ch <= 230)
        overall_red = float(red_amber.mean())
        fifth_w = max(1, sw // 5)
        red_fifths = sum(
            1 for i in range(5) if float(red_amber[:, i * fifth_w : (i + 1) * fifth_w].mean()) >= 0.35
        )
        if overall_red >= 0.45 and red_fifths >= 4:
            return True

        gray = cv2.cvtColor(shop_bgr, cv2.COLOR_BGR2GRAY)
        bottom_red = float(red_amber[int(sh * 0.78) : int(sh * 0.98), int(sw * 0.05) : int(sw * 0.95)].mean())
        if bottom_red >= 0.48 and red_fifths >= 4:
            mid_gray = gray[int(sh * 0.15) : int(sh * 0.75), int(sw * 0.08) : int(sw * 0.92)]
            if mid_gray.size > 0 and float(mid_gray.std()) < 48.0:
                return True

        # UE 5.7 TFT Standalone dark slate-teal 'Sell for Xg' full-width banner:
        # trim outer 4% border before measuring flat margin std + centered cream-white text
        by0, by1 = max(1, int(sh * 0.04)), min(sh - 1, int(sh * 0.96))
        bx0, bx1 = max(2, int(sw * 0.04)), min(sw - 2, int(sw * 0.96))
        inner_g = gray[by0:by1, bx0:bx1]
        igh, igw = inner_g.shape[:2]
        if igh >= 12 and igw >= 40:
            top_m = inner_g[: max(4, int(igh * 0.20)), :]
            bot_m = inner_g[min(igh - 4, int(igh * 0.80)) :, :]
            left_m = inner_g[:, : max(8, int(igw * 0.15))]
            right_m = inner_g[:, min(igw - 8, int(igw * 0.85)) :]
            if (
                float(top_m.std()) < 12.0
                and float(bot_m.std()) < 12.0
                and float(left_m.std()) < 12.0
                and float(right_m.std()) < 12.0
            ):
                bg_med = float(
                    np.median(
                        np.concatenate(
                            [top_m.ravel(), bot_m.ravel(), left_m.ravel(), right_m.ravel()]
                        )
                    )
                )
                if 10.0 <= bg_med <= 70.0:
                    center = inner_g[int(igh * 0.22) : int(igh * 0.78), int(igw * 0.20) : int(igw * 0.80)]
                    if center.size > 0 and int(center.max()) >= 110:
                        ctr_bright = float((center >= max(95.0, bg_med + 45.0)).mean())
                        if 0.003 <= ctr_bright <= 0.16:
                            return True
        return False

    @staticmethod
    def is_shop_hud_visible(xp_btn_bgr: Optional[np.ndarray], roll_btn_bgr: Optional[np.ndarray]) -> bool:
        """Verify bottom-left UE 5.7 Buy XP / Reroll dark-navy HUD buttons are rendered (False on Carousel/Loading!)."""
        for btn in (xp_btn_bgr, roll_btn_bgr):
            if btn is None or btn.size == 0:
                continue
            hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
            # UE 5.7 Buy XP / Reroll buttons have navy-teal fill (H=88..132) + crisp (or 0-1g dimmed) white text
            h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            navy_fill = (h_ch >= 88) & (h_ch <= 132) & (v_ch >= 14) & (v_ch <= 125) & (s_ch <= 195)
            dark_neutral = (v_ch >= 14) & (v_ch <= 95) & (s_ch <= 55)
            dark_hud = float((navy_fill | dark_neutral).mean())
            navy_frac = float(navy_fill.mean())
            bright_txt = float(((v_ch >= 155) & (s_ch <= 120)).mean())
            dim_txt = float(((v_ch >= 105) & (s_ch <= 115)).mean())
            if dark_hud >= 0.42 and navy_frac >= 0.14 and (bright_txt >= 0.015 or dim_txt >= 0.015):
                return True
        return False

    @staticmethod
    def is_shop_locked(lock_bgr: np.ndarray) -> bool:
        """Detect active golden/bright shop lock icon vs dim muted unlocked icon on shop_lock_rect."""
        if lock_bgr is None or lock_bgr.size == 0:
            return False
        lh, lw = lock_bgr.shape[:2]
        y0, y1 = int(lh * 0.18), max(int(lh * 0.18) + 1, int(lh * 0.82))
        x0, x1 = int(lw * 0.22), max(int(lw * 0.22) + 1, int(lw * 0.78))
        crop = lock_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gold_glow = (h_ch >= 14) & (h_ch <= 38) & (s_ch >= 100) & (v_ch >= 145)
        bright_gold = (h_ch >= 12) & (h_ch <= 40) & (s_ch >= 80) & (v_ch >= 185)
        return float(gold_glow.mean()) >= 0.18 or float(bright_gold.mean()) >= 0.14

    @staticmethod
    def classify_slot_cost_border(slot_bgr: np.ndarray) -> Optional[int]:
        """Classify TFT shop card cost tier (1..5) from its bottom colored nameplate border via HSV (<0.15ms)."""
        if slot_bgr is None or slot_bgr.size == 0:
            return None
        sh, sw = slot_bgr.shape[:2]
        # Crop lower nameplate bar y=83%..97%, x=6%..72% to exclude portrait art & bottom-right gold coin icon
        strip = slot_bgr[int(sh * 0.83) : int(sh * 0.97), int(sw * 0.06) : int(sw * 0.72)]
        if strip.size == 0:
            return None
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        # UE 5.7 unhovered 2-cost emerald nameplates render at H~78..84, S~155..175, V~54..62
        # while 1-cost slate gray renders at H~104, S~125..135, V~48..52 (excluded from green band).
        colored = ((sat >= 75) & (val >= 70)) | ((hue >= 42) & (hue <= 89) & (sat >= 110) & (val >= 48))
        if float(colored.mean()) < 0.12:
            # Distinguish genuine 1-cost slate/silver border from heavily dimmed/desaturated unaffordable cards
            bg_mask = ~((val >= 150) & (sat <= 85))
            bg_v = val[bg_mask] if np.any(bg_mask) else val.ravel()
            bg_s = sat[bg_mask] if np.any(bg_mask) else sat.ravel()
            med_bg_v = float(np.median(bg_v)) if bg_v.size > 0 else 0.0
            med_bg_s = float(np.median(bg_s)) if bg_s.size > 0 else 0.0
            has_silver_border = float(((val >= 72) & (sat <= 75)).mean()) >= 0.25
            port_top = slot_bgr[int(sh * 0.08) : int(sh * 0.72), int(sw * 0.20) : int(sw * 0.92)]
            port_desat = (
                port_top.size > 0
                and float(cv2.cvtColor(port_top, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) < 22.0
            )
            if not has_silver_border and (
                port_desat
                or med_bg_v < 42.0
                or (med_bg_v < 65.0 and med_bg_s < 40.0)
            ):
                return None
            # Low saturation with genuine slate/silver border -> 1-cost card
            return 1
        hues = hue[colored]
        n_col = max(1, len(hues))
        # Iridescent cyan+magenta borders (7-cost / Encore / Unlockable / glowing upgrade) -> neutral hint
        cyan_frac = float(np.count_nonzero((hues >= 78) & (hues <= 116))) / n_col
        mag_frac = float(np.count_nonzero((hues >= 126) & (hues <= 170))) / n_col
        if (
            (cyan_frac >= 0.14 and mag_frac >= 0.14)
            or (cyan_frac >= 0.08 and mag_frac >= 0.22)
            or (cyan_frac >= 0.22 and mag_frac >= 0.08)
        ):
            return None
        # Gapless HSV hue histogram bucket mode covering full [0..180] circle (incl. H=39..44, 89)
        bucket_counts = {
            2: int(np.count_nonzero((hues >= 42) & (hues <= 89))),
            3: int(np.count_nonzero((hues >= 90) & (hues <= 123))),
            4: int(np.count_nonzero((hues >= 124) & (hues <= 168))),
            5: int(np.count_nonzero((hues <= 41) | (hues > 168))),
        }
        best_tier, best_cnt = max(bucket_counts.items(), key=lambda kv: kv[1])
        if best_cnt >= max(1, int(len(hues) * 0.30)):
            return best_tier
        return None

    def _cost_matches(
        self,
        ck: str,
        cost_hint: Optional[int],
        card_cost: Optional[int] = None,
        champ_costs: Optional[Dict[str, int]] = None,
    ) -> bool:
        """Check whether champion metadata cost agrees with card_cost digit or cost_hint border tier."""
        if champ_costs is None:
            with self._lock:
                costs_map = self._champ_costs
        else:
            costs_map = champ_costs
        if not costs_map:
            return True
        c_cost = costs_map.get(ck)
        if c_cost is None or c_cost <= 0:
            # Non-champion variant templates (e.g. nidaleecougar) must NOT bypass cost-border mismatch checks
            return False if (cost_hint is not None or (card_cost is not None and card_cost > 0)) else True
        if card_cost is not None and card_cost > 0 and c_cost == card_cost:
            return True
        if card_cost == 7:
            return c_cost == 7
        if cost_hint is None:
            return True
        eff_cost = 5 if c_cost >= 5 else c_cost
        return cost_hint == eff_cost

    def _apply_cost_border_adjustment(
        self,
        raw_score: float,
        ck: str,
        cost_hint: Optional[int],
        card_cost: Optional[int] = None,
        champ_costs: Optional[Dict[str, int]] = None,
    ) -> float:
        """Apply cost-border match bonus / sharpened mismatch penalty (-0.14 on colored 2..5g borders)."""
        if champ_costs is None:
            with self._lock:
                costs_map = self._champ_costs
        else:
            costs_map = champ_costs
        if not costs_map:
            return raw_score
        c_cost = costs_map.get(ck)
        if c_cost is None or c_cost <= 0:
            if card_cost == 7:
                return raw_score - 0.14
            if cost_hint is not None:
                return raw_score - (0.14 if cost_hint in (2, 3, 4, 5) else 0.045)
            return raw_score
        if card_cost == 7:
            return raw_score + 0.04 if c_cost == 7 else raw_score - 0.10
        if cost_hint is not None:
            eff_cost = 5 if c_cost >= 5 else c_cost
            if cost_hint == eff_cost or (card_cost is not None and card_cost > 0 and c_cost == card_cost):
                return raw_score + 0.035
            # Colored 2..5g borders are unmistakable; gray 1g border stays milder for dimmed unaffordable cards
            return raw_score - (0.14 if cost_hint in (2, 3, 4, 5) else 0.045)
        if card_cost is not None and card_cost > 0 and c_cost == card_cost:
            return raw_score + 0.035
        return raw_score

    def _match_shop_card_template(
        self,
        slot_bgr: np.ndarray,
        cost_hint: Optional[int] = None,
        card_cost: Optional[int] = None,
        candidates: Optional[Sequence[str]] = None,
    ) -> Tuple[Optional[str], float, float, float]:
        """Fast 2-stage BLAS + bracketed fine OpenCV + custom F6 template matching on a single shop slot.

        Returns (best_key, best_raw, runner_up_raw, best_eff).
        """
        if slot_bgr is None or slot_bgr.size == 0:
            return (None, 0.0, 0.0, 0.0)
        with self._lock:
            templates_snap = dict(self._templates)
            bgr_templates_snap = dict(self._bgr_templates)
            custom_templates = set(self._custom_keys)
            blas_keys = list(self._blas_keys)
            blas_key_to_idx = dict(self._blas_key_to_idx)
            blas_mats_bgr = dict(self._blas_mats_bgr)
            blas_mats_gray = dict(self._blas_mats_gray)
            blas_costs = self._blas_cost_arr
            champ_costs = dict(self._champ_costs)
            snap_gen = self._cache_gen
        if not templates_snap:
            return (None, 0.0, 0.0, 0.0)
        sh, sw = slot_bgr.shape[:2]
        cand_list = list(candidates) if candidates is not None else list(templates_snap.keys())
        if not cand_list:
            return (None, 0.0, 0.0, 0.0)

        # Track best (raw, eff) per distinct champion key across both CDN BLAS and Custom F6 paths
        evaluated: Dict[str, Tuple[float, float]] = {}

        # 2a) Vectorized BLAS coarse shortlist (ph=26) -> bracketed fine OpenCV (ph=52)
        cdn_cand_indices: Optional[np.ndarray] = None
        if blas_keys and blas_mats_bgr:
            if candidates is None:
                cdn_cand_indices = np.arange(len(blas_keys), dtype=np.int32)
            else:
                idx_list = [blas_key_to_idx[ck] for ck in cand_list if ck in blas_key_to_idx]
                if idx_list:
                    cdn_cand_indices = np.array(idx_list, dtype=np.int32)

        if cdn_cand_indices is not None and cdn_cand_indices.size > 0:
            px0 = int(round(sw * 0.34))
            px1 = max(px0 + 16, int(round(sw * 0.98)))
            py0 = int(round(sh * 0.02))
            py1 = max(py0 + 16, int(round(sh * 0.79)))
            port_bgr = slot_bgr[py0:py1, px0:px1]
            ph_r, pw_r = port_bgr.shape[:2]
            if ph_r >= 16 and pw_r >= 16:
                c_ph = self._SHOP_COARSE_PH
                c_pw = max(16, int(round(pw_r * (c_ph / float(ph_r)))))
                port_c = cv2.resize(port_bgr, (c_pw, c_ph), interpolation=cv2.INTER_AREA)
                # Auto-switch to grayscale mode for desaturated/dimmed 0-gold shop cards
                is_desat = float(cv2.cvtColor(port_c, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) < 22.0

                n_all = len(blas_keys)
                raw_coarse = np.full(n_all, -1.0, dtype=np.float32)
                best_csz = np.full(n_all, 12, dtype=np.int32)
                if is_desat:
                    port_cg = cv2.cvtColor(port_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    for sz, stride in self._SHOP_COARSE_SPECS:
                        if sz > c_ph or sz > c_pw:
                            continue
                        mat = blas_mats_gray.get(sz)
                        if mat is None or mat.shape[1] != n_all:
                            continue
                        win_v = sliding_window_view(port_cg, (sz, sz))[::stride, ::stride]
                        patches = win_v.reshape(-1, sz * sz)
                        patches = patches - patches.mean(axis=1, keepdims=True)
                        norms = np.linalg.norm(patches, axis=1, keepdims=True)
                        valid = norms[:, 0] > 1e-4
                        if not np.any(valid):
                            continue
                        sims = (patches[valid] / norms[valid]) @ mat
                        smax = sims.max(axis=0)
                        better = smax > raw_coarse
                        raw_coarse[better] = smax[better]
                        best_csz[better] = sz
                else:
                    port_cf = port_c.astype(np.float32)
                    for sz, stride in self._SHOP_COARSE_SPECS:
                        if sz > c_ph or sz > c_pw:
                            continue
                        mat = blas_mats_bgr.get(sz)
                        if mat is None or mat.shape[1] != n_all:
                            continue
                        win_v = sliding_window_view(port_cf, (sz, sz, 3))[::stride, ::stride, 0]
                        patches = win_v.reshape(-1, sz * sz * 3)
                        patches = patches - patches.mean(axis=1, keepdims=True)
                        norms = np.linalg.norm(patches, axis=1, keepdims=True)
                        valid = norms[:, 0] > 1e-4
                        if not np.any(valid):
                            continue
                        sims = (patches[valid] / norms[valid]) @ mat
                        smax = sims.max(axis=0)
                        better = smax > raw_coarse
                        raw_coarse[better] = smax[better]
                        best_csz[better] = sz

                adj_coarse = raw_coarse.copy()
                if blas_costs is not None and blas_costs.size == n_all and bool(np.any(blas_costs > 0)):
                    has_cost = blas_costs > 0
                    if card_cost == 7:
                        adj_coarse = raw_coarse + np.where(has_cost & (blas_costs == 7), 0.04, -0.06)
                    elif cost_hint is not None:
                        eff_cost = np.where(blas_costs >= 5, 5, blas_costs)
                        mismatch_pen = -0.06 if cost_hint in (2, 3, 4, 5) else -0.025
                        is_match = has_cost & (
                            (eff_cost == cost_hint)
                            | ((blas_costs == card_cost) if (card_cost is not None and card_cost > 0) else False)
                        )
                        adj_coarse = raw_coarse + np.where(is_match, 0.03, mismatch_pen)
                    elif card_cost is not None and card_cost > 0:
                        adj_coarse = raw_coarse + np.where(has_cost & (blas_costs == card_cost), 0.03, -0.03)

                sub_adj = adj_coarse[cdn_cand_indices]
                top_k = min(6, int(cdn_cand_indices.size))
                if top_k < int(cdn_cand_indices.size):
                    rel_top = np.argpartition(sub_adj, -top_k)[-top_k:]
                    rel_top = rel_top[np.argsort(sub_adj[rel_top])[::-1]]
                    shortlist = [int(cdn_cand_indices[int(r)]) for r in rel_top]
                else:
                    shortlist = [int(cdn_cand_indices[int(r)]) for r in np.argsort(sub_adj)[::-1]]

                # Always include top-2 raw coarse candidates so runner_up_raw is never understated
                sub_raw = raw_coarse[cdn_cand_indices]
                raw_k = min(2, int(cdn_cand_indices.size))
                if raw_k > 0:
                    raw_rel = (
                        np.argpartition(sub_raw, -raw_k)[-raw_k:]
                        if raw_k < int(cdn_cand_indices.size)
                        else np.arange(int(cdn_cand_indices.size))
                    )
                    raw_rel = raw_rel[np.argsort(sub_raw[raw_rel])[::-1]]
                    raw_top2 = [int(cdn_cand_indices[int(r)]) for r in raw_rel]
                    for ri in raw_top2:
                        if ri not in shortlist:
                            shortlist.append(ri)
                else:
                    raw_top2 = []

                f_ph = self._SHOP_FINE_PH
                f_pw = max(20, int(round(pw_r * (f_ph / float(ph_r)))))
                port_f = cv2.resize(port_bgr, (f_pw, f_ph), interpolation=cv2.INTER_AREA)
                port_f_use = cv2.cvtColor(port_f, cv2.COLOR_BGR2GRAY) if is_desat else port_f

                seen_raw_top = 0
                raw_top2_set = set(raw_top2)
                best_fine_raw = -1.0
                best_fine_ck: Optional[str] = None
                second_fine_raw = -1.0

                for idx_i, idx_c in enumerate(shortlist):
                    ck = blas_keys[idx_c]
                    csz = int(best_csz[idx_c])
                    fine_szs = self._SHOP_FINE_BRACKETS.get(csz, (20, 24, 28))
                    ck_raw = -1.0
                    for sz in fine_szs:
                        if sz >= f_ph or sz >= f_pw:
                            continue
                        tmpl_f = self._get_fine_shop_template(
                            ck,
                            sz,
                            grayscale=is_desat,
                            bgr_templates_snap=bgr_templates_snap,
                            expected_gen=snap_gen,
                        )
                        if tmpl_f is None:
                            continue
                        res = cv2.matchTemplate(port_f_use, tmpl_f, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val > ck_raw:
                            ck_raw = float(max_val)
                    if ck_raw < 0.0:
                        continue
                    ck_eff = self._apply_cost_border_adjustment(
                        ck_raw, ck, cost_hint, card_cost, champ_costs=champ_costs
                    )
                    evaluated[ck] = (ck_raw, ck_eff)
                    if idx_c in raw_top2_set:
                        seen_raw_top += 1
                    if ck_raw > best_fine_raw:
                        if best_fine_ck is not None:
                            second_fine_raw = max(second_fine_raw, best_fine_raw)
                        best_fine_raw = ck_raw
                        best_fine_ck = ck
                    elif ck_raw > second_fine_raw:
                        second_fine_raw = ck_raw

                    # Early-exit once >=2 candidates (including raw top-2) are evaluated and #1 is decisive
                    if (
                        idx_i >= 1
                        and seen_raw_top >= len(raw_top2_set)
                        and best_fine_raw >= 0.90
                        and (best_fine_raw - max(0.0, second_fine_raw)) >= 0.14
                    ):
                        break

        # 2b) Custom F6 full-card captures (or manually injected templates outside BLAS index)
        cur_best_eff = max((v[1] for v in evaluated.values()), default=0.0)
        custom_cands = [
            ck for ck in cand_list
            if ck in custom_templates or (ck in templates_snap and ck not in blas_key_to_idx)
        ]
        if custom_cands and cur_best_eff < 0.90:
            portrait_gray = cv2.cvtColor(slot_bgr[: int(sh * 0.78), :], cv2.COLOR_BGR2GRAY)
            ph, pw = portrait_gray.shape[:2]
            if ph > 56:
                ds = 56.0 / ph
                portrait_gray = cv2.resize(
                    portrait_gray,
                    (max(16, int(round(pw * ds))), 56),
                    interpolation=cv2.INTER_AREA,
                )
                ph, pw = portrait_gray.shape[:2]
            if ph >= 16 and pw >= 16:
                for ck in custom_cands:
                    tmpl = templates_snap.get(ck)
                    if tmpl is None:
                        continue
                    th, tw = tmpl.shape[:2]
                    ck_raw = -1.0
                    for frac in (0.72, 0.90):
                        target_h = max(14, int(ph * frac))
                        sc = target_h / max(1, th)
                        rw = max(12, int(round(tw * sc)))
                        rh = max(12, int(round(th * sc)))
                        if rh >= ph or rw >= pw:
                            continue
                        cache_key = (ck, rw, rh)
                        with self._lock:
                            resized = self._resize_cache.get(cache_key) if self._cache_gen == snap_gen else None
                        if resized is None:
                            resized = cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA)
                            with self._lock:
                                if self._cache_gen == snap_gen:
                                    if len(self._resize_cache) >= 1024:
                                        self._resize_cache.clear()
                                    self._resize_cache[cache_key] = resized
                        res = cv2.matchTemplate(portrait_gray, resized, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val > ck_raw:
                            ck_raw = float(max_val)
                    if ck_raw >= 0.0:
                        ck_eff = self._apply_cost_border_adjustment(
                            ck_raw, ck, cost_hint, card_cost, champ_costs=champ_costs
                        )
                        prev = evaluated.get(ck)
                        if prev is None or ck_eff > prev[1]:
                            evaluated[ck] = (ck_raw, ck_eff)

        if not evaluated:
            return (None, 0.0, 0.0, 0.0)
        best_k, (best_raw, best_eff) = max(evaluated.items(), key=lambda kv: (kv[1][1], kv[1][0]))
        runner_up_raw = max((v[0] for k, v in evaluated.items() if k != best_k), default=0.0)
        return (best_k, max(0.0, best_raw), max(0.0, runner_up_raw), max(0.0, best_eff))

    def _check_slot_cache(
        self,
        slot_bgr: np.ndarray,
        slot_idx: int,
        use_nameplate_ocr: bool,
        threshold: float,
        now: float,
        _entry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, np.ndarray, Optional[Tuple[str, float]], bool]:
        """Compute 24x16 uint8 thumb and check per-slot pixel-diff cache (<0.03ms per slot)."""
        thumb = cv2.resize(slot_bgr, (24, 16), interpolation=cv2.INTER_LINEAR)
        if _entry is not None:
            entry = _entry
        else:
            with self._lock:
                raw_entry = self._slot_cache.get(slot_idx)
                entry = dict(raw_entry) if raw_entry is not None else None
        if (
            entry is not None
            and (entry["use_ocr"] == use_nameplate_ocr or entry["use_ocr"] is True)
            and (now - float(entry["ts"])) < self._SLOT_CACHE_TTL_SEC
            and entry["thumb"].shape == thumb.shape
        ):
            abs_diff = cv2.absdiff(thumb, entry["thumb"])
            if float(abs_diff.mean()) < 2.2:
                flat = abs_diff.ravel()
                p98_idx = int(round((flat.size - 1) * 0.98))
                if float(np.partition(flat, p98_idx)[p98_idx]) < 18.0:
                    cached_hit = entry["raw_hit"]
                    cached_ocr_conf = bool(entry.get("ocr_confirmed", False))
                    if not (
                        use_nameplate_ocr
                        and cached_hit is not None
                        and not cached_ocr_conf
                        and threshold > 0.88
                        and cached_hit[1] < threshold
                    ):
                        return (True, thumb, cached_hit, cached_ocr_conf)
        return (False, thumb, None, False)

    @staticmethod
    def _filter_slot_hit(
        raw_hit: Optional[Tuple[str, float]],
        ocr_confirmed: bool,
        target_set: Optional[set[str]],
        threshold: float,
    ) -> Optional[Tuple[str, float]]:
        if raw_hit is None:
            return None
        ck, sc = raw_hit
        if target_set is not None and ck not in target_set:
            return None
        if not ocr_confirmed and sc < threshold:
            return None
        if ocr_confirmed and threshold > 0.72 and sc < threshold:
            return None
        return (ck, sc)

    def scan_slot(
        self,
        slot_bgr: np.ndarray,
        target_keys: Optional[List[str]] = None,
        threshold: float = 0.72,
        use_nameplate_ocr: bool = True,
        use_cache: bool = False,
        slot_idx: Optional[int] = None,
        _precomputed_thumb: Optional[np.ndarray] = None,
        _cache_gen: Optional[int] = None,
    ) -> Optional[Tuple[str, float]]:
        """Scan 1 TFT PC shop slot using 3-Signal Cross-Verification (Cost Digit + Border + Portrait + Selective OCR)."""
        if slot_bgr is None or slot_bgr.size == 0:
            return None
        target_set = {normalize_champ_key(k) or k for k in target_keys} if target_keys else None

        thumb: Optional[np.ndarray] = _precomputed_thumb
        now = 0.0
        with self._lock:
            start_gen = self._cache_gen if _cache_gen is None else _cache_gen
            champ_costs_snap = dict(self._champ_costs)
            name_index_snap = list(self._name_index)
            slot_entry_snap = (
                dict(self._slot_cache[slot_idx])
                if (use_cache and slot_idx is not None and thumb is None and slot_idx in self._slot_cache)
                else None
            )
        if use_cache and slot_idx is not None and thumb is None:
            now = time.monotonic()
            hit_ok, thumb, cached_hit, cached_ocr_conf = self._check_slot_cache(
                slot_bgr,
                slot_idx,
                use_nameplate_ocr=use_nameplate_ocr,
                threshold=threshold,
                now=now,
                _entry=slot_entry_snap,
            )
            if hit_ok:
                return self._filter_slot_hit(cached_hit, cached_ocr_conf, target_set, threshold)

        def _store_and_return(
            raw_hit: Optional[Tuple[str, float]],
            ocr_confirmed: bool = False,
        ) -> Optional[Tuple[str, float]]:
            if use_cache and slot_idx is not None and thumb is not None:
                with self._lock:
                    if self._cache_gen == start_gen:
                        self._slot_cache[slot_idx] = {
                            "thumb": thumb,
                            "raw_hit": raw_hit,
                            "ts": now if now > 0.0 else time.monotonic(),
                            "use_ocr": bool(use_nameplate_ocr),
                            "ocr_confirmed": bool(ocr_confirmed),
                        }
            return self._filter_slot_hit(raw_hit, ocr_confirmed, target_set, threshold)

        # 1) Reject already-purchased empty dark slot
        if self.is_slot_empty(slot_bgr):
            return _store_and_return(None, False)

        # 2) Reject 0-gold non-champion cards (e.g. Accordion / Encore item cards) immediately (<0.2ms)
        card_cost: Optional[int] = self.ocr.read_shop_card_cost(slot_bgr) if self.ocr is not None else None
        if card_cost == 0:
            return _store_and_return(None, True)

        # 3) Fast Cost-Border + 2-Stage Portrait Template Match (~2.5-6ms)
        cost_hint = self.classify_slot_cost_border(slot_bgr)
        port_k, port_raw, runner_up_raw, port_eff = self._match_shop_card_template(
            slot_bgr,
            cost_hint=cost_hint,
            card_cost=card_cost,
        )
        port_margin = port_raw - runner_up_raw
        port_cost_ok = port_k is not None and self._cost_matches(
            port_k, cost_hint, card_cost, champ_costs=champ_costs_snap
        )

        # 4) Fast-Accept (Skip ddddocr on crystal-clear high-margin portraits!)
        fast_req = max(0.88, threshold) if (use_nameplate_ocr and threshold > 0.88) else 0.88
        if (
            port_k is not None
            and port_raw >= fast_req
            and port_margin >= 0.08
            and port_cost_ok
        ):
            return _store_and_return((port_k, min(0.99, round(port_raw, 3))), False)

        # 5) Selective OCR + 3-Signal Fusion
        if use_nameplate_ocr and self.ocr is not None and self.ocr.has_ddddocr and name_index_snap:
            ocr_cost_hint = (
                7
                if card_cost == 7
                else (cost_hint if cost_hint is not None else (card_cost if (card_cost is not None and card_cost > 0) else None))
            )
            ocr_det = self.ocr.read_shop_card_name_detailed(
                slot_bgr,
                name_index_snap,
                cost_hint=ocr_cost_hint,
                champ_costs=champ_costs_snap,
            )
            ocr_k: Optional[str] = ocr_det.get("champ_key")
            ocr_score = float(ocr_det.get("score") or 0.0)
            ocr_raw = float(ocr_det.get("raw_ratio") or 0.0)
            ocr_margin = float(ocr_det.get("margin") or 0.0)
            raw_text = str(ocr_det.get("raw_text") or "")
            clean_raw_text = re.sub(r"[^a-z]", "", strip_accents(raw_text).lower())

            # Case A: Portrait + OCR Agreement
            if port_k is not None and ocr_k == port_k and port_raw >= 0.45 and ocr_raw >= 0.62:
                return _store_and_return((port_k, min(0.99, round(max(port_raw, ocr_score), 3))), True)

            # Case B: Readable Non-Champion Reject (e.g. 'Accordion' / tooltip text)
            if len(clean_raw_text) >= 4 and ocr_raw < 0.65:
                if port_k is not None and port_raw >= 0.90 and port_margin >= 0.10 and port_cost_ok:
                    return _store_and_return((port_k, min(0.99, round(port_raw, 3))), False)
                return _store_and_return(None, True)

            # Case C: Disagreement / OCR-Only
            if (
                port_k is not None
                and port_raw >= 0.84
                and port_margin >= 0.08
                and port_cost_ok
                and ocr_raw < 0.90
            ):
                return _store_and_return((port_k, min(0.99, round(port_raw, 3))), False)

            ocr_cost_ok = ocr_k is not None and self._cost_matches(
                ocr_k, cost_hint, card_cost, champ_costs=champ_costs_snap
            )
            is_short_vi = (
                ocr_k == "vi"
                and clean_raw_text == "vi"
                and ocr_raw >= 0.95
                and (cost_hint == 5 or card_cost == 5)
            )
            if (
                ocr_k is not None
                and ocr_raw >= 0.92
                and (len(clean_raw_text) >= 3 or is_short_vi)
                and ocr_margin >= 0.10
                and ocr_cost_ok
                and (port_raw < 0.72 or port_k == ocr_k)
            ):
                return _store_and_return((ocr_k, min(0.99, round(ocr_score, 3))), True)

            # Uncertain -> NEVER guess and mis-pick!
            return _store_and_return(None, True)

        # 6) No-OCR Mode (use_nameplate_ocr=False or OCR unavailable)
        if port_k is not None and (port_margin >= 0.04 or port_raw >= 0.85):
            return _store_and_return((port_k, min(0.99, round(port_eff, 3))), False)
        return _store_and_return(None, False)

    def scan_shop(
        self,
        shop_bgr: np.ndarray,
        target_keys: Optional[List[str]] = None,
        threshold: float = 0.72,
        use_nameplate_ocr: bool = True,
        use_cache: bool = True,
    ) -> List[Optional[Tuple[str, float]]]:
        """Scan 5 TFT PC shop slots using 3-Signal Cross-Verification + Per-Slot Pixel-Diff Cache."""
        if shop_bgr is None or shop_bgr.size == 0:
            return [None] * 5
        sw = shop_bgr.shape[1]
        slot_w = sw / 5.0
        target_set = {normalize_champ_key(k) or k for k in target_keys} if target_keys else None
        slots = [
            shop_bgr[:, int(round(i * slot_w)) : int(round((i + 1) * slot_w))]
            for i in range(5)
        ]

        # Fast-path: snapshot cache generation & entries under lock; if all 5 slots match, skip full-strip HSV sell check (<0.2ms!)
        start_gen: Optional[int] = None
        pre_checks: Optional[List[Tuple[bool, np.ndarray, Optional[Tuple[str, float]], bool]]] = None
        if use_cache:
            now = time.monotonic()
            with self._lock:
                start_gen = self._cache_gen
                slot_entries_snap: Optional[List[Optional[Dict[str, Any]]]] = (
                    [dict(self._slot_cache[i]) if i in self._slot_cache else None for i in range(5)]
                    if len(self._slot_cache) == 5
                    else None
                )
            if slot_entries_snap is not None and all(e is not None for e in slot_entries_snap):
                pre_checks = [
                    self._check_slot_cache(
                        slots[i],
                        i,
                        use_nameplate_ocr=use_nameplate_ocr,
                        threshold=threshold,
                        now=now,
                        _entry=slot_entries_snap[i],
                    )
                    for i in range(5)
                ]
                if all(pc[0] for pc in pre_checks):
                    return [
                        self._filter_slot_hit(pc[2], pc[3], target_set, threshold)
                        for pc in pre_checks
                    ]

        if self.is_sell_banner(shop_bgr):
            return [None] * 5

        results: List[Optional[Tuple[str, float]]] = []
        for i in range(5):
            if pre_checks is not None:
                hit_ok, thumb_i, cached_hit, cached_ocr_conf = pre_checks[i]
                if hit_ok:
                    results.append(self._filter_slot_hit(cached_hit, cached_ocr_conf, target_set, threshold))
                    continue
                results.append(
                    self.scan_slot(
                        slots[i],
                        target_keys=target_keys,
                        threshold=threshold,
                        use_nameplate_ocr=use_nameplate_ocr,
                        use_cache=use_cache,
                        slot_idx=i,
                        _precomputed_thumb=thumb_i,
                        _cache_gen=start_gen,
                    )
                )
            else:
                results.append(
                    self.scan_slot(
                        slots[i],
                        target_keys=target_keys,
                        threshold=threshold,
                        use_nameplate_ocr=use_nameplate_ocr,
                        use_cache=use_cache,
                        slot_idx=i,
                        _cache_gen=start_gen,
                    )
                )
        return results

    def verify_single_slot(
        self,
        slot_bgr: np.ndarray,
        expected_key: str,
        threshold: float = 0.72,
        use_nameplate_ocr: bool = True,
    ) -> Tuple[bool, Optional[str], float]:
        """Freshly verify a single shop slot against expected_key (<8ms typical; bypasses slot cache)."""
        exp_k = normalize_champ_key(expected_key)
        if not exp_k or slot_bgr is None or slot_bgr.size == 0:
            return (False, None, 0.0)
        hit = self.scan_slot(
            slot_bgr,
            target_keys=None,
            threshold=threshold,
            use_nameplate_ocr=use_nameplate_ocr,
            use_cache=False,
            slot_idx=None,
        )
        if hit is None:
            return (False, None, 0.0)
        det_k, det_score = hit
        det_norm = normalize_champ_key(det_k) or det_k
        return (det_norm == exp_k, det_k, float(det_score))

    @staticmethod
    def detect_midround_shop_purchase(
        prev_slots: List[Optional[str]],
        curr_slots: List[Optional[str]],
    ) -> List[str]:
        """Detect instant manual shop purchases (<100ms): 1-2 slots go champ->None while >=1 other remains unchanged."""
        if len(prev_slots) != 5 or len(curr_slots) != 5:
            return []
        unchanged = 0
        bought: List[str] = []
        changed_new = 0
        for p, c in zip(prev_slots, curr_slots):
            if p is not None and c is None:
                bought.append(p)
            elif p == c and p is not None:
                unchanged += 1
            elif p != c and c is not None:
                changed_new += 1
        # If >=1 slot stayed identical and 0 new champions appeared, it's a manual buy (not a Roll!)
        if 1 <= len(bought) <= 2 and unchanged >= 1 and changed_new == 0:
            return bought
        return []


class BoardVisionScanner:
    """Sub-5ms HSV scanners for Ally/Enemy HP bars, Combat state, Item counts, Loot Orbs, and Accept Button."""

    @staticmethod
    def detect_green_hp_bars(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> List[Tuple[int, int, int, int]]:
        """Detect ally green HP bars (<3ms) with black border validation and Tactician-bar exclusion."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([46, 112, 102], dtype=np.uint8),
            np.array([72, 255, 255], dtype=np.uint8),
        )
        # Bridge 1000-HP black divider ticks horizontally
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(7 * scale)), 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tac_bars = BoardVisionScanner.detect_tactician_bars(img_bgr, origin_x=0, origin_y=0, scale=scale)
        tac_pad = max(2, int(round(4.0 * scale)))
        bars: List[Tuple[int, int, int, int]] = []
        v_chan = hsv[:, :, 2]
        ih, iw = img_bgr.shape[:2]
        # UE 5.7 live champion HP bars measure ~63x4.5 @1080p (70x5 @1200p);
        # reject Tactician bar (~102x12 @1080p, ~8px @720p) and small grass noise.
        min_w = max(32, int(38 * scale))
        max_w = int(94 * scale)
        min_h = max(2, int(2.5 * scale))
        max_h = max(4, int(round(7.5 * scale)))

        max_merged_h = max(max_h + 2, int(round(28.0 * scale)))
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < min_w or h < min_h:
                continue
            if tac_bars and any(
                x < (tcx + tw // 2 + tac_pad)
                and (x + w) > (tcx - tw // 2 - tac_pad)
                and y < (tcy + th // 2 + tac_pad)
                and (y + h) > (tcy - th // 2 - tac_pad)
                for tcx, tcy, tw, th in tac_bars
            ):
                continue
            bx, by, bw, bh = x, y, w, h
            if h > max_h:
                # Recover thin champion HP bar when a green champion accessory (e.g. surfboard) touches its side
                if h > max_merged_h or w > int(round(145.0 * scale)):
                    continue
                sub_m = mask[y : y + h, x : x + w] > 0
                r_cnts = sub_m.sum(axis=1)
                band_rows = np.where(r_cnts >= min_w)[0]
                if band_rows.size < min_h or band_rows.size > max_h:
                    continue
                if int(band_rows[-1] - band_rows[0] + 1) > max_h:
                    continue
                ry0, ry1 = int(band_rows[0]), int(band_rows[-1])
                bh = ry1 - ry0 + 1
                col_ok = sub_m[ry0 : ry1 + 1, :].mean(axis=0) >= 0.60
                # Pick longest contiguous horizontal bar core (trims side accessory tail)
                best_run: Tuple[int, int] = (0, -1)
                in_c, cs = False, 0
                for ci, ok_c in enumerate(col_ok.tolist()):
                    if ok_c:
                        if not in_c:
                            cs = ci
                            in_c = True
                    elif in_c:
                        if (ci - 1 - cs) > (best_run[1] - best_run[0]):
                            best_run = (cs, ci - 1)
                        in_c = False
                if in_c and (len(col_ok) - 1 - cs) > (best_run[1] - best_run[0]):
                    best_run = (cs, len(col_ok) - 1)
                bw = best_run[1] - best_run[0] + 1
                if not (min_w <= bw <= max_w):
                    # If still slightly wider due to touching green tail on right, try tight core within max_w
                    if bw > max_w and bw <= int(round(115.0 * scale)):
                        # Clamp to nominal 70*scale bar width anchored on left edge of HP bar
                        bw = min(max_w, int(round(65.0 * scale)))
                    else:
                        continue
                bx = x + best_run[0]
                by = y + ry0
            elif w > max_w:
                continue

            if bw / max(1, bh) < 4.2:
                continue
            top_y = max(0, by - 2)
            bot_y = min(ih - 1, by + bh + 1)
            top_dark = float(v_chan[top_y, bx : bx + bw].mean()) < 105.0
            bot_dark = float(v_chan[bot_y, bx : bx + bw].mean()) < 105.0
            if not (top_dark or bot_dark):
                continue
            bars.append((origin_x + bx + bw // 2, origin_y + by + bh // 2, bw, bh))
        return bars

    @staticmethod
    def _scan_carousel_tactician_mask(
        mask: np.ndarray,
        v_chan: np.ndarray,
        origin_x: int,
        origin_y: int,
        scale: float,
        win_right: Optional[int],
        my_hp: Optional[int],
        is_ally: bool,
    ) -> List[Dict[str, Any]]:
        """Extract HP-invariant Tactician candidates via dark-frame trough reconstruction (1..100 HP)."""
        ih, iw = v_chan.shape[:2]
        s = max(0.35, float(scale or 1.0))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(5 * s)), 1))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_h = max(5, int(7 * s))
        max_h = max(min_h + 1, max(12, int(22 * s)))
        min_w = max(3, int(4 * s))
        max_w = max(min_w + 1, int(145 * s))
        w_nom = 104.0 * s
        max_scan_dx = max(int(round(136.0 * s)), min_w + 1)
        pad_y = max(1, int(round(2.0 * s)))
        max_gap = max(1, int(round(1.5 * s)))

        raw_cands: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_h <= h <= max_h and min_w <= w <= max_w):
                continue
            fill = cv2.contourArea(cnt) / max(1.0, float(w * h))
            if fill < 0.45:
                continue
            if win_right is not None and (origin_x + x) > (win_right - 185.0 * s):
                continue

            # Dark Frame Trough Reconstruction: recover full bar width even at 1..20 HP
            mid_y0 = y + max(1, h // 4)
            mid_y1 = max(mid_y0 + 1, y + h - max(1, h // 4))
            scan_start = x + w
            scan_end = min(iw, x + max_scan_dx)
            trough_right = scan_start
            if scan_start < scan_end:
                strip_v = v_chan[mid_y0:mid_y1, scan_start:scan_end]
                if strip_v.size > 0:
                    col_meds = np.median(strip_v, axis=0)
                    gap = 0
                    last_dark = -1
                    for ci, med_v in enumerate(col_meds.tolist()):
                        if med_v < 95.0:
                            last_dark = ci
                            gap = 0
                        else:
                            gap += 1
                            if gap > max_gap:
                                break
                    if last_dark >= 0:
                        trough_right = scan_start + last_dark + 1

            raw_frame_w = float(trough_right - x)
            clipped_right = trough_right >= (iw - 2)
            if w < 0.72 * w_nom and raw_frame_w < 0.68 * w_nom and not clipped_right:
                # Tiny colored blob with no empty dark HP trough to its right -> reject arena VFX/grass
                continue
            if raw_frame_w > 1.15 * w_nom:
                # Trough scan bled into dark arena background -> clamp cleanly to nominal frame width
                frame_w = max(float(w), w_nom)
            elif raw_frame_w < 0.75 * w_nom and clipped_right:
                frame_w = w_nom
            else:
                frame_w = max(float(w), raw_frame_w)

            # Validate dark top/bottom frame borders (mean V < 105)
            bx1 = min(iw, max(x + w, int(round(x + frame_w))))
            top_rows = v_chan[max(0, y - pad_y) : y, x:bx1]
            bot_rows = v_chan[y + h : min(ih, y + h + pad_y), x:bx1]
            top_dark = bool(top_rows.size > 0 and float(top_rows.mean(axis=1).min()) < 105.0)
            bot_dark = bool(bot_rows.size > 0 and float(bot_rows.mean(axis=1).min()) < 105.0)
            if y >= 1 and (y + h) < ih:
                if not (top_dark and bot_dark):
                    continue
            elif not (top_dark or bot_dark):
                continue

            # Candidate scoring: shape fit + level-medallion contrast (+1.5) + my_hp fill-ratio (+2.0)
            frame_fit = max(0.0, 1.0 - abs(frame_w - w_nom) / (0.45 * w_nom))
            h_fit = max(0.0, 1.0 - abs(float(h) - 12.0 * s) / (10.0 * s))
            score = 1.0 + float(fill) + 1.2 * frame_fit + 0.5 * h_fit

            med_x0 = max(0, x - int(round(24.0 * s)))
            med_x1 = max(0, x - max(1, int(round(2.0 * s))))
            med_y0 = max(0, y - int(round(4.0 * s)))
            med_y1 = min(ih, y + h + int(round(4.0 * s)))
            if (med_x1 - med_x0) >= max(4, int(5 * s)) and (med_y1 - med_y0) >= max(4, int(5 * s)):
                med_v = v_chan[med_y0:med_y1, med_x0:med_x1]
                v_span = float(np.percentile(med_v, 95) - np.percentile(med_v, 15))
                v_low = float(np.percentile(med_v, 20))
                if v_low < 115.0 and v_span >= 45.0:
                    score += 1.5 * min(1.0, (v_span - 35.0) / 50.0)

            if is_ally and my_hp is not None and my_hp > 0:
                exp_ratio = max(0.01, min(1.0, float(my_hp) / 100.0))
                obs_ratio = max(0.01, min(1.0, float(w) / max(1.0, frame_w)))
                hp_err = abs(obs_ratio - exp_ratio)
                if hp_err <= 0.22:
                    score += 2.0 * (1.0 - hp_err / 0.24)
                elif hp_err > 0.45:
                    score -= 0.6

            foot_xy = (
                int(round(origin_x + x + 0.5 * frame_w)),
                int(round(origin_y + y + 0.5 * h + 62.0 * s)),
            )
            raw_cands.append({
                "xy": foot_xy,
                "bar_rect": (int(x), int(y), int(w), int(h)),
                "score": round(float(score), 3),
            })

        # Deduplicate split bars within 28*s px, keeping highest score
        raw_cands.sort(key=lambda c: float(c["score"]), reverse=True)
        dedup_r2 = (28.0 * s) ** 2
        kept: List[Dict[str, Any]] = []
        for cand in raw_cands:
            cx, cy = cand["xy"]
            if any(((cx - kx) ** 2 + (cy - ky) ** 2) < dedup_r2 for kx, ky in (k["xy"] for k in kept)):
                continue
            kept.append(cand)
        return kept

    @staticmethod
    def _merge_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """Merge overlapping [x0, y0, x1, y1] bounding boxes so nearby bar fragments share one full-res crop."""
        if len(boxes) <= 1:
            return boxes
        merged = [list(b) for b in boxes]
        changed = True
        while changed:
            changed = False
            out: List[List[int]] = []
            for b in merged:
                did_merge = False
                for m in out:
                    if b[0] <= m[2] and b[2] >= m[0] and b[1] <= m[3] and b[3] >= m[1]:
                        m[0] = min(m[0], b[0])
                        m[1] = min(m[1], b[1])
                        m[2] = max(m[2], b[2])
                        m[3] = max(m[3], b[3])
                        did_merge = True
                        changed = True
                        break
                if not did_merge:
                    out.append(b)
            merged = out
        return [(b[0], b[1], b[2], b[3]) for b in merged]

    @staticmethod
    def _verify_ue5_level_badge_bar(
        hsv_crop: np.ndarray,
        mask: np.ndarray,
        origin_x: int,
        origin_y: int,
        scale: float,
        win_right: Optional[int],
        my_hp: Optional[int],
        is_ally: bool,
        allow_top_y: bool = False,
        win_left: int = 0,
        win_top: int = 0,
    ) -> List[Dict[str, Any]]:
        """Verify UE 5.7 player-colored Tactician bars anchored by the dark square level-badge on the left edge."""
        if hsv_crop is None or hsv_crop.size == 0:
            return []
        ih, iw = hsv_crop.shape[:2]
        s = max(0.35, float(scale or 1.0))
        h_ch = hsv_crop[:, :, 0]
        s_ch = hsv_crop[:, :, 1]
        v_ch = hsv_crop[:, :, 2]

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(5 * s)), 1))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_h = max(7, int(round(9.0 * s)))
        max_h = max(min_h + 2, int(round(20.0 * s)))
        min_w = max(6, int(round(8.0 * s)))
        max_w = max(min_w + 1, int(round(145.0 * s)))
        w_nom = 104.0 * s
        max_scan_dx = max(int(round(136.0 * s)), min_w + 1)
        pad_y = max(2, int(round(2.5 * s)))
        max_gap = max(1, int(round(1.5 * s)))

        raw_cands: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_h <= h <= max_h and min_w <= w <= max_w):
                continue
            if not allow_top_y and (origin_y + y - win_top) < 55.0 * s:
                continue
            if win_right is not None and (origin_x + x - win_left) < 200.0 * s:
                continue
            if win_right is not None and (origin_x + x) > (win_right - 185.0 * s):
                continue
            fill = cv2.contourArea(cnt) / max(1.0, float(w * h))
            if fill < 0.65:
                continue

            # UE 5.7 Tactician bars have flat smooth hue & saturation across the filled region (std(H)~0, std(S)~1)
            bar_h = h_ch[y : y + h, x : x + w]
            bar_s = s_ch[y : y + h, x : x + w]
            # Handle circular red wrap-around around H=0/180 cleanly
            h_std = float(bar_h.std())
            if h_std > 9.0:
                h_shift = (bar_h.astype(np.int16) + 90) % 180
                h_std = float(h_shift.std())
            if h_std > 9.0 or float(bar_s.std()) > 34.0:
                continue

            # Dark empty HP trough reconstruction on the right edge (works at any HP 10%..100%)
            mid_y0 = y + max(1, h // 4)
            mid_y1 = max(mid_y0 + 1, y + h - max(1, h // 4))
            scan_start = x + w
            scan_end = min(iw, x + max_scan_dx)
            trough_right = scan_start
            if scan_start < scan_end:
                strip_v = v_ch[mid_y0:mid_y1, scan_start:scan_end]
                if strip_v.size > 0:
                    col_meds = np.median(strip_v, axis=0)
                    gap = 0
                    last_dark = -1
                    for ci, med_v in enumerate(col_meds.tolist()):
                        if med_v < 82.0:
                            last_dark = ci
                            gap = 0
                        else:
                            gap += 1
                            if gap > max_gap:
                                break
                    if last_dark >= 0:
                        trough_right = scan_start + last_dark + 1

            raw_frame_w = float(trough_right - x)
            clipped_right = trough_right >= (iw - 2)
            if w < 0.72 * w_nom and raw_frame_w < 0.72 * w_nom and not clipped_right:
                continue
            if raw_frame_w > 1.25 * w_nom:
                frame_w = max(float(w), w_nom)
            elif raw_frame_w < 0.75 * w_nom and clipped_right:
                frame_w = w_nom
            else:
                frame_w = max(float(w), raw_frame_w)
            if not (0.76 * w_nom <= frame_w <= 1.25 * w_nom):
                continue

            # Crisp dark border directly above AND below the full HP bar frame
            bx1 = min(iw, max(x + w, int(round(x + min(frame_w, 1.12 * w_nom)))))
            top_rows = v_ch[max(0, y - pad_y) : y, x:bx1]
            bot_rows = v_ch[y + h : min(ih, y + h + pad_y), x:bx1]
            if top_rows.size == 0 or bot_rows.size == 0:
                continue
            if float(top_rows.mean(axis=1).min()) >= 78.0 or float(bot_rows.mean(axis=1).min()) >= 78.0:
                continue

            # Mandatory dark square level-number badge immediately on the left edge of UE 5.7 Tactician bars
            lx0 = max(0, x - int(round(26.0 * s)))
            lx1 = max(0, x - max(1, int(round(2.0 * s))))
            ly0 = max(0, y - int(round(4.0 * s)))
            ly1 = min(ih, y + h + int(round(4.0 * s)))
            if (lx1 - lx0) < max(6, int(round(9.0 * s))) or (ly1 - ly0) < max(6, int(round(9.0 * s))):
                continue
            lb_v = v_ch[ly0:ly1, lx0:lx1]
            lb_s = s_ch[ly0:ly1, lx0:lx1]
            lb_dark_frac = float((lb_v < 78).mean())
            lb_bright_frac = float(((lb_v >= 135) & (lb_s <= 95)).mean())
            if lb_dark_frac < 0.42 or lb_bright_frac < 0.025:
                continue

            frame_fit = max(0.0, 1.0 - abs(frame_w - w_nom) / (0.45 * w_nom))
            h_fit = max(0.0, 1.0 - abs(float(h) - 12.5 * s) / (9.0 * s))
            score = 2.2 + float(fill) + 1.2 * frame_fit + 0.6 * h_fit + min(1.0, lb_dark_frac)
            if is_ally and my_hp is not None and my_hp > 0:
                exp_ratio = max(0.01, min(1.0, float(my_hp) / 100.0))
                obs_ratio = max(0.01, min(1.0, float(w) / max(1.0, frame_w)))
                hp_err = abs(obs_ratio - exp_ratio)
                if hp_err <= 0.22:
                    score += 2.0 * (1.0 - hp_err / 0.24)
                elif hp_err > 0.45:
                    score -= 0.6

            foot_xy = (
                int(round(origin_x + x + 0.5 * min(frame_w, 1.08 * w_nom))),
                int(round(origin_y + y + 0.5 * h + 62.0 * s)),
            )
            raw_cands.append({
                "xy": foot_xy,
                "bar_rect": (int(x), int(y), int(w), int(h)),
                "score": round(float(score), 3),
            })

        raw_cands.sort(key=lambda c: float(c["score"]), reverse=True)
        dedup_r2 = (28.0 * s) ** 2
        kept: List[Dict[str, Any]] = []
        for cand in raw_cands:
            cx_p, cy_p = cand["xy"]
            if any(((cx_p - kx) ** 2 + (cy_p - ky) ** 2) < dedup_r2 for kx, ky in (k["xy"] for k in kept)):
                continue
            kept.append(cand)
        return kept

    @staticmethod
    def detect_carousel_tacticians(
        arena_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
        my_hp: Optional[int] = None,
        colorblind_fallback: bool = False,
        win_right: Optional[int] = None,
        win_left: int = 0,
        win_top: int = 0,
    ) -> Dict[str, Any]:
        """Fast 0.5x coarse -> 1.0x crop-verified HP-invariant Carousel Tactician detector (legacy + UE 5.7 player-colored bars)."""
        empty_res: Dict[str, Any] = {"ally_candidates": [], "ally_xy": None, "enemies_xy": []}
        if arena_bgr is None or arena_bgr.size == 0:
            return empty_res
        ih, iw = arena_bgr.shape[:2]
        s = max(0.35, float(scale or 1.0))

        # Direct 1.0x fast path for very small synthetic crops
        if ih < 120 or iw < 160:
            hsv = cv2.cvtColor(arena_bgr, cv2.COLOR_BGR2HSV)
            v_chan = hsv[:, :, 2]
            green_mask = cv2.inRange(
                hsv,
                np.array([40, 95, 95], dtype=np.uint8),
                np.array([82, 255, 255], dtype=np.uint8),
            )
            ally_cands = BoardVisionScanner._scan_carousel_tactician_mask(
                green_mask, v_chan, origin_x, origin_y, scale, win_right, my_hp, is_ally=True
            )
            if not ally_cands:
                sb_mask = cv2.inRange(
                    hsv,
                    np.array([100, 125, 145], dtype=np.uint8),
                    np.array([109, 178, 250], dtype=np.uint8),
                )
                ally_cands = BoardVisionScanner._verify_ue5_level_badge_bar(
                    hsv,
                    sb_mask,
                    origin_x,
                    origin_y,
                    scale,
                    win_right,
                    my_hp,
                    is_ally=True,
                    allow_top_y=True,
                    win_left=win_left,
                    win_top=win_top,
                )
            if colorblind_fallback and not ally_cands:
                yellow_mask = cv2.inRange(
                    hsv,
                    np.array([18, 130, 160], dtype=np.uint8),
                    np.array([36, 255, 255], dtype=np.uint8),
                )
                ally_cands = BoardVisionScanner._scan_carousel_tactician_mask(
                    yellow_mask, v_chan, origin_x, origin_y, scale, win_right, my_hp, is_ally=True
                )
            red_m1 = cv2.inRange(hsv, np.array([0, 130, 100], dtype=np.uint8), np.array([8, 255, 255], dtype=np.uint8))
            red_m2 = cv2.inRange(hsv, np.array([172, 130, 100], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
            red_mask = cv2.bitwise_or(red_m1, red_m2)
            enemy_cands = BoardVisionScanner._scan_carousel_tactician_mask(
                red_mask, v_chan, origin_x, origin_y, scale, win_right, my_hp=None, is_ally=False
            )
            return {
                "ally_candidates": ally_cands,
                "ally_xy": ally_cands[0]["xy"] if ally_cands else None,
                "enemies_xy": [e["xy"] for e in enemy_cands],
            }

        # Coarse 0.5x HSV candidate localization -> full 1.0x crop verification on candidate boxes only
        dw = max(32, iw // 2)
        dh = max(32, ih // 2)
        inv_x = float(iw) / float(dw)
        inv_y = float(ih) / float(dh)
        small = cv2.resize(arena_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        v_s = hsv_s[:, :, 2]
        k_coarse = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(round(3.0 * s))), 1))
        min_ch = max(2, int(round(2.5 * s)))
        max_ch = max(min_ch + 2, max(9, int(round(14.0 * s))))
        max_cw = max(12, int(round(82.0 * s)))
        pad_left = int(round(32.0 * s))
        pad_right_trough = int(round(146.0 * s))
        pad_y = max(6, int(round(8.0 * s)))
        dedup_r2 = (28.0 * s) ** 2

        def _verify_from_coarse(
            coarse_mask: np.ndarray,
            full_mask_fn: Any,
            is_ally: bool,
            ue5_badge_only: bool = False,
        ) -> List[Dict[str, Any]]:
            closed_c = cv2.morphologyEx(coarse_mask, cv2.MORPH_CLOSE, k_coarse)
            cnts_c, _ = cv2.findContours(closed_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_c:
                return []
            rois: List[Tuple[int, int, int, int]] = []
            for cnt in cnts_c:
                cx_c, cy_c, cw_c, ch_c = cv2.boundingRect(cnt)
                if not (min_ch <= ch_c <= max_ch and 1 <= cw_c <= max_cw):
                    continue
                fx = int(math.floor(cx_c * inv_x))
                fy = int(math.floor(cy_c * inv_y))
                fw = int(math.ceil(cw_c * inv_x))
                fh = int(math.ceil(ch_c * inv_y))
                if win_right is not None and (origin_x + fx) > (win_right - 178.0 * s):
                    continue
                if win_right is not None and iw >= int(round(1400.0 * s)) and (origin_x + fx - win_left) < 190.0 * s:
                    continue
                ty0_s = max(0, cy_c - 2)
                by1_s = min(dh, cy_c + ch_c + 2)
                if ue5_badge_only:
                    if (origin_y + fy - win_top) < 50.0 * s:
                        continue
                    if ch_c < max(3, int(round(4.0 * s))) or cw_c < max(4, int(round(4.0 * s))):
                        continue
                    if (cv2.contourArea(cnt) / max(1.0, float(cw_c * ch_c))) < 0.55:
                        continue
                    # Ultra-fast 0.5x dark top/bottom border + dark left level-box pre-filter
                    if ty0_s < cy_c and float(v_s[ty0_s:cy_c, cx_c : cx_c + cw_c].mean()) > 105.0:
                        continue
                    if (cy_c + ch_c) < by1_s and float(v_s[cy_c + ch_c : by1_s, cx_c : cx_c + cw_c].mean()) > 105.0:
                        continue
                    lx0_s = max(0, cx_c - max(6, int(round(12.0 * s))))
                    if lx0_s < cx_c and float(v_s[cy_c : cy_c + ch_c, lx0_s:cx_c].mean()) > 125.0:
                        continue
                else:
                    # Gentle 0.5x dark-border pre-filter for legacy green/red bars (prevents bright red arena floor blobs from blowing up full-res ROIs)
                    if ty0_s < cy_c and (cy_c + ch_c) < by1_s:
                        top_m = float(v_s[ty0_s:cy_c, cx_c : cx_c + cw_c].mean())
                        bot_m = float(v_s[cy_c + ch_c : by1_s, cx_c : cx_c + cw_c].mean())
                        if top_m > 140.0 or bot_m > 140.0:
                            continue
                rx0 = max(0, fx - pad_left)
                ry0 = max(0, fy - pad_y)
                rx1 = min(iw, fx + max(fw + int(round(12.0 * s)), pad_right_trough))
                ry1 = min(ih, fy + fh + pad_y)
                if (rx1 - rx0) >= 8 and (ry1 - ry0) >= 6:
                    rois.append((rx0, ry0, rx1, ry1))
            if not rois:
                return []
            merged_rois = BoardVisionScanner._merge_boxes(rois)
            collected: List[Dict[str, Any]] = []
            for rx0, ry0, rx1, ry1 in merged_rois:
                crop_hsv = cv2.cvtColor(arena_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
                crop_mask = full_mask_fn(crop_hsv)
                if ue5_badge_only:
                    crop_cands = BoardVisionScanner._verify_ue5_level_badge_bar(
                        crop_hsv,
                        crop_mask,
                        origin_x + rx0,
                        origin_y + ry0,
                        scale,
                        win_right,
                        my_hp if is_ally else None,
                        is_ally=is_ally,
                        win_left=win_left,
                        win_top=win_top,
                    )
                else:
                    crop_cands = BoardVisionScanner._scan_carousel_tactician_mask(
                        crop_mask,
                        crop_hsv[:, :, 2],
                        origin_x + rx0,
                        origin_y + ry0,
                        scale,
                        win_right,
                        my_hp if is_ally else None,
                        is_ally=is_ally,
                    )
                for cand in crop_cands:
                    bx, by, bw, bh = cand["bar_rect"]
                    cand["bar_rect"] = (bx + rx0, by + ry0, bw, bh)
                    collected.append(cand)
            if len(collected) <= 1:
                return collected
            collected.sort(key=lambda c: float(c["score"]), reverse=True)
            kept: List[Dict[str, Any]] = []
            for cand in collected:
                cx_p, cy_p = cand["xy"]
                if any(((cx_p - kx) ** 2 + (cy_p - ky) ** 2) < dedup_r2 for kx, ky in (k["xy"] for k in kept)):
                    continue
                kept.append(cand)
            return kept

        # 1) Ally Green (coarse S>=60, V>=60 catches even 1-5% HP slivers after 0.5x area downscale)
        green_lo = np.array([40, 95, 95], dtype=np.uint8)
        green_hi = np.array([82, 255, 255], dtype=np.uint8)
        coarse_green = cv2.inRange(
            hsv_s,
            np.array([38, 60, 60], dtype=np.uint8),
            np.array([84, 255, 255], dtype=np.uint8),
        )
        ally_cands = _verify_from_coarse(
            coarse_green,
            lambda chsv: cv2.inRange(chsv, green_lo, green_hi),
            is_ally=True,
        )

        # 1b) UE 5.7 Steel-Blue Local Tactician fallback (H=105, S=155, V=200; anchored by dark level-badge box)
        if not ally_cands:
            sb_lo = np.array([100, 125, 145], dtype=np.uint8)
            sb_hi = np.array([109, 178, 250], dtype=np.uint8)
            coarse_sb = cv2.inRange(
                hsv_s,
                np.array([98, 95, 115], dtype=np.uint8),
                np.array([111, 192, 255], dtype=np.uint8),
            )
            ally_cands = _verify_from_coarse(
                coarse_sb,
                lambda chsv: cv2.inRange(chsv, sb_lo, sb_hi),
                is_ally=True,
                ue5_badge_only=True,
            )

        # Optional Colorblind Yellow fallback
        if colorblind_fallback and not ally_cands:
            yellow_lo = np.array([18, 130, 160], dtype=np.uint8)
            yellow_hi = np.array([36, 255, 255], dtype=np.uint8)
            coarse_yellow = cv2.inRange(
                hsv_s,
                np.array([16, 85, 110], dtype=np.uint8),
                np.array([38, 255, 255], dtype=np.uint8),
            )
            ally_cands = _verify_from_coarse(
                coarse_yellow,
                lambda chsv: cv2.inRange(chsv, yellow_lo, yellow_hi),
                is_ally=True,
            )

        # 2a) Enemy Red (legacy & synthetic Carousel test)
        red_lo1, red_hi1 = np.array([0, 130, 100], dtype=np.uint8), np.array([8, 255, 255], dtype=np.uint8)
        red_lo2, red_hi2 = np.array([172, 130, 100], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8)
        coarse_r1 = cv2.inRange(hsv_s, np.array([0, 80, 65], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
        coarse_r2 = cv2.inRange(hsv_s, np.array([170, 80, 65], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        coarse_red = cv2.bitwise_or(coarse_r1, coarse_r2)
        enemy_cands = _verify_from_coarse(
            coarse_red,
            lambda chsv: cv2.bitwise_or(cv2.inRange(chsv, red_lo1, red_hi1), cv2.inRange(chsv, red_lo2, red_hi2)),
            is_ally=False,
        )

        # 2b) UE 5.7 Player-Colored Enemy Tactician bars (purple, orange/gold, cyan/royal-blue — anchored by dark level-badge)
        ue5_enemy_bands = (
            (np.array([124, 110, 100], dtype=np.uint8), np.array([169, 255, 255], dtype=np.uint8),
             np.array([125, 130, 120], dtype=np.uint8), np.array([168, 255, 255], dtype=np.uint8)),
            (np.array([9, 115, 105], dtype=np.uint8), np.array([28, 255, 255], dtype=np.uint8),
             np.array([10, 145, 130], dtype=np.uint8), np.array([26, 255, 255], dtype=np.uint8)),
            (np.array([109, 110, 110], dtype=np.uint8), np.array([125, 255, 255], dtype=np.uint8),
             np.array([110, 135, 130], dtype=np.uint8), np.array([124, 255, 255], dtype=np.uint8)),
            (np.array([83, 110, 110], dtype=np.uint8), np.array([99, 255, 255], dtype=np.uint8),
             np.array([84, 135, 130], dtype=np.uint8), np.array([99, 255, 255], dtype=np.uint8)),
        )
        for c_lo, c_hi, f_lo, f_hi in ue5_enemy_bands:
            c_mask = cv2.inRange(hsv_s, c_lo, c_hi)
            found_ue5 = _verify_from_coarse(
                c_mask,
                lambda chsv, lo=f_lo, hi=f_hi: cv2.inRange(chsv, lo, hi),
                is_ally=False,
                ue5_badge_only=True,
            )
            for cand in found_ue5:
                cx_p, cy_p = cand["xy"]
                if any(((cx_p - ax) ** 2 + (cy_p - ay) ** 2) < dedup_r2 for ax, ay in (a["xy"] for a in ally_cands)):
                    continue
                if any(((cx_p - ex) ** 2 + (cy_p - ey) ** 2) < dedup_r2 for ex, ey in (e["xy"] for e in enemy_cands)):
                    continue
                enemy_cands.append(cand)

        return {
            "ally_candidates": ally_cands,
            "ally_xy": ally_cands[0]["xy"] if ally_cands else None,
            "enemies_xy": [e["xy"] for e in enemy_cands],
        }

    @staticmethod
    def detect_tactician_bar(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> Optional[Tuple[int, int]]:
        """Detect UE 5.7 thick green Tactician HP bar (any HP 15%..100%) and return foot center (bx, by + 58*scale)."""
        bars = BoardVisionScanner.detect_tactician_bars(img_bgr, origin_x, origin_y, scale)
        if not bars:
            return None
        bx, by, _bw, _bh = bars[0]
        return (int(bx), int(round(by + 58.0 * scale)))

    @staticmethod
    def detect_red_hp_bars(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> List[Tuple[int, int, int, int]]:
        """Detect enemy red HP bars (<2ms) with tick bridging, fill, aspect & strict top+bottom dark border validation."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 140, 120], dtype=np.uint8), np.array([8, 255, 255], dtype=np.uint8))
        m2 = cv2.inRange(hsv, np.array([172, 140, 120], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        mask = cv2.bitwise_or(m1, m2)
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, int(7 * scale)), 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars: List[Tuple[int, int, int, int]] = []
        v_chan = hsv[:, :, 2]
        ih, iw = img_bgr.shape[:2]
        min_w = max(16, int(20 * scale))
        max_w = int(130 * scale)
        max_h = max(4, int(round(7.5 * scale)))

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_w <= w <= max_w) or h < 2 or h > max_h:
                continue
            if w / max(1, h) < 2.2:
                continue
            fill = cv2.contourArea(cnt) / max(1.0, float(w * h))
            if fill < 0.55:
                continue
            top_y = max(0, y - 2)
            bot_y = min(ih - 1, y + h + 1)
            top_dark = float(v_chan[top_y, x : x + w].mean()) < 105.0
            bot_dark = float(v_chan[bot_y, x : x + w].mean()) < 105.0
            if not (top_dark and bot_dark):
                continue
            bars.append((origin_x + x + w // 2, origin_y + y + h // 2, w, h))
        return bars

    @staticmethod
    def count_items_under_bar(
        img_bgr: np.ndarray,
        bar_cx_rel: int,
        bar_cy_rel: int,
        scale: float = 1.0,
    ) -> int:
        """Count equipped item icons (0..3) directly BELOW a unit's green HP + mana bar in UE 5.7 (<0.2ms)."""
        if img_bgr is None or img_bgr.size == 0:
            return 0
        ih, iw = img_bgr.shape[:2]
        s = max(0.35, float(scale or 1.0))
        # UE 5.7 renders equipped item squares directly BELOW the HP + mana bar:
        # mana bar spans bar_cy + 3.5*s .. +8.0*s; item icons render at bar_cy + 8.5*s .. +31.0*s,
        # left-aligned from bar_cx - 44*s to bar_cx + 38*s (each square ~26*s wide with crisp dark perimeter).
        y0 = max(0, int(round(bar_cy_rel + 8.5 * s)))
        y1 = min(ih, int(round(bar_cy_rel + 31.0 * s)))
        x0 = max(0, int(round(bar_cx_rel - 44.0 * s)))
        x1 = min(iw, int(round(bar_cx_rel + 38.0 * s)))
        sh = y1 - y0
        sw = x1 - x0
        if sh < max(6, int(round(8.0 * s))) or sw < max(12, int(round(16.0 * s))):
            return 0
        strip = img_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        v_ch = hsv[:, :, 2]

        box_w = max(10, min(sw, int(round(26.0 * s))))
        border = max(1, int(round(2.0 * s)))
        if box_w <= 2 * border + 2 or sh <= 2 * border + 2:
            return 0

        candidates: List[Tuple[float, int]] = []
        for cx in range(0, sw - box_w + 1):
            box_bgr = strip[:, cx : cx + box_w]
            box_v = v_ch[:, cx : cx + box_w]
            inner_bgr = box_bgr[border : sh - border, border : box_w - border]
            inner_v = box_v[border : sh - border, border : box_w - border]
            if inner_bgr.size == 0:
                continue
            inner_std = float(inner_bgr.std())
            if inner_std < 32.0:
                continue
            if float(np.percentile(inner_v, 85)) < 115.0:
                continue
            top_dark = float((box_v[:border, :] < 68).mean())
            left_dark = float((box_v[:, :border] < 68).mean())
            right_dark = float((box_v[:, box_w - border :] < 68).mean())
            if top_dark < 0.30 or left_dark < 0.42 or right_dark < 0.35:
                continue
            # Crisp 1-2px dark vertical UI frame separates true item boxes from dark champion armor/shoulders
            l_crisp = float((box_v[:, :border].min(axis=1) < 55).mean())
            r_crisp = float((box_v[:, box_w - border :].min(axis=1) < 55).mean())
            if max(l_crisp, r_crisp) < 0.65 or min(l_crisp, r_crisp) < 0.30:
                continue
            rim_score = 0.35 * top_dark + 0.35 * left_dark + 0.30 * right_dark
            candidates.append((inner_std * (0.4 + rim_score), cx))

        if not candidates:
            return 0
        candidates.sort(key=lambda t: t[0], reverse=True)
        nms_dx = max(10, int(round(20.0 * s)))
        kept_x: List[int] = []
        for _score, cx in candidates:
            if any(abs(cx - kx) < nms_dx for kx in kept_x):
                continue
            kept_x.append(cx)
            if len(kept_x) >= 3:
                break
        return min(3, len(kept_x))

    @staticmethod
    def map_bars_to_hexes_with_bars(
        bars: List[Tuple[int, int, int, int]],
        board_hexes: Dict[Tuple[int, int], Tuple[int, int]],
        scale: float = 1.0,
        item_counts: Optional[Any] = None,
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int, int, int]]]:
        """Map ally HP bars to occupied (row, col) hexes via global 1-to-1 matching with item-aware Y offset & X parallax."""
        if not bars or not board_hexes:
            return []
        board_cx = sum(hx for hx, _ in board_hexes.values()) / max(1, len(board_hexes))
        max_dist = 78.0 * scale
        pairs: List[Tuple[float, int, Tuple[int, int]]] = []
        for b_idx, bar in enumerate(bars):
            bx, by = bar[0], bar[1]
            n_items: Optional[int] = None
            if item_counts is not None:
                if isinstance(item_counts, dict):
                    if b_idx in item_counts and item_counts[b_idx] is not None:
                        n_items = int(item_counts[b_idx])
                    elif bar in item_counts and item_counts[bar] is not None:
                        n_items = int(item_counts[bar])
                    elif (bx, by) in item_counts and item_counts[(bx, by)] is not None:
                        n_items = int(item_counts[(bx, by)])
                elif b_idx < len(item_counts) and item_counts[b_idx] is not None:
                    n_items = int(item_counts[b_idx])
            if n_items is None:
                y_foot_offset = 86.0 * scale
            elif n_items >= 1:
                y_foot_offset = 102.0 * scale
            else:
                y_foot_offset = 80.0 * scale
            foot_x = bx - 0.032 * (bx - board_cx)
            foot_y = by + y_foot_offset
            for rc, (hx, hy) in board_hexes.items():
                d = math.hypot(foot_x - hx, foot_y - hy)
                if d < max_dist:
                    pairs.append((d, b_idx, rc))
        pairs.sort(key=lambda t: t[0])
        used_bars: set[int] = set()
        used_hexes: set[Tuple[int, int]] = set()
        matched: List[Tuple[Tuple[int, int], Tuple[int, int, int, int]]] = []
        for _d, b_idx, rc in pairs:
            if b_idx in used_bars or rc in used_hexes:
                continue
            used_bars.add(b_idx)
            used_hexes.add(rc)
            matched.append((rc, bars[b_idx]))
        return matched

    @staticmethod
    def map_bars_to_hexes(
        bars: List[Tuple[int, int, int, int]],
        board_hexes: Dict[Tuple[int, int], Tuple[int, int]],
        scale: float = 1.0,
        item_counts: Optional[Any] = None,
    ) -> List[Tuple[int, int]]:
        """Map detected ally HP bars to occupied (row, col) board hexes via global ascending-distance 1-to-1 matching."""
        matched = BoardVisionScanner.map_bars_to_hexes_with_bars(
            bars, board_hexes, scale=scale, item_counts=item_counts
        )
        return [rc for rc, _ in matched]

    @staticmethod
    def map_bars_to_bench(
        bars: List[Tuple[int, int, int, int]],
        bench_slots: List[Tuple[int, int]],
        scale: float = 1.0,
    ) -> List[int]:
        """Map detected ally green HP bars to bench slot indices (0..8) via global 1-to-1 matching + vertical filter."""
        max_dx = 62.0 * scale
        max_dy = 48.0 * scale
        y_foot_offset = 74.0 * scale
        pairs: List[Tuple[float, int, int]] = []
        for b_idx, (bx, by, _bw, _bh) in enumerate(bars):
            foot_y = by + y_foot_offset
            for idx, (sx, sy) in enumerate(bench_slots):
                dx = abs(bx - sx)
                dy = abs(foot_y - sy)
                if dx < max_dx and dy <= max_dy:
                    pairs.append((math.hypot(dx, dy * 0.5), b_idx, idx))
        pairs.sort(key=lambda t: t[0])
        used_bars: set[int] = set()
        used_slots: set[int] = set()
        for _d, b_idx, idx in pairs:
            if b_idx in used_bars or idx in used_slots:
                continue
            used_bars.add(b_idx)
            used_slots.add(idx)
        return sorted(used_slots)

    @staticmethod
    def compute_carry_side(hex_item_counts: Dict[Tuple[int, int], int]) -> Tuple[str, Optional[Tuple[int, int]], int]:
        """Determine dominant carry side ('left' | 'right' | 'center') prioritizing 2-3 item carries."""
        if not hex_item_counts:
            return "center", None, 0
        left_w = 0.0
        right_w = 0.0
        best_hex: Optional[Tuple[int, int]] = None
        best_items = -1
        best_score = -1.0
        for (r, c), items in hex_item_counts.items():
            item_w = {3: 12.0, 2: 6.5, 1: 2.2}.get(items, 0.6)
            row_mul = 2.2 if r >= 2 else 1.0
            score = item_w * row_mul
            if score > best_score:
                best_score = score
                best_hex = (r, c)
                best_items = items
            if c <= 2:
                left_w += score
            elif c >= 4:
                right_w += score
        if left_w > right_w * 1.25:
            return "left", best_hex, max(0, best_items)
        if right_w > left_w * 1.25:
            return "right", best_hex, max(0, best_items)
        return "center", best_hex, max(0, best_items)

    @staticmethod
    def detect_tactician_bars(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> List[Tuple[int, int, int, int]]:
        """Detect thick green OR UE 5.7 steel-blue Tactician (Little Legend) HP bars at ANY HP (15%..100%) vs thin champion bars."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        s = max(0.3, float(scale or 1.0))
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h_chan = hsv[:, :, 0]
        s_chan = hsv[:, :, 1]
        v_chan = hsv[:, :, 2]
        ih, iw = img_bgr.shape[:2]

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(7 * s)), 1))
        min_w = max(12, int(18 * s))
        max_w = max(min_w + 1, int(152 * s))
        min_h = 8.5 * s
        max_h = 24.0 * s
        pad_y = max(1, int(round(2.0 * s)))
        min_dark_ext = max(6, int(round(14.0 * s)))

        scored: List[Tuple[float, Tuple[int, int, int, int]]] = []

        # Pass 1: Legacy / synthetic thick green Tactician HP bar
        green_mask = cv2.inRange(hsv, np.array([38, 105, 105], np.uint8), np.array([84, 255, 255], np.uint8))
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, k_close)
        cnts_g, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_g:
            x, y, w, h = cv2.boundingRect(c)
            if not (min_w <= w <= max_w and min_h <= float(h) <= max_h):
                continue
            if (w / max(1.0, float(h))) < 1.3:
                continue
            fill = cv2.contourArea(c) / max(1.0, float(w * h))
            if fill < 0.45:
                continue
            col_h = float(np.median(green_mask[y : y + h, x : x + w].sum(axis=0) / 255.0))
            if col_h < 8.0 * s:
                continue

            # Dark top/bottom border check around the green bar
            top_ok = True if y < pad_y else (float(v_chan[max(0, y - pad_y), x : x + w].mean()) < 110.0)
            bot_ok = True if (y + h + 1 >= ih) else (float(v_chan[min(ih - 1, y + h + max(1, pad_y // 2)), x : x + w].mean()) < 110.0)
            if not (top_ok and bot_ok):
                continue

            eff_w = w
            if float(w) < 68.0 * s:
                # Damaged Tactician: verify dark empty HP container continues immediately to the right
                rx0 = min(iw, x + w)
                rx1 = min(iw, x + int(round(118.0 * s)))
                ry0 = max(0, y + h // 4)
                ry1 = min(ih, max(ry0 + 1, y + h - h // 4))
                dark_run = 0
                if rx1 - rx0 >= min_dark_ext and ry1 > ry0:
                    right_v = v_chan[ry0:ry1, rx0:rx1].mean(axis=0)
                    start_idx = 0
                    while start_idx < min(2, right_v.size) and right_v[start_idx] >= 75.0:
                        start_idx += 1
                    gap = 0
                    for val_c in right_v[start_idx:].tolist():
                        if val_c < 75.0:
                            dark_run += 1
                            gap = 0
                        else:
                            gap += 1
                            if gap > 2:
                                break
                if dark_run < min_dark_ext:
                    continue
                eff_w = min(int(round(108.0 * s)), w + dark_run)

            bar_cx = origin_x + x + eff_w // 2
            bar_cy = origin_y + y + h // 2
            score = fill * float(eff_w * h)
            scored.append((score, (int(bar_cx), int(bar_cy), int(eff_w), int(h))))

        # Pass 2: UE 5.7 steel-blue local Tactician HP bar (H~105, S~155, V~182..230, h~12.6*s, w~94..104*s)
        # Strictly anchored by flat color uniformity + dark top/bottom borders + dark square level-badge on left!
        sb_mask = cv2.inRange(hsv, np.array([98, 118, 145], np.uint8), np.array([112, 205, 250], np.uint8))
        sb_mask = cv2.morphologyEx(sb_mask, cv2.MORPH_CLOSE, k_close)
        cnts_sb, _ = cv2.findContours(sb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_sb:
            x, y, w, h = cv2.boundingRect(c)
            if not (min_w <= w <= max_w and min_h <= float(h) <= max_h):
                continue
            if (w / max(1.0, float(h))) < 1.3:
                continue
            fill = cv2.contourArea(c) / max(1.0, float(w * h))
            if fill < 0.58:
                continue
            col_h = float(np.median(sb_mask[y : y + h, x : x + w].sum(axis=0) / 255.0))
            if col_h < 8.5 * s:
                continue
            # Flat uniform bar fill (real UE 5.7 steel-blue bar has std(H)~0.0, std(S)~1.0)
            if float(h_chan[y : y + h, x : x + w].std()) > 5.5 or float(s_chan[y : y + h, x : x + w].std()) > 24.0:
                continue
            # Crisp dark border above AND below (measured topV=25, botV=41)
            if y < pad_y or (y + h + 1) >= ih:
                continue
            top_v = float(v_chan[max(0, y - max(2, pad_y)) : y, x : x + w].mean(axis=1).min())
            bot_v = float(v_chan[y + h : min(ih, y + h + max(2, pad_y)), x : x + w].mean(axis=1).min())
            if top_v >= 82.0 or bot_v >= 82.0:
                continue

            # Mandatory dark square level-badge immediately on the left edge (rejects orbs, splashes & blue armor)
            lx0 = max(0, x - int(round(28.0 * s)))
            lx1 = max(0, x - max(1, int(round(2.0 * s))))
            ly0 = max(0, y - int(round(4.0 * s)))
            ly1 = min(ih, y + h + int(round(4.0 * s)))
            if (lx1 - lx0) < max(6, int(round(9.0 * s))) or (ly1 - ly0) < max(6, int(round(9.0 * s))):
                continue
            lb_v = v_chan[ly0:ly1, lx0:lx1]
            lb_s = s_chan[ly0:ly1, lx0:lx1]
            lb_dark = float((lb_v < 78).mean())
            lb_bright = float(((lb_v >= 135) & (lb_s <= 95)).mean())
            if lb_dark < 0.42 or lb_bright < 0.025:
                continue

            eff_w = w
            if float(w) < 74.0 * s:
                rx0 = min(iw, x + w)
                rx1 = min(iw, x + int(round(120.0 * s)))
                ry0 = max(0, y + h // 4)
                ry1 = min(ih, max(ry0 + 1, y + h - h // 4))
                dark_run = 0
                if rx1 - rx0 >= min_dark_ext and ry1 > ry0:
                    right_v = v_chan[ry0:ry1, rx0:rx1].mean(axis=0)
                    start_idx = 0
                    while start_idx < min(2, right_v.size) and right_v[start_idx] >= 75.0:
                        start_idx += 1
                    gap = 0
                    for val_c in right_v[start_idx:].tolist():
                        if val_c < 75.0:
                            dark_run += 1
                            gap = 0
                        else:
                            gap += 1
                            if gap > 2:
                                break
                if dark_run < min_dark_ext:
                    continue
                eff_w = min(int(round(108.0 * s)), w + dark_run)
            if float(eff_w) < 72.0 * s:
                continue

            bar_cx = origin_x + x + eff_w // 2
            bar_cy = origin_y + y + h // 2
            score = (fill + 0.35) * float(eff_w * h)
            scored.append((score, (int(bar_cx), int(bar_cy), int(eff_w), int(h))))

        # Pass 3: Low-HP (<=30 HP) Amber-Orange (H=8..26, S>=80, V>=120) & Olive-Yellow / Gold-skin (H=24..38, S>=75, V>=115)
        # Strictly gated by flat uniformity + dark top/bottom borders + mandatory dark square left level-badge + bright digit!
        k_close_sm = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        warm_bar_specs = (
            (np.array([8, 140, 140], np.uint8), np.array([19, 255, 255], np.uint8)),
            (np.array([23, 135, 145], np.uint8), np.array([38, 255, 255], np.uint8)),
            (np.array([8, 80, 120], np.uint8), np.array([26, 255, 255], np.uint8)),
            (np.array([24, 75, 115], np.uint8), np.array([38, 255, 255], np.uint8)),
        )
        for w_lo, w_hi in warm_bar_specs:
            wb_mask = cv2.inRange(hsv, w_lo, w_hi)
            wb_mask = cv2.morphologyEx(wb_mask, cv2.MORPH_CLOSE, k_close_sm)
            # Zero dark border pixels so 2px dark bar borders never bridge into H=20..22 warm sandy arena dirt
            wb_mask[v_chan < 85] = 0
            cnts_wb, _ = cv2.findContours(wb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts_wb:
                x, y, w, h = cv2.boundingRect(c)
                if not (min_w <= w <= max_w and min_h <= float(h) <= max_h):
                    continue
                if (w / max(1.0, float(h))) < 1.3:
                    continue
                fill = cv2.contourArea(c) / max(1.0, float(w * h))
                if fill < 0.58:
                    continue
                col_h = float(np.median(wb_mask[y : y + h, x : x + w].sum(axis=0) / 255.0))
                if col_h < 8.5 * s:
                    continue
                if float(h_chan[y : y + h, x : x + w].std()) > 5.5 or float(s_chan[y : y + h, x : x + w].std()) > 26.0:
                    continue
                if y < pad_y or (y + h + 1) >= ih:
                    continue
                top_v = float(v_chan[max(0, y - max(2, pad_y)) : y, x : x + w].mean(axis=1).min())
                bot_v = float(v_chan[y + h : min(ih, y + h + max(2, pad_y)), x : x + w].mean(axis=1).min())
                if top_v >= 82.0 or bot_v >= 82.0:
                    continue

                # Mandatory dark square level-badge immediately on the left edge + bright level digit
                lx0 = max(0, x - int(round(28.0 * s)))
                lx1 = max(0, x - max(1, int(round(2.0 * s))))
                ly0 = max(0, y - int(round(4.0 * s)))
                ly1 = min(ih, y + h + int(round(4.0 * s)))
                if (lx1 - lx0) < max(6, int(round(9.0 * s))) or (ly1 - ly0) < max(6, int(round(9.0 * s))):
                    continue
                lb_v = v_chan[ly0:ly1, lx0:lx1]
                lb_s = s_chan[ly0:ly1, lx0:lx1]
                lb_dark = float((lb_v < 78).mean())
                lb_bright = float(((lb_v >= 135) & (lb_s <= 95)).mean())
                if lb_dark < 0.42 or lb_bright < 0.025:
                    continue

                eff_w = w
                if float(w) < 74.0 * s:
                    rx0 = min(iw, x + w)
                    rx1 = min(iw, x + int(round(120.0 * s)))
                    ry0 = max(0, y + h // 4)
                    ry1 = min(ih, max(ry0 + 1, y + h - h // 4))
                    dark_run = 0
                    if rx1 - rx0 >= min_dark_ext and ry1 > ry0:
                        right_v = v_chan[ry0:ry1, rx0:rx1].mean(axis=0)
                        start_idx = 0
                        while start_idx < min(2, right_v.size) and right_v[start_idx] >= 75.0:
                            start_idx += 1
                        gap = 0
                        for val_c in right_v[start_idx:].tolist():
                            if val_c < 75.0:
                                dark_run += 1
                                gap = 0
                            else:
                                gap += 1
                                if gap > 2:
                                    break
                    if dark_run < min_dark_ext:
                        continue
                    eff_w = min(int(round(108.0 * s)), w + dark_run)
                if float(eff_w) < 72.0 * s:
                    continue

                bar_cx = origin_x + x + eff_w // 2
                bar_cy = origin_y + y + h // 2
                score = (fill + 0.35) * float(eff_w * h)
                scored.append((score, (int(bar_cx), int(bar_cy), int(eff_w), int(h))))

        scored.sort(key=lambda t: t[0], reverse=True)
        # Deduplicate overlapping detections within 28*s
        dedup_r2 = (28.0 * s) ** 2
        kept: List[Tuple[int, int, int, int]] = []
        for _, bar in scored:
            if any(((bar[0] - kx) ** 2 + (bar[1] - ky) ** 2) < dedup_r2 for kx, ky, _, _ in kept):
                continue
            kept.append(bar)
        return kept

    @staticmethod
    def detect_tactician_position(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> Optional[Tuple[int, int]]:
        """Return estimated Little Legend body/foot screen position (tx, ty) on the home arena."""
        bars = BoardVisionScanner.detect_tactician_bars(img_bgr, origin_x, origin_y, scale)
        if not bars:
            return None
        bx, by, _bw, _bh = bars[0]
        return (int(bx), int(round(by + 58.0 * scale)))

    @staticmethod
    def order_orbs_nearest_neighbor(
        orbs: Sequence[Sequence[Any]],
        start_xy: Optional[Tuple[int, int]] = None,
        max_orbs: int = 8,
    ) -> List[Tuple[int, int, str]]:
        """Order detected loot orbs along a greedy nearest-neighbor tour from Tactician start_xy."""
        remaining: List[Tuple[int, int, str]] = []
        for item in (orbs or []):
            if len(item) >= 3:
                remaining.append((int(item[0]), int(item[1]), str(item[2] or "blue")))
            elif len(item) >= 2:
                remaining.append((int(item[0]), int(item[1]), "blue"))
        if len(remaining) <= 1:
            return remaining[:max_orbs]

        tier_bonus = {"prismatic": 36.0, "blue": 18.0, "gold": 12.0, "silver": 0.0}
        if start_xy is not None:
            cur_x, cur_y = float(start_xy[0]), float(start_xy[1])
        else:
            # Start from highest-tier leftmost orb when Tactician position is unknown
            tier_rank = {"prismatic": 4, "blue": 3, "gold": 2, "silver": 1}
            first = max(remaining, key=lambda o: (tier_rank.get(o[2], 0), -o[0]))
            cur_x, cur_y = float(first[0]), float(first[1])

        ordered: List[Tuple[int, int, str]] = []
        while remaining and len(ordered) < max_orbs:
            best_idx = min(
                range(len(remaining)),
                key=lambda idx: math.hypot(remaining[idx][0] - cur_x, remaining[idx][1] - cur_y)
                - tier_bonus.get(remaining[idx][2], 0.0),
            )
            chosen = remaining.pop(best_idx)
            ordered.append(chosen)
            cur_x, cur_y = float(chosen[0]), float(chosen[1])
        return ordered

    @staticmethod
    def detect_loot_orbs(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
        exclude_bars: Optional[Sequence[Sequence[int]]] = None,
        arena_cx: Optional[float] = None,
        arena_top: Optional[int] = None,
        tactician_bars: Optional[Sequence[Sequence[int]]] = None,
        tactician_xy_fallback: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[int, int, str]]:
        """Detect Prismatic/Gold/Blue/Silver loot orbs & floor gold coins (<4ms) with interior luminescence & smart bar gates."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        ih, iw = img_bgr.shape[:2]
        sc = max(0.35, float(scale or 1.0))
        is_full_arena = (iw >= int(900 * sc) and ih >= int(450 * sc))
        cx_arena = float(arena_cx) if arena_cx is not None else (origin_x + iw / 2.0)
        if arena_top is not None:
            top_win = int(arena_top)
        elif is_full_arena:
            # Infer top of TFT client window from full window (y_ref=0), orb_scan_rect (y_ref=95), or board_scan_rect (y_ref=150)
            if ih >= int(900 * sc):
                y_ref_guess = 0.0
            elif ih >= int(600 * sc):
                y_ref_guess = 95.0
            else:
                y_ref_guess = 150.0
            top_win = int(round(origin_y - y_ref_guess * sc))
        else:
            top_win = origin_y

        tbars = (
            list(tactician_bars)
            if tactician_bars is not None
            else BoardVisionScanner.detect_tactician_bars(img_bgr, origin_x, origin_y, sc)
        )
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        k5_sz = max(5, int(round(5.0 * sc)) | 1)
        k3_sz = max(3, int(round(3.0 * sc)) | 1)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5_sz, k5_sz))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k3_sz, k3_sz))
        orb_specs = [
            # (tier, hsv_lo, hsv_hi, min_area_1080, max_area_1080, min_dim_1080, max_dx_1080, morph_kernel)
            ("prismatic", np.array([134, 105, 185], np.uint8), np.array([172, 255, 255], np.uint8), 420.0, 4800.0, 32.0, 540.0, k5),
            ("blue",      np.array([88, 100, 135], np.uint8),  np.array([130, 255, 255], np.uint8), 420.0, 4800.0, 28.0, 540.0, k5),
            ("gold",      np.array([17, 165, 190], np.uint8),  np.array([34, 255, 255], np.uint8),  165.0, 4800.0, 13.0, 452.0, k3),
            ("silver",    np.array([0, 0, 195], np.uint8),     np.array([180, 58, 255], np.uint8),  260.0, 4800.0, 26.0, 540.0, k5),
        ]
        raw: List[Tuple[float, int, int, str]] = []
        max_dim = 116.0 * sc
        max_dim_giant = 152.0 * sc

        for color_name, lo, hi, min_a_base, max_a_base, min_dim_base, max_dx_base, mk in orb_specs:
            min_area = min_a_base * (sc ** 2)
            max_area = max_a_base * (sc ** 2)
            max_area_eff = 16000.0 * (sc ** 2) if color_name in ("gold", "prismatic") else max_area
            min_dim = min_dim_base * sc
            eff_max_dim = max_dim_giant if color_name in ("gold", "prismatic") else max_dim
            raw_mask = cv2.inRange(hsv, lo, hi)
            mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, mk)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if not (min_area <= area <= max_area_eff):
                    continue
                x, y, w, h = cv2.boundingRect(c)
                if w > eff_max_dim or h > eff_max_dim or w < min_dim or h < min_dim:
                    continue
                cx_rel = x + w // 2
                cy_rel = y + h // 2
                sx = origin_x + cx_rel
                sy = origin_y + cy_rel

                if is_full_arena:
                    dx_norm = (sx - cx_arena) / sc
                    yr_norm = (sy - top_win) / sc
                    # Reject off-arena sides and bench sprite strip (yr_norm > 696 excludes bench hair/tooltips while keeping Row 3 & Wolves)
                    if abs(dx_norm) > max_dx_base or yr_norm > 696.0:
                        continue
                    # Exclude 4 non-playable stone corner pillars/pedestals & left encounter/augment totem pillar base
                    if (
                        (dx_norm < -395.0 and yr_norm < 208.0)
                        or (dx_norm > 310.0 and yr_norm < 228.0)
                        or (dx_norm < -450.0 and yr_norm > 565.0)
                        or (dx_norm > 455.0 and yr_norm > 620.0)
                        or (-495.0 <= dx_norm <= -425.0 and 220.0 <= yr_norm <= 415.0)
                    ):
                        continue

                # Exclude own Tactician body & floating shadow under thick green Tactician HP bar (or fallback XY)
                if tbars:
                    if any(
                        abs(sx - tbx) <= 58.0 * sc and -14.0 * sc <= (sy - tby) <= 130.0 * sc
                        for tbx, tby, *_rest in tbars
                    ):
                        continue
                elif tactician_xy_fallback is not None:
                    tx_f, ty_f = tactician_xy_fallback
                    if abs(sx - tx_f) <= 58.0 * sc and abs(sy - ty_f) <= 68.0 * sc:
                        continue

                aspect = w / max(1.0, float(h))
                if not (0.70 <= aspect <= 1.42):
                    continue
                perim = max(1.0, cv2.arcLength(c, True))
                circ = (4.0 * math.pi * area) / (perim * perim)
                if color_name in ("blue", "prismatic") and circ < 0.62:
                    continue
                hull = cv2.convexHull(c)
                hull_area = max(1.0, cv2.contourArea(hull))
                hull_perim = max(1.0, cv2.arcLength(hull, True))
                hull_circ = (4.0 * math.pi * hull_area) / (hull_perim * hull_perim)
                hull_fill = hull_area / max(1.0, float(w * h))
                solidity = area / hull_area
                # Giant Stage 5-7 / 6-1 Boss Gold/Prismatic orbs (>4800*sc^2 up to 16000*sc^2) must be well-formed round spheres
                if (area > max_area or w > max_dim or h > max_dim) and not (circ >= 0.65 and solidity >= 0.78):
                    continue
                if hull_circ < 0.66 or hull_fill < 0.50:
                    continue

                box_v = hsv[y : y + h, x : x + w, 2]
                if box_v.size == 0 or int(box_v.max()) < 228:
                    continue

                # True pre-morphology interior luminous density + center 30%-radius disk density
                c_mask_box = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(c_mask_box, [c], -1, 255, -1, offset=(-x, -y))
                c_bool = c_mask_box > 0
                c_px = int(np.count_nonzero(c_bool))
                if c_px <= 0:
                    continue
                v_in = box_v[c_bool]
                v_in_mean = float(v_in.mean())
                raw_box = raw_mask[y : y + h, x : x + w]
                raw_fill = float(np.count_nonzero(raw_box[c_bool] > 0)) / float(c_px)
                lum_box = (raw_box > 0) | (box_v >= 205)
                lum_fill = float(np.count_nonzero(lum_box[c_bool])) / float(c_px)
                yy_d, xx_d = np.ogrid[:h, :w]
                disk_r = max(1.5, 0.15 * min(w, h))
                disk_mask = ((xx_d - (w - 1) * 0.5) ** 2 + (yy_d - (h - 1) * 0.5) ** 2) <= (disk_r * disk_r)
                disk_lum = float(lum_box[disk_mask].mean()) if np.any(disk_mask) else lum_fill

                if color_name == "gold":
                    if raw_fill < 0.50 or v_in_mean < 185.0 or solidity < 0.52:
                        continue
                    # Reject flat warm sand/floor tiles via local brightness contrast against immediate surrounding ring
                    pad = max(5, int(round(8.0 * sc)))
                    x0, y0 = max(0, x - pad), max(0, y - pad)
                    x1, y1 = min(iw, x + w + pad), min(ih, y + h + pad)
                    outer_v = hsv[y0:y1, x0:x1, 2]
                    ring_cnt = outer_v.size - box_v.size
                    if ring_cnt > 0:
                        ring_mean = (float(outer_v.sum()) - float(box_v.sum())) / ring_cnt
                        if float(np.percentile(box_v, 85)) - ring_mean < 22.0:
                            continue
                elif color_name == "silver":
                    # Silver orb is a bright white circular halo ring enclosing a low-saturation gray sphere with a '?' mark;
                    # enforce geometric circularity/solidity/fill & local-surround brightness contrast to block armor/floor FPs.
                    if (
                        circ < 0.62
                        or solidity < 0.72
                        or hull_fill < 0.60
                        or raw_fill < 0.22
                        or v_in_mean < 125.0
                    ):
                        continue
                    roi_hsv = hsv[
                        max(0, y + int(h * 0.2)) : min(ih, y + int(h * 0.8)),
                        max(0, x + int(w * 0.2)) : min(iw, x + int(w * 0.8)),
                    ]
                    if roi_hsv.size == 0 or float(roi_hsv[:, :, 1].mean()) > 64.0 or float(roi_hsv[:, :, 2].mean()) < 88.0:
                        continue
                    pad = max(5, int(round(8.0 * sc)))
                    x0, y0 = max(0, x - pad), max(0, y - pad)
                    x1, y1 = min(iw, x + w + pad), min(ih, y + h + pad)
                    outer_v = hsv[y0:y1, x0:x1, 2]
                    ring_cnt = outer_v.size - box_v.size
                    if ring_cnt > 0:
                        ring_mean = (float(outer_v.sum()) - float(box_v.sum())) / ring_cnt
                        if float(np.percentile(box_v, 85)) - ring_mean < 28.0:
                            continue
                elif color_name == "prismatic":
                    if (
                        solidity < 0.60
                        or raw_fill < 0.45
                        or lum_fill < 0.62
                        or disk_lum < 0.50
                        or v_in_mean < 175.0
                    ):
                        continue
                else:
                    # Solid-interior anti-hollow-ring guards: rejects hollow portal rings (disk_lum==0) & hollow blue champs
                    # while reliably accepting solid UE 5.7 blue '?' orbs (disk_lum~0.67..0.72, v_in~213..216, raw_fill~0.82)
                    if (
                        solidity < 0.52
                        or raw_fill < 0.45
                        or lum_fill < 0.62
                        or disk_lum < 0.45
                        or v_in_mean < 150.0
                    ):
                        continue

                # Smart quality-gated unit exclusion: rejects star badges, blue champion outlines & bench sprites,
                # while still passing genuine dense glowing orbs & crisp round gold coins overlapping a board unit!
                if exclude_bars:
                    blocked = False
                    for bar in exclude_bars:
                        bdx = abs(sx - bar[0])
                        bdy = sy - bar[1]
                        if bdx <= 24.0 * sc and -26.0 * sc <= bdy <= 0.0 and area < 1500.0 * (sc ** 2):
                            blocked = True
                            break
                        is_bench_bar = is_full_arena and ((bar[1] - top_win) / sc >= 675.0)
                        if is_bench_bar and bdx <= 52.0 * sc and 0.0 < bdy <= 92.0 * sc:
                            blocked = True
                            break
                        if bdx <= 46.0 * sc and 0.0 < bdy <= 92.0 * sc:
                            if color_name in ("blue", "prismatic"):
                                if not (
                                    raw_fill >= 0.70
                                    and disk_lum >= 0.58
                                    and v_in_mean >= 195.0
                                    and solidity >= 0.78
                                ):
                                    blocked = True
                                    break
                            elif color_name == "gold":
                                if area < 550.0 * (sc ** 2):
                                    is_crisp_coin = (
                                        solidity >= 0.78
                                        and hull_circ >= 0.85
                                        and 0.78 <= aspect <= 1.28
                                        and raw_fill >= 0.75
                                        and disk_lum >= 0.85
                                    )
                                    if not is_crisp_coin:
                                        blocked = True
                                        break
                            elif color_name == "silver":
                                # Block bright white/silver armor/pauldrons on board units (Garen/Leona/Kayle)
                                blocked = True
                                break
                    if blocked:
                        continue

                raw.append((area, sx, sy, color_name))

        # Pass 2: Frosted-glass UE 5.7 Silver '?' Orb detector around compact white '?' glyph cores (100..950 * sc^2)
        # Verifies a circular low-saturation (median S <= 68) translucent disk (mean V in 118..195, r ~ 22..36*sc)
        # clearly distinct from green/brown arena background and strictly gated by unit HP-bar & pillar exclusions.
        glyph_raw = cv2.inRange(hsv, np.array([0, 0, 190], np.uint8), np.array([180, 58, 255], np.uint8))
        kg_sz = max(7, int(round(8.0 * sc)) | 1)
        k_glyph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg_sz, kg_sz))
        glyph_closed = cv2.morphologyEx(glyph_raw, cv2.MORPH_CLOSE, k_glyph)
        cnts_fs, _ = cv2.findContours(glyph_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_g_area = 100.0 * (sc ** 2)
        max_g_area = 950.0 * (sc ** 2)
        r_disk = 25.0 * sc
        r_ring_in = 31.0 * sc
        r_ring_out = 40.0 * sc
        r_patch = max(18, int(round(r_ring_out)))

        for cg in cnts_fs:
            g_area = cv2.contourArea(cg)
            if not (min_g_area <= g_area <= max_g_area):
                continue
            gx, gy, gw, gh = cv2.boundingRect(cg)
            if not (8.0 * sc <= gw <= 56.0 * sc and 10.0 * sc <= gh <= 58.0 * sc):
                continue
            if not (0.52 <= (gw / max(1.0, float(gh))) <= 1.65):
                continue
            raw_w_px = int(np.count_nonzero(glyph_raw[gy : gy + gh, gx : gx + gw]))
            if not (45.0 * (sc ** 2) <= raw_w_px <= 780.0 * (sc ** 2)):
                continue

            cx_rel = gx + gw // 2
            cy_rel = gy + gh // 2
            px0, py0 = max(0, cx_rel - r_patch), max(0, cy_rel - r_patch)
            px1, py1 = min(iw, cx_rel + r_patch + 1), min(ih, cy_rel + r_patch + 1)
            p_hsv = hsv[py0:py1, px0:px1]
            if p_hsv.size == 0:
                continue

            frosted_m = (((p_hsv[:, :, 1] <= 72) & (p_hsv[:, :, 2] >= 115)).astype(np.uint8)) * 255
            frosted_m = cv2.morphologyEx(frosted_m, cv2.MORPH_CLOSE, k3)
            rel_gx, rel_gy = cx_rel - px0, cy_rel - py0
            best_dc: Optional[Tuple[int, int, int, int]] = None
            best_da = 0.0
            cnts_dc, _ = cv2.findContours(frosted_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for dc in cnts_dc:
                da = cv2.contourArea(dc)
                if not (1050.0 * (sc ** 2) <= da <= 4600.0 * (sc ** 2)):
                    continue
                dx_b, dy_b, dw_b, dh_b = cv2.boundingRect(dc)
                if not (dx_b <= rel_gx <= dx_b + dw_b and dy_b <= rel_gy <= dy_b + dh_b):
                    continue
                if not (34.0 * sc <= dw_b <= 82.0 * sc and 34.0 * sc <= dh_b <= 82.0 * sc):
                    continue
                if not (0.72 <= (dw_b / max(1.0, float(dh_b))) <= 1.38):
                    continue
                d_per = max(1.0, cv2.arcLength(dc, True))
                d_circ = (4.0 * math.pi * da) / (d_per * d_per)
                d_sol = da / max(1.0, cv2.contourArea(cv2.convexHull(dc)))
                if d_circ >= 0.56 and d_sol >= 0.78 and da > best_da:
                    best_da = da
                    best_dc = (dx_b, dy_b, dw_b, dh_b)
            if best_dc is None:
                continue

            dx_b, dy_b, dw_b, dh_b = best_dc
            cx_rel = px0 + dx_b + dw_b // 2
            cy_rel = py0 + dy_b + dh_b // 2
            sx = origin_x + cx_rel
            sy = origin_y + cy_rel

            if is_full_arena:
                dx_norm = (sx - cx_arena) / sc
                yr_norm = (sy - top_win) / sc
                if abs(dx_norm) > 540.0 or yr_norm > 696.0:
                    continue
                if (
                    (dx_norm < -395.0 and yr_norm < 208.0)
                    or (dx_norm > 310.0 and yr_norm < 228.0)
                    or (dx_norm < -450.0 and yr_norm > 565.0)
                    or (dx_norm > 455.0 and yr_norm > 620.0)
                    or (-495.0 <= dx_norm <= -425.0 and 220.0 <= yr_norm <= 415.0)
                ):
                    continue

            if tbars:
                if any(
                    abs(sx - tbx) <= 62.0 * sc and -36.0 * sc <= (sy - tby) <= 130.0 * sc
                    for tbx, tby, *_rest in tbars
                ):
                    continue
            elif tactician_xy_fallback is not None:
                tx_f, ty_f = tactician_xy_fallback
                if abs(sx - tx_f) <= 58.0 * sc and abs(sy - ty_f) <= 68.0 * sc:
                    continue

            px0, py0 = max(0, cx_rel - r_patch), max(0, cy_rel - r_patch)
            px1, py1 = min(iw, cx_rel + r_patch + 1), min(ih, cy_rel + r_patch + 1)
            p_hsv = hsv[py0:py1, px0:px1]
            yy, xx = np.ogrid[py0 - cy_rel : py1 - cy_rel, px0 - cx_rel : px1 - cx_rel]
            d2 = xx * xx + yy * yy
            in_m = d2 <= (r_disk * r_disk)
            ring_m = (d2 >= (r_ring_in * r_ring_in)) & (d2 <= (r_ring_out * r_ring_out))
            if int(np.count_nonzero(in_m)) < 30 or int(np.count_nonzero(ring_m)) < 30:
                continue
            s_in, v_in = p_hsv[:, :, 1][in_m], p_hsv[:, :, 2][in_m]
            s_ring, v_ring = p_hsv[:, :, 1][ring_m], p_hsv[:, :, 2][ring_m]
            disk_med_s = float(np.median(s_in))
            disk_mean_v = float(v_in.mean())
            disk_p90_v = float(np.percentile(v_in, 90))
            disk_ls = float(((s_in <= 72) & (v_in >= 115)).mean())
            ring_med_s = float(np.median(s_ring))
            ring_ls = float(((s_ring <= 72) & (v_ring >= 115)).mean())
            if not (disk_med_s <= 68.0 and 118.0 <= disk_mean_v <= 195.0 and disk_p90_v >= 182.0 and disk_ls >= 0.55):
                continue
            if (ring_med_s - disk_med_s) < 16.0 or (disk_ls - ring_ls) < 0.30:
                continue

            if exclude_bars:
                if any(
                    (abs(sx - bar[0]) <= 28.0 * sc and -28.0 * sc <= (sy - bar[1]) <= 0.0)
                    or (abs(sx - bar[0]) <= 52.0 * sc and 0.0 < (sy - bar[1]) <= 96.0 * sc)
                    for bar in exclude_bars
                ):
                    continue

            raw.append((best_da, int(sx), int(sy), "silver"))

        # Cross-tier spatial Non-Maximum Suppression (42px @1080p) keeping highest loot tier
        tier_prio = {"prismatic": 4, "gold": 3, "blue": 2, "silver": 1}
        raw.sort(key=lambda t: (tier_prio.get(t[3], 0), t[0]), reverse=True)
        kept: List[Tuple[float, int, int, str]] = []
        nms_rad = 42.0 * sc
        for area, sx, sy, cname in raw:
            if any(math.hypot(sx - kx, sy - ky) <= nms_rad for _, kx, ky, _ in kept):
                continue
            kept.append((area, sx, sy, cname))
        return [(x, y, col) for _, x, y, col in kept[:8]]

    @staticmethod
    def compute_orb_walk_target(
        orb_xy: Sequence[float],
        tactician_xy: Optional[Sequence[float]],
        unit_bars: Optional[Sequence[Sequence[int]]],
        board_hexes_occ: Optional[Any],
        win: Optional[Dict[str, Any]],
        attempt: int = 0,
    ) -> Tuple[Tuple[int, int], bool]:
        """Compute clear ground walk-through waypoint for an orb so right-clicking never opens Champion Inspect."""
        ox = float(orb_xy[0])
        oy = float(orb_xy[1])
        win_d = win or {}
        sc = max(0.35, float(win_d.get("scale") or 1.0))
        win_left = int(win_d.get("left", 0))
        win_top = int(win_d.get("top", 0))
        win_w = int(win_d.get("width", int(round(1920.0 * sc))))
        cx_arena = float(win_d.get("cx", win_left + win_w / 2.0))
        ac_pt = win_d.get("arena_center_pt")
        arena_cx_pt = (
            (float(ac_pt[0]), float(ac_pt[1]))
            if ac_pt and len(ac_pt) >= 2
            else (cx_arena, win_top + 560.0 * sc)
        )

        # Resolve occupied board hex screen coordinates (accepts [(hx, hy)], {(r,c): (hx,hy)}, or [(r,c)])
        hex_map = win_d.get("board_hexes") or {}
        occ_pts: List[Tuple[float, float]] = []
        if board_hexes_occ:
            raw_iter = board_hexes_occ.values() if isinstance(board_hexes_occ, dict) else board_hexes_occ
            for item in raw_iter:
                if item is None or len(item) < 2:
                    continue
                a, b = item[0], item[1]
                if 0 <= a <= 3 and 0 <= b <= 6 and (int(a), int(b)) in hex_map:
                    hx, hy = hex_map[(int(a), int(b))]
                    occ_pts.append((float(hx), float(hy)))
                else:
                    occ_pts.append((float(a), float(b)))

        bar_pts: List[Tuple[float, float]] = [
            (float(bar[0]), float(bar[1]))
            for bar in (unit_bars or ())
            if bar is not None and len(bar) >= 2
        ]

        def _in_any_capsule(px: float, py: float) -> bool:
            for bx, by in bar_pts:
                if (bx - 52.0 * sc) <= px <= (bx + 52.0 * sc) and (by - 10.0 * sc) <= py <= (by + 106.0 * sc):
                    return True
            for hx, hy in occ_pts:
                if (hx - 50.0 * sc) <= px <= (hx + 50.0 * sc) and (hy - 88.0 * sc) <= py <= (hy + 22.0 * sc):
                    return True
            return False

        def _is_walkable(px: float, py: float) -> bool:
            dx_norm = (px - cx_arena) / sc
            yr_norm = (py - win_top) / sc
            if not (-475.0 <= dx_norm <= 475.0 and 145.0 <= yr_norm <= 710.0):
                return False
            if (
                (dx_norm < -395.0 and yr_norm < 208.0)
                or (dx_norm > 310.0 and yr_norm < 228.0)
                or (dx_norm < -450.0 and yr_norm > 565.0)
                or (dx_norm > 455.0 and yr_norm > 620.0)
                or (-495.0 <= dx_norm <= -425.0 and 220.0 <= yr_norm <= 415.0)
            ):
                return False
            return True

        def _pt_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 <= 1e-6:
                return math.hypot(px - ax, py - ay)
            t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
            return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

        att = max(0, int(attempt))
        if att == 0 and not _in_any_capsule(ox, oy):
            return (int(round(ox)), int(round(oy))), False

        if tactician_xy is not None and len(tactician_xy) >= 2:
            tx, ty = float(tactician_xy[0]), float(tactician_xy[1])
            if math.hypot(ox - tx, oy - ty) < 25.0 * sc:
                tx, ty = arena_cx_pt
        else:
            tx, ty = arena_cx_pt

        dvx, dvy = ox - tx, oy - ty
        dn = math.hypot(dvx, dvy)
        if dn < 1e-3:
            ux, uy = 1.0, 0.0
            base_ang = 0.0
        else:
            ux, uy = dvx / dn, dvy / dn
            base_ang = math.atan2(uy, ux)

        ray_dists = [62.0, 84.0, 110.0, 138.0, 168.0]
        fan_angles = [18.0, -18.0, 35.0, -35.0, 52.0, -52.0]
        fan_dists = [64.0, 90.0, 120.0, 150.0]
        ring_radii = [56.0, 74.0, 96.0, 122.0]
        ring_angles = [i * (2.0 * math.pi / 16.0) for i in range(16)]

        if att >= 1:
            r_shift = att % len(ray_dists)
            ray_dists = ray_dists[r_shift:] + ray_dists[:r_shift]
            f_shift = (att * 2 - 1) % len(fan_angles)
            fan_angles = fan_angles[f_shift:] + fan_angles[:f_shift]
            k_shift = (att * 5) % len(ring_angles)
            ring_angles = ring_angles[k_shift:] + ring_angles[:k_shift]

        def _try_straight() -> Optional[Tuple[int, int]]:
            for d_ref in ray_dists:
                px = ox + d_ref * sc * ux
                py = oy + d_ref * sc * uy
                if _is_walkable(px, py) and not _in_any_capsule(px, py):
                    return (int(round(px)), int(round(py)))
            return None

        def _try_fan() -> Optional[Tuple[int, int]]:
            max_seg_d = 28.0 * sc
            for deg in fan_angles:
                ang = base_ang + math.radians(deg)
                ca, sa = math.cos(ang), math.sin(ang)
                for d_ref in fan_dists:
                    px = ox + d_ref * sc * ca
                    py = oy + d_ref * sc * sa
                    if (
                        _is_walkable(px, py)
                        and not _in_any_capsule(px, py)
                        and _pt_to_seg_dist(ox, oy, tx, ty, px, py) <= max_seg_d
                    ):
                        return (int(round(px)), int(round(py)))
            return None

        def _try_ring() -> Optional[Tuple[int, int]]:
            for r_ref in ring_radii:
                rad = r_ref * sc
                for ang in ring_angles:
                    px = ox + rad * math.cos(base_ang + ang)
                    py = oy + rad * math.sin(base_ang + ang)
                    if _is_walkable(px, py) and not _in_any_capsule(px, py):
                        return (int(round(px)), int(round(py)))
            return None

        # On attempt == 0 prioritize straight overshoot -> deflected fan -> ring;
        # on retries (attempt >= 1), rotate strategy order so consecutive retries never hit the same blocked pixel.
        if att == 0 or (att % 3 == 0):
            stages = (_try_straight, _try_fan, _try_ring)
        elif att % 3 == 1:
            stages = (_try_fan, _try_straight, _try_ring)
        else:
            stages = (_try_fan, _try_ring, _try_straight)

        for stage_fn in stages:
            pt = stage_fn()
            if pt is not None:
                return pt, True

        # Final fallback: clamp orb inside walkable bounds
        fx = max(cx_arena - 475.0 * sc, min(cx_arena + 475.0 * sc, ox))
        fy = max(win_top + 145.0 * sc, min(win_top + 710.0 * sc, oy))
        return (int(round(fx)), int(round(fy))), True

    @staticmethod
    def detect_accept_button(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
    ) -> Optional[Tuple[int, int]]:
        """Detect TFT Standalone AFK Check teal/gold 'ACCEPT' button without OCR."""
        if img_bgr is None or img_bgr.size == 0:
            return None
        ih, iw = img_bgr.shape[:2]
        x0, x1 = int(iw * 0.35), int(iw * 0.65)
        y0, y1 = int(ih * 0.55), int(ih * 0.78)
        crop = img_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([80, 120, 130], np.uint8), np.array([102, 255, 255], np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 900:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w / max(1, h) >= 1.8 and area > best_area:
                best_area = area
                best = (origin_x + x0 + x + w // 2, origin_y + y0 + y + h // 2)
        return best


class ItemBenchScanner:
    """Scans the 10 left-side item bench slots using 28x28 normalized BGR core matching (<4ms)."""

    STACKABLE_CONSUMABLE_KEYS = frozenset({
        "magneticremover",
        "goldenitemremover",
        "reforger",
        "championduplicator",
        "lesserchampionduplicator",
        "smallchampionduplicator",
        "lesserduplicator",
        "smallduplicator",
        "componentanvil",
        "itemanvil",
        "artifactanvil",
        "masterworkupgrade",
        "luckyitemchest",
        "radiantluckyitemchest",
    })

    _CAROUSEL_EXCLUDED_KEYS = frozenset(
        set(CONSUMABLE_KEYS)
        | {
            "goldenitemremover",
            "scissorsalvager",
            "luckyitemchest",
            "radiantluckyitemchest",
            "artifactanvil",
            "tftemblemchangeme",
        }
    )
    _CAROUSEL_EXCLUDED_SUBSTRS = (
        "prismaticquest",
        "selector",
        "uniquecontract",
        "uniqueitem",
        "dangerousitem",
        "heavenlyprayer",
    )
    _ARTIFACT_KEYS = frozenset(
        normalize_item_key(a["key"]) for a in ORNN_ARTIFACTS if a.get("key")
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache_gen: int = 0
        self._templates: Dict[str, np.ndarray] = {}
        self._carousel_raw_templates: Dict[str, np.ndarray] = {}
        self._radiant_templates: Dict[str, np.ndarray] = {}
        self._distinct_radiant_templates: Dict[str, np.ndarray] = {}
        self._artifact_keys: set[str] = set(self._ARTIFACT_KEYS) | set(ARTIFACT_ITEM_KEYS) | {
            "trinityforce",
            "ludensecho",
            "flickerblade",
        }
        self._blas_keys: List[str] = []
        self._blas_key_set: set[str] = set()
        self._blas_mat16: Optional[np.ndarray] = None
        self._carousel_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._carousel_vec_cache: Dict[str, np.ndarray] = {}
        self._carousel_mask_cache: Dict[Tuple[int, int, float, int, int], List[Tuple[int, int, int, int, np.ndarray]]] = {}
        self._carousel_tmpl_mat_cache: Dict[Tuple[str, ...], Tuple[List[str], np.ndarray]] = {}

    def load_icons(self) -> int:
        if not ICONS_ITEM_DIR.exists():
            return 0
        new_templates: Dict[str, np.ndarray] = {}
        new_raw_templates: Dict[str, np.ndarray] = {}
        new_radiant: Dict[str, np.ndarray] = {}
        new_artifacts: set[str] = set(self._ARTIFACT_KEYS) | set(ARTIFACT_ITEM_KEYS) | {
            "trinityforce",
            "ludensecho",
            "flickerblade",
        }
        artifact_pending: List[Tuple[str, str, np.ndarray, np.ndarray]] = []

        for p in sorted(ICONS_ITEM_DIR.glob("*.png")):
            stem_l = p.stem.lower()
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            h, w = img.shape[:2]
            core = img[int(h * 0.14) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
            # Skip solid/blank CDN placeholder icons (std=0 causes TM_CCOEFF_NORMED to return 1.0!)
            if core.size == 0 or float(core.std()) < 8.0:
                continue
            tmpl24 = cv2.resize(core, (24, 24), interpolation=cv2.INTER_AREA)

            if stem_l.endswith("radiant"):
                base_stem = stem_l[: -len("radiant")]
                if base_stem.startswith("artifact") and base_stem != "artifactanvil":
                    base_stem = base_stem[len("artifact") :]
                base_key = normalize_item_key(base_stem)
                if base_key:
                    new_radiant[base_key] = tmpl24
                continue

            if stem_l.startswith("artifact") and stem_l != "artifactanvil":
                stripped = stem_l[len("artifact") :]
                ik = normalize_item_key(stripped)
                if ik:
                    artifact_pending.append((stripped, ik, tmpl24, core))
                continue

            ik = normalize_item_key(stem_l)
            if ik:
                new_templates[ik] = tmpl24
                new_raw_templates[ik] = core

        # Insert Ornn artifacts after normal templates so e.g. artifactstatikkshiv never clobbers voidstaff,
        # while avoiding pixel-identical alias duplicates (e.g. artifactinfinityforce == trinityforce).
        for stripped, ik, tmpl24, core in artifact_pending:
            if ik in new_templates and stripped != ik:
                if float(cv2.absdiff(tmpl24, new_templates[ik]).mean()) < 2.0:
                    new_artifacts.add(ik)
                    new_artifacts.add(stripped)
                    continue
                target_k = stripped
            else:
                target_k = ik
            new_templates[target_k] = tmpl24
            new_raw_templates[target_k] = core
            new_artifacts.add(target_k)

        # Keep only radiant templates that actually differ pixel-wise from their base icon
        # (CDN *radiant.png icons are pixel-identical to base icons; Radiant is detected via gold-white rim!).
        new_distinct_radiant: Dict[str, np.ndarray] = {}
        for rk, r_tmpl in new_radiant.items():
            b_tmpl = new_templates.get(rk)
            if b_tmpl is None or float(cv2.absdiff(r_tmpl, b_tmpl).mean()) >= 2.0:
                new_distinct_radiant[rk] = r_tmpl

        # Exclude pixel-identical radiantluckyitemchest from BLAS shortlist when luckyitemchest exists
        # so luckyitemchest always matches deterministically and upgrades via the Radiant rim check.
        skip_dup_keys: set[str] = set()
        if "luckyitemchest" in new_templates and "radiantluckyitemchest" in new_templates:
            if float(cv2.absdiff(new_templates["luckyitemchest"], new_templates["radiantluckyitemchest"]).mean()) < 2.0:
                skip_dup_keys.add("radiantluckyitemchest")

        # Precompute compact L2-normalized zero-mean 16x16 BGR matrix of unique base templates for BLAS shortlisting
        new_blas_keys: List[str] = []
        cols16: List[np.ndarray] = []
        for ik in sorted(new_templates.keys()):
            if ik in skip_dup_keys:
                continue
            src16 = cv2.resize(new_templates[ik], (16, 16), interpolation=cv2.INTER_AREA)
            vec = src16.astype(np.float32).ravel()
            vec -= float(vec.mean())
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-5:
                new_blas_keys.append(ik)
                cols16.append(vec / nrm)
        new_blas_mat16: Optional[np.ndarray] = (
            np.ascontiguousarray(np.stack(cols16, axis=1)) if cols16 else None
        )
        new_blas_key_set = set(new_blas_keys) | skip_dup_keys

        with self._lock:
            self._cache_gen += 1
            self._templates = new_templates
            self._carousel_raw_templates = new_raw_templates
            self._radiant_templates = new_radiant
            self._distinct_radiant_templates = new_distinct_radiant
            self._artifact_keys = new_artifacts
            self._blas_keys = new_blas_keys
            self._blas_key_set = new_blas_key_set
            self._blas_mat16 = new_blas_mat16
            self._carousel_cache.clear()
            self._carousel_vec_cache.clear()
            self._carousel_mask_cache.clear()
            self._carousel_tmpl_mat_cache.clear()
        return len(new_templates) + len(new_radiant)

    @staticmethod
    def _blas_shortlist_16(
        img_bgr: np.ndarray,
        scale_specs: Sequence[Tuple[int, int]],
        blas_keys: List[str],
        blas_mat16: Optional[np.ndarray],
        top_k: int = 14,
    ) -> Optional[List[Tuple[str, int]]]:
        """Vectorized BLAS cosine shortlist returning [(item_key, best_scale_idx), ...] for top-K 16x16 base icons."""
        if blas_mat16 is None or not blas_keys or img_bgr is None or img_bgr.size == 0:
            return None
        n_all = len(blas_keys)
        max_sims = np.full(n_all, -1.0, dtype=np.float32)
        best_sc = np.zeros(n_all, dtype=np.int32)
        any_valid = False
        for sc_idx, (sz, stride) in enumerate(scale_specs):
            if sz < 16:
                continue
            resized = cv2.resize(img_bgr, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
            win_v = sliding_window_view(resized, (16, 16, 3))[::stride, ::stride, 0]
            patches = win_v.reshape(-1, 768)
            patches = patches - patches.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(patches, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-4
            if not np.any(valid):
                continue
            any_valid = True
            sims = (patches[valid] / norms[valid]) @ blas_mat16  # (M_windows, N_templates)
            smax = sims.max(axis=0)
            better = smax > max_sims
            max_sims[better] = smax[better]
            best_sc[better] = sc_idx
        if not any_valid:
            return None
        k = min(top_k, n_all)
        if k < n_all:
            top_idx = np.argpartition(max_sims, -k)[-k:]
            top_idx = top_idx[np.argsort(max_sims[top_idx])[::-1]]
        else:
            top_idx = np.argsort(max_sims)[::-1]
        return [(blas_keys[int(i)], int(best_sc[int(i)])) for i in top_idx]

    @staticmethod
    def _is_radiant_eligible_key(base_key: str, all_artifact_keys: Sequence[str] | set[str] | frozenset[str]) -> bool:
        """Return True if base_key can legitimately have a Radiant variant (excludes Ornn Artifacts, emblems, components)."""
        if not base_key:
            return False
        if base_key == "luckyitemchest":
            return True
        if (
            base_key in BASE_COMPONENTS_VI
            or base_key in ItemBenchScanner.STACKABLE_CONSUMABLE_KEYS
            or base_key.endswith("emblem")
            or base_key == "tftemblemchangeme"
            or base_key in all_artifact_keys
            or base_key.startswith("tacticians")
        ):
            return False
        return True

    @staticmethod
    def _check_armory_radiant_rim(
        icon_sz_img: np.ndarray,
        mx: int,
        my: int,
        tmpl_sz: int = 24,
    ) -> bool:
        """Detect bright gold-white Radiant icon border surrounding a matched 24x24 Armory icon core."""
        sh, sw = icon_sz_img.shape[:2]
        pad = 4
        x0 = max(0, mx - pad)
        y0 = max(0, my - pad)
        x1 = min(sw, mx + tmpl_sz + pad)
        y1 = min(sh, my + tmpl_sz + pad)
        if (x1 - x0) < tmpl_sz + 2 or (y1 - y0) < tmpl_sz + 2:
            return False
        sub_hsv = cv2.cvtColor(icon_sz_img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        rh = sub_hsv[:, :, 0]
        rs = sub_hsv[:, :, 1]
        rv = sub_hsv[:, :, 2]
        ix0 = max(0, mx - x0)
        iy0 = max(0, my - y0)
        ix1 = min(sub_hsv.shape[1], ix0 + tmpl_sz)
        iy1 = min(sub_hsv.shape[0], iy0 + tmpl_sz)

        rim_mask = np.ones((sub_hsv.shape[0], sub_hsv.shape[1]), dtype=bool)
        rim_mask[iy0:iy1, ix0:ix1] = False
        if not np.any(rim_mask):
            return False

        gold_white = (rv >= 200) & (
            ((rh >= 12) & (rh <= 40) & (rs >= 55))
            | ((rv >= 232) & (rs <= 75))
        )
        gw_rim = float(gold_white[rim_mask].mean())
        v_rim = float(rv[rim_mask].mean())
        if gw_rim < 0.30 or v_rim < 150.0:
            return False

        # Require >= 3 of 4 border edges glowing gold-white so one-sided background highlights never false-trigger
        sides = [
            gold_white[:iy0, :] if iy0 > 0 else None,
            gold_white[iy1:, :] if iy1 < sub_hsv.shape[0] else None,
            gold_white[:, :ix0] if ix0 > 0 else None,
            gold_white[:, ix1:] if ix1 < sub_hsv.shape[1] else None,
        ]
        valid_sides = [s for s in sides if s is not None and s.size > 0]
        if len(valid_sides) >= 3:
            lit_sides = sum(1 for s in valid_sides if float(s.mean()) >= 0.20)
            if lit_sides < 3:
                return False
        return True

    def scan_slots(self, win_bgr: np.ndarray, win_left: int, win_top: int, item_slots: List[List[int]]) -> List[Dict]:
        """Scan 10 item bench slots via BLAS top-14 shortlist + translational 36x36 vs 24x24 fine matching."""
        with self._lock:
            templates = dict(self._templates)
            distinct_radiant = dict(self._distinct_radiant_templates)
            all_artifact_keys = frozenset(self._artifact_keys) | self._ARTIFACT_KEYS | ARTIFACT_ITEM_KEYS | {
                "trinityforce",
                "ludensecho",
                "flickerblade",
            }
            blas_keys = list(self._blas_keys)
            blas_key_set = set(self._blas_key_set)
            blas_mat16 = self._blas_mat16
        if win_bgr is None or win_bgr.size == 0 or (not templates and not distinct_radiant):
            return []
        extra_manual_keys = [k for k in templates.keys() if k not in blas_key_set]
        ih, iw = win_bgr.shape[:2]
        detected: List[Dict] = []
        rim_mask = np.zeros((36, 36), dtype=bool)
        rim_mask[:4, :] = True
        rim_mask[-4:, :] = True
        rim_mask[:, :4] = True
        rim_mask[:, -4:] = True

        for idx, rect in enumerate(item_slots):
            rx = rect[0] - win_left
            ry = rect[1] - win_top
            rw, rh = rect[2], rect[3]
            if rx < 0 or ry < 0 or rx + rw > iw or ry + rh > ih:
                continue
            crop = win_bgr[ry : ry + rh, rx : rx + rw]
            pad = max(4, int(min(rw, rh) * 0.20))
            inn = crop[pad:-pad, pad:-pad]
            if inn.size == 0 or (float(inn.mean()) < 18.0 and float(inn.std()) < 20.0):
                continue
            slot_36 = cv2.resize(crop, (36, 36), interpolation=cv2.INTER_AREA)
            # Detect stacked-consumable yellow number badge inside inner top-left corner (avoids outer 4px Radiant rim!)
            tl_hsv = cv2.cvtColor(slot_36[4:16, 4:16], cv2.COLOR_BGR2HSV)
            has_stack_badge = float(((tl_hsv[:, :, 0] >= 16) & (tl_hsv[:, :, 0] <= 36) & (tl_hsv[:, :, 1] >= 130) & (tl_hsv[:, :, 2] >= 160)).mean()) > 0.18

            shortlist = self._blas_shortlist_16(slot_36, ((24, 2),), blas_keys, blas_mat16, top_k=14)
            if shortlist is None:
                cand_keys = list(templates.keys())
            else:
                cand_keys = [k for k, _sc in shortlist]
                seen_c = set(cand_keys)
                if has_stack_badge:
                    for sk in self.STACKABLE_CONSUMABLE_KEYS:
                        if sk in templates and sk not in seen_c:
                            cand_keys.append(sk)
                            seen_c.add(sk)
                for ek in extra_manual_keys:
                    if ek not in seen_c:
                        cand_keys.append(ek)
                        seen_c.add(ek)

            best_k = ""
            best_s = 0.0
            best_is_rad = False
            for ik in cand_keys:
                tmpl24 = templates.get(ik)
                if tmpl24 is None:
                    continue
                if has_stack_badge and ik in self.STACKABLE_CONSUMABLE_KEYS:
                    # Search clean lower half unaffected by top-left stack counter badge
                    res = cv2.matchTemplate(slot_36[14:, :], tmpl24[10:, :], cv2.TM_CCOEFF_NORMED)
                    min_req = 0.68
                else:
                    res = cv2.matchTemplate(slot_36, tmpl24, cv2.TM_CCOEFF_NORMED)
                    min_req = 0.70
                _, max_val, _, _ = cv2.minMaxLoc(res)
                score = float(max_val)
                if score >= min_req and score > best_s:
                    best_s = score
                    best_k = ik
                    best_is_rad = False
                    if score >= 0.90 and not has_stack_badge and not distinct_radiant:
                        break
            for ik, tmpl24 in distinct_radiant.items():
                res = cv2.matchTemplate(slot_36, tmpl24, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                score = float(max_val)
                if score >= 0.70 and score > best_s:
                    best_s = score
                    best_k = ik
                    best_is_rad = True
            if best_k:
                base_key = best_k
                is_radiant = best_is_rad
                if not is_radiant and self._is_radiant_eligible_key(base_key, all_artifact_keys):
                    rim_hsv = cv2.cvtColor(slot_36, cv2.COLOR_BGR2HSV)
                    rh_v = rim_hsv[:, :, 0][rim_mask]
                    rs_v = rim_hsv[:, :, 1][rim_mask]
                    rv_v = rim_hsv[:, :, 2][rim_mask]
                    gold_white = (rv_v >= 200) & (
                        ((rh_v >= 12) & (rh_v <= 40) & (rs_v >= 55))
                        | ((rv_v >= 232) & (rs_v <= 75))
                    )
                    is_radiant = float(gold_white.mean()) >= 0.38 and float(rv_v.mean()) >= 170.0
                if is_radiant:
                    if base_key == "luckyitemchest":
                        emit_key = "radiantluckyitemchest"
                    elif not base_key.endswith("radiant"):
                        emit_key = f"{base_key}radiant"
                    else:
                        emit_key = base_key
                else:
                    emit_key = base_key
                vi_name = ITEM_VI_NAMES.get(emit_key) or ITEM_VI_NAMES.get(base_key, base_key)
                if is_radiant and "ánh sáng" not in vi_name.lower():
                    vi_name = f"{vi_name} (Ánh Sáng)"
                detected.append({
                    "slot": idx,
                    "key": emit_key,
                    "name_vi": vi_name,
                    "is_component": (not is_radiant) and (base_key in BASE_COMPONENTS_VI),
                    "is_radiant": is_radiant,
                    "stacked": bool(has_stack_badge and base_key in self.STACKABLE_CONSUMABLE_KEYS),
                    "score": round(best_s, 3),
                })
        return detected

    def scan_armory_modal(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        anvil_pending: bool = False,
    ) -> List[Dict[str, Any]]:
        """Multi-layout Armory / Anvil modal scanner with <2ms dark-arena pre-gate, BLAS shortlist & Radiant rim check."""
        if win_bgr is None or win_bgr.size == 0 or not win:
            return []
        with self._lock:
            templates = dict(self._templates)
            distinct_radiant = dict(self._distinct_radiant_templates)
            all_artifact_keys = frozenset(self._artifact_keys) | self._ARTIFACT_KEYS | ARTIFACT_ITEM_KEYS | {
                "trinityforce",
                "ludensecho",
                "flickerblade",
            }
            blas_keys = list(self._blas_keys)
            blas_key_set = set(self._blas_key_set)
            blas_mat16 = self._blas_mat16
        extra_manual_keys = [k for k in templates.keys() if k not in blas_key_set]

        ih, iw = win_bgr.shape[:2]
        win_left = int(win.get("left", 0))
        win_top = int(win.get("top", 0))
        win_w = int(win.get("width", iw))
        win_h = int(win.get("height", ih))
        s = float(win.get("hud_scale") or min(win_h / 1080.0, win_w / 1480.0))
        cx = float(win.get("cx", win_left + win_w / 2.0))
        cy = win_top + win_h * 0.52
        slot_w = max(24, int(round(146.0 * s)))
        slot_h = max(32, int(round(200.0 * s)))

        layout_a = list(win.get("armory_slots") or [])
        if not layout_a:
            for idx, dx in enumerate((-340.0, -170.0, 0.0, 170.0, 340.0)):
                sx = int(round(cx + dx * s))
                sy = int(round(cy))
                layout_a.append({
                    "index": idx,
                    "rect": [sx - slot_w // 2, sy - slot_h // 2, slot_w, slot_h],
                    "click_pt": (sx, sy),
                })

        layout_b: List[Dict[str, Any]] = []
        for idx, dx in enumerate((-255.0, -85.0, 85.0, 255.0)):
            sx = int(round(cx + dx * s))
            sy = int(round(cy))
            layout_b.append({
                "index": idx,
                "rect": [sx - slot_w // 2, sy - slot_h // 2, slot_w, slot_h],
                "click_pt": (sx, sy),
            })

        layout_c: List[Dict[str, Any]] = []
        for idx, dx in enumerate((-200.0, 0.0, 200.0)):
            sx = int(round(cx + dx * s))
            sy = int(round(cy))
            layout_c.append({
                "index": idx,
                "rect": [sx - slot_w // 2, sy - slot_h // 2, slot_w, slot_h],
                "click_pt": (sx, sy),
            })

        min_score = 0.66 if anvil_pending else 0.78
        min_matches = 2 if anvil_pending else 3

        def _eval_layout(slots: List[Dict[str, Any]], layout_name: str) -> Tuple[int, int, int, float, List[Dict[str, Any]]]:
            # Pass 1 (<0.15ms): fast card visual-activity pre-gate (dark card + white text + icon brightness/contrast)
            # so dark arenas with no Armory modal exit in <2ms instead of running thousands of matchTemplate calls!
            dark_count = 0
            text_dark_count = 0
            icon_active_count = 0
            smooth_icon_cards = 0
            staged_cards: List[Tuple[int, List[int], Tuple[int, int], Optional[np.ndarray], bool]] = []
            for i, sl in enumerate(slots):
                rect = sl.get("rect") or []
                if len(rect) != 4:
                    continue
                rx = int(rect[0]) - win_left
                ry = int(rect[1]) - win_top
                rw, rh = int(rect[2]), int(rect[3])
                if rx < 0 or ry < 0 or rw < 16 or rh < 16 or rx + rw > iw or ry + rh > ih:
                    continue
                card = win_bgr[ry : ry + rh, rx : rx + rw]
                txt_roi = card[int(rh * 0.55) : int(rh * 0.90), int(rw * 0.10) : int(rw * 0.90)]
                if txt_roi.size == 0:
                    continue
                # 2x2 strided subsampling (zero-copy view) keeps pre-gate <1.5ms even on 100% dark arenas
                txt_sub = txt_roi[::2, ::2] if (txt_roi.shape[0] >= 16 and txt_roi.shape[1] >= 16) else txt_roi
                txt_v_est = txt_sub.max(axis=2)
                txt_med_v = float(np.median(txt_v_est))
                if txt_med_v >= 105.0:
                    continue
                dark_count += 1
                if int(txt_v_est.max()) >= 155:
                    txt_hsv = cv2.cvtColor(txt_sub, cv2.COLOR_BGR2HSV)
                    txt_v = txt_hsv[:, :, 2]
                    txt_s = txt_hsv[:, :, 1]
                    white_ratio = float(((txt_v >= 155) & (txt_s <= 105)).mean())
                    if 0.015 <= white_ratio <= 0.45:
                        text_dark_count += 1

                icon_roi = card[int(rh * 0.10) : int(rh * 0.58), int(rw * 0.18) : int(rw * 0.82)]
                icon_ok = False
                if icon_roi.size > 0:
                    icon_sub = icon_roi[::2, ::2] if (icon_roi.shape[0] >= 16 and icon_roi.shape[1] >= 16) else icon_roi
                    max_v = int(icon_sub.max())
                    if max_v >= 115:
                        icon_std = float(icon_sub.std())
                        if icon_std >= 12.0:
                            icon_v = icon_sub.max(axis=2)
                            p95_v = float(np.percentile(icon_v, 95))
                            if p95_v >= 95.0:
                                icon_ok = True
                                icon_active_count += 1
                                if float(txt_v_est.std()) < 14.0 and txt_med_v < 65.0 and icon_std >= 22.0 and p95_v >= 135.0:
                                    smooth_icon_cards += 1

                click_pt = sl.get("click_pt") or (int(rect[0]) + rw // 2, int(rect[1]) + rh // 2)
                click_xy = (int(click_pt[0]), int(click_pt[1]))
                slot_i = int(sl.get("index", i))
                staged_cards.append((slot_i, [int(rect[0]), int(rect[1]), rw, rh], click_xy, icon_roi if icon_ok else None, icon_ok))

            # Pre-gate decision BEFORE any template matching:
            can_match = (
                dark_count >= 3
                and icon_active_count >= min_matches
                and bool(templates or distinct_radiant)
                and (
                    text_dark_count >= (1 if anvil_pending else 2)
                    or smooth_icon_cards >= min_matches
                )
            )
            if not can_match:
                if anvil_pending and dark_count >= 3 and text_dark_count >= 3:
                    synth_entries = [
                        {
                            "slot_idx": slot_i,
                            "index": slot_i,
                            "key": "",
                            "name": f"Món #{slot_i + 1}",
                            "is_radiant": False,
                            "rect": r_abs,
                            "click_pt": click_xy,
                            "score": 0.0,
                            "layout": layout_name,
                        }
                        for slot_i, r_abs, click_xy, _iroi, _iok in staged_cards
                    ]
                    return dark_count, text_dark_count, 0, 0.0, synth_entries
                return dark_count, text_dark_count, 0, 0.0, []

            # Pass 2: BLAS top-14 shortlist + fine matchTemplate only on top-14 unique base templates + Radiant rim check
            matched_dark = 0
            matched_scores: List[float] = []
            entries: List[Dict[str, Any]] = []
            for slot_i, r_abs, click_xy, icon_roi, icon_ok in staged_cards:
                best_k = ""
                best_s = 0.0
                best_rad = False
                best_loc: Tuple[int, int] = (0, 0)
                best_sz_img: Optional[np.ndarray] = None
                if icon_ok and icon_roi is not None:
                    shortlist = self._blas_shortlist_16(
                        icon_roi,
                        ((29, 3), (35, 3), (41, 4)),
                        blas_keys,
                        blas_mat16,
                        top_k=14,
                    )
                    if shortlist is None:
                        cand_pairs = [(k, 1) for k in templates.keys()]
                    else:
                        cand_pairs = list(shortlist)
                        seen_c = {k for k, _sc in cand_pairs}
                        for ek in extra_manual_keys:
                            if ek not in seen_c:
                                cand_pairs.append((ek, 1))
                                seen_c.add(ek)
                    scaled_rois = [
                        cv2.resize(icon_roi, (sz, sz), interpolation=cv2.INTER_AREA)
                        for sz in (44, 52, 62)
                    ]
                    early_done = False
                    for c_rank, (ik, pref_sc) in enumerate(cand_pairs):
                        tmpl24 = templates.get(ik)
                        if tmpl24 is None:
                            continue
                        # Check all 3 scales for top-4 BLAS candidates, and BLAS-winning scale for ranks 4..13
                        sc_order = (
                            (pref_sc,) + tuple(si for si in (0, 1, 2) if si != pref_sc)
                            if c_rank < 4
                            else (pref_sc,)
                        )
                        for si in sc_order:
                            icon_sz_img = scaled_rois[si]
                            res = cv2.matchTemplate(icon_sz_img, tmpl24, cv2.TM_CCOEFF_NORMED)
                            _, max_val, _, max_loc = cv2.minMaxLoc(res)
                            sc = float(max_val)
                            if sc >= min_score and sc > best_s:
                                best_s = sc
                                best_k = ik
                                best_rad = False
                                best_loc = (int(max_loc[0]), int(max_loc[1]))
                                best_sz_img = icon_sz_img
                                if sc >= 0.86 and not distinct_radiant:
                                    early_done = True
                                    break
                        if early_done:
                            break
                    if not early_done and distinct_radiant:
                        for icon_sz_img in scaled_rois:
                            for ik, tmpl24 in distinct_radiant.items():
                                res = cv2.matchTemplate(icon_sz_img, tmpl24, cv2.TM_CCOEFF_NORMED)
                                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                                sc = float(max_val)
                                if sc >= min_score and sc > best_s:
                                    best_s = sc
                                    best_k = ik
                                    best_rad = True
                                    best_loc = (int(max_loc[0]), int(max_loc[1]))
                                    best_sz_img = icon_sz_img

                if best_k:
                    matched_dark += 1
                    matched_scores.append(best_s)
                    base_key = best_k
                    is_rad = bool(best_rad)
                    if (
                        not is_rad
                        and best_sz_img is not None
                        and self._is_radiant_eligible_key(base_key, all_artifact_keys)
                    ):
                        is_rad = self._check_armory_radiant_rim(best_sz_img, best_loc[0], best_loc[1], tmpl_sz=24)
                    if is_rad:
                        if base_key == "luckyitemchest":
                            emit_key = "radiantluckyitemchest"
                        elif not base_key.endswith("radiant"):
                            emit_key = f"{base_key}radiant"
                        else:
                            emit_key = base_key
                    else:
                        emit_key = base_key
                    vi_name = ITEM_VI_NAMES.get(emit_key) or ITEM_VI_NAMES.get(base_key, base_key)
                    if is_rad and "ánh sáng" not in vi_name.lower():
                        vi_name = f"{vi_name} (Ánh Sáng)"
                    entries.append({
                        "slot_idx": slot_i,
                        "index": slot_i,
                        "key": emit_key,
                        "name": vi_name,
                        "is_radiant": is_rad,
                        "rect": r_abs,
                        "click_pt": click_xy,
                        "score": round(best_s, 3),
                        "layout": layout_name,
                    })
                else:
                    entries.append({
                        "slot_idx": slot_i,
                        "index": slot_i,
                        "key": "",
                        "name": f"Món #{slot_i + 1}",
                        "is_radiant": False,
                        "rect": r_abs,
                        "click_pt": click_xy,
                        "score": 0.0,
                        "layout": layout_name,
                    })
            mean_sc = (sum(matched_scores) / len(matched_scores)) if matched_scores else 0.0
            return dark_count, text_dark_count, matched_dark, mean_sc, entries

        evals: List[Tuple[str, int, int, int, float, List[Dict[str, Any]]]] = []
        ev_a = ("armory_5", *_eval_layout(layout_a, "armory_5"))
        evals.append(ev_a)
        # Mathematically, anvil_4 (max 4 matches) and anvil_3 (max 3 matches) can never beat a 5/5 armory_5 match
        if not (ev_a[1] >= 3 and ev_a[3] >= 5 and ev_a[4] >= 0.85):
            ev_b = ("anvil_4", *_eval_layout(layout_b, "anvil_4"))
            evals.append(ev_b)
            # anvil_3 (max 3 matches) can never beat a 4/4 anvil_4 match
            if not (ev_b[1] >= 3 and ev_b[3] >= 4 and ev_b[4] >= 0.85):
                evals.append(("anvil_3", *_eval_layout(layout_c, "anvil_3")))
        # Valid layouts meeting dark-card & icon-match thresholds
        valid = [e for e in evals if e[1] >= 3 and e[3] >= min_matches]
        if valid:
            best = max(valid, key=lambda e: (e[3], e[4]))
            return best[5]

        # Anti-stuck fallback: if an Anvil was just opened and >=3 dark cards with white title text are visible,
        # return synthetic entries so the modal is ALWAYS dismissed cleanly without dark-arena false positives.
        if anvil_pending:
            dark_only = [e for e in evals if e[1] >= 3 and e[2] >= 3]
            if dark_only:
                best = max(dark_only, key=lambda e: (e[3], e[4], 1 if e[0] == "anvil_4" else 0, e[2], e[1]))
                return [
                    {
                        "slot_idx": ent["slot_idx"],
                        "index": ent["index"],
                        "key": ent["key"],
                        "name": ent["name"] if ent["key"] else f"Món #{ent['slot_idx'] + 1}",
                        "is_radiant": bool(ent.get("is_radiant", False)),
                        "rect": ent["rect"],
                        "click_pt": ent["click_pt"],
                        "score": ent["score"],
                    }
                    for ent in best[5]
                ]
        return []

    def _get_carousel_template(self, ik: str, size: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Get cached (bgr, gray) carousel item template resized to (size, size) (thread-safe)."""
        ck = (ik, int(size))
        with self._lock:
            cached = self._carousel_cache.get(ck)
            if cached is not None:
                return cached
            src = self._carousel_raw_templates.get(ik)
            if src is None:
                src = self._templates.get(ik)
            gen_snap = self._cache_gen
        if src is None or src.size == 0:
            return None
        interp = cv2.INTER_AREA if src.shape[0] >= size else cv2.INTER_LINEAR
        tmpl_bgr = cv2.resize(src, (size, size), interpolation=interp)
        tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)
        cached = (tmpl_bgr, tmpl_gray)
        with self._lock:
            if self._cache_gen == gen_snap:
                if len(self._carousel_cache) >= 2048:
                    self._carousel_cache.clear()
                self._carousel_cache[ck] = cached
        return cached

    def _get_carousel_key_pools(self) -> Tuple[List[str], List[str], List[str]]:
        """Partition loaded item icons into (base_components, emblems, stage5_all) (thread-safe snapshot)."""
        with self._lock:
            tmpl_keys_set = set(self._templates.keys())
            all_keys = list(tmpl_keys_set)
            artifact_keys_snap = set(self._artifact_keys) | set(self._ARTIFACT_KEYS) | set(ARTIFACT_ITEM_KEYS)
        base_comps: List[str] = []
        emblems: List[str] = []
        s5p: List[str] = []
        seen_base: set[str] = set()
        seen_emb: set[str] = set()
        seen_s5p: set[str] = set()

        def _excluded(ik: str) -> bool:
            if ik in self._CAROUSEL_EXCLUDED_KEYS:
                return True
            return any(sub in ik for sub in self._CAROUSEL_EXCLUDED_SUBSTRS)

        # All 10 BASE_COMPONENTS_VI (incl. spatula & fryingpan)
        for k in BASE_COMPONENTS_VI.keys():
            if k in tmpl_keys_set and k not in seen_base:
                base_comps.append(k)
                seen_base.add(k)

        # Comp emblems
        for k in all_keys:
            if _excluded(k):
                continue
            if "emblem" in k and k not in seen_emb:
                emblems.append(k)
                seen_emb.add(k)

        # Stage 5+: ALL cached completed items + Emblems + Artifacts + Spatula/Pan
        for k in ITEM_ROLE_MAP.keys():
            if k in tmpl_keys_set and not _excluded(k) and k not in seen_s5p:
                s5p.append(k)
                seen_s5p.add(k)
        for k in ("spatula", "fryingpan"):
            if k in tmpl_keys_set and k not in seen_s5p:
                s5p.append(k)
                seen_s5p.add(k)
        for k in all_keys:
            if _excluded(k) or k in seen_s5p:
                continue
            if (
                "emblem" in k
                or k.startswith("artifact")
                or k in artifact_keys_snap
                or k not in BASE_COMPONENTS_VI
            ):
                s5p.append(k)
                seen_s5p.add(k)
        if not s5p:
            s5p = list(base_comps) + list(emblems)
        return base_comps, emblems, s5p

    @staticmethod
    def _classify_carousel_cost_ring(
        arena_bgr: np.ndarray,
        gx_local: float,
        gy_local: float,
        scale: float = 1.0,
    ) -> Optional[int]:
        """Classify champion pedestal ring cost tier {1..5} (or None) via elliptical ground collar Hue buckets."""
        if arena_bgr is None or arena_bgr.size == 0:
            return None
        ih, iw = arena_bgr.shape[:2]
        s = max(0.35, float(scale or 1.0))
        rx_out = max(6.0, 34.0 * s)
        ry_out = max(4.0, 22.0 * s)
        rx_in = max(3.0, 16.0 * s)
        ry_in = max(2.0, 10.0 * s)

        x0 = max(0, int(math.floor(gx_local - rx_out)))
        y0 = max(0, int(math.floor(gy_local - ry_out)))
        x1 = min(iw, int(math.ceil(gx_local + rx_out)) + 1)
        y1 = min(ih, int(math.ceil(gy_local + ry_out)) + 1)
        if (x1 - x0) < 6 or (y1 - y0) < 4:
            return None

        patch = arena_bgr[y0:y1, x0:x1]
        ph, pw = patch.shape[:2]
        yy, xx = np.ogrid[:ph, :pw]
        dx = (xx + x0) - gx_local
        dy = (yy + y0) - gy_local
        r_out_sq = (dx / rx_out) ** 2 + (dy / ry_out) ** 2
        r_in_sq = (dx / rx_in) ** 2 + (dy / ry_in) ** 2
        collar = (r_out_sq <= 1.0) & (r_in_sq >= 1.0)
        collar_px = int(np.count_nonzero(collar))
        if collar_px < 8:
            return None

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_v = hsv[:, :, 0][collar]
        s_v = hsv[:, :, 1][collar]
        v_v = hsv[:, :, 2][collar]

        bright = v_v >= 75
        if float(bright.mean()) < 0.04:
            return None

        colored = (s_v >= 70) & (v_v >= 80)
        colored_frac = float(colored.mean())
        if colored_frac >= 0.06:
            hues = h_v[colored]
            buckets = {
                5: int(np.count_nonzero((hues >= 14) & (hues <= 36))),   # Gold = 5-cost
                2: int(np.count_nonzero((hues >= 44) & (hues <= 85))),   # Green = 2-cost
                3: int(np.count_nonzero((hues >= 90) & (hues <= 125))),  # Blue = 3-cost
                4: int(np.count_nonzero((hues >= 126) & (hues <= 168))), # Purple = 4-cost
            }
            best_cost, best_cnt = max(buckets.items(), key=lambda kv: kv[1])
            if best_cnt >= max(8, int(len(hues) * 0.32)) and (best_cnt / float(collar_px)) >= 0.045:
                return best_cost

        gray_ring = (s_v <= 50) & (v_v >= 120) & (v_v <= 245)
        if float(gray_ring.mean()) >= 0.10:
            return 1
        return None

    @staticmethod
    def _measure_barrier_energy(
        arena_bgr: np.ndarray,
        pt_xy: Tuple[int, int],
        origin_xy: Tuple[int, int] = (0, 0),
        scale: float = 1.0,
        radius: Optional[int] = None,
    ) -> float:
        """Measure golden/cyan barrier glow + gradient energy in a local patch around screen point pt_xy."""
        if arena_bgr is None or arena_bgr.size == 0 or not pt_xy:
            return 0.0
        ih, iw = arena_bgr.shape[:2]
        s = max(0.35, float(scale or 1.0))
        rad = max(10, int(round(28.0 * s))) if radius is None else max(6, int(radius))
        px = int(round(pt_xy[0] - origin_xy[0]))
        py = int(round(pt_xy[1] - origin_xy[1]))
        x0 = max(0, px - rad)
        y0 = max(0, py - rad)
        x1 = min(iw, px + rad)
        y1 = min(ih, py + rad)
        if (x1 - x0) < 8 or (y1 - y0) < 8:
            return 0.0
        patch = arena_bgr[y0:y1, x0:x1]
        hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_p, s_p, v_p = hsv_p[:, :, 0], hsv_p[:, :, 1], hsv_p[:, :, 2]
        glow_mask = (
            (((h_p >= 12) & (h_p <= 42)) | ((h_p >= 78) & (h_p <= 125)))
            & (s_p >= 75)
            & (v_p >= 125)
        ) | ((v_p >= 225) & (s_p <= 85))
        glow_energy = float(glow_mask.mean()) * 100.0
        gx = cv2.Sobel(v_p, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(v_p, cv2.CV_32F, 0, 1, ksize=3)
        edge_energy = float(np.mean(np.hypot(gx, gy))) * 0.15
        return round(glow_energy + edge_energy, 3)

    @staticmethod
    def _has_carousel_dark_item_frame(
        src_bgr: np.ndarray,
        mx0: int,
        my0: int,
        tw_f: int,
        rim_pad: int,
    ) -> bool:
        """Verify dark UI item frame perimeter around a matched carousel icon (rejects bright floor FPs & track drift)."""
        fh, fw = src_bgr.shape[:2]
        rx0 = max(0, mx0 - rim_pad)
        ry0 = max(0, my0 - rim_pad)
        rx1 = min(fw, mx0 + tw_f + rim_pad)
        ry1 = min(fh, my0 + tw_f + rim_pad)
        rim_crop = src_bgr[ry0:ry1, rx0:rx1]
        if rim_crop.shape[0] < tw_f + 2 or rim_crop.shape[1] < tw_f + 2:
            return True
        rim_v = rim_crop.max(axis=2)
        rim_strips = [
            rim_v[: max(1, my0 - ry0), :].ravel(),
            rim_v[min(rim_v.shape[0] - 1, my0 - ry0 + tw_f) :, :].ravel(),
            rim_v[:, : max(1, mx0 - rx0)].ravel(),
            rim_v[:, min(rim_v.shape[1] - 1, mx0 - rx0 + tw_f) :].ravel(),
        ]
        rim_all = np.concatenate([st for st in rim_strips if st.size > 0])
        if rim_all.size == 0:
            return True
        return float((rim_all < 85).mean()) >= 0.12

    def _match_carousel_stage14(
        self,
        icon_ann_bgr: np.ndarray,
        ax0: int,
        ay0: int,
        arena_ox: int,
        arena_oy: int,
        cx_icon_a: float,
        cy_icon_a: float,
        rx: float,
        ry: float,
        s: float,
        cand_keys: List[str],
    ) -> List[Tuple[float, str, float, float]]:
        """Perspective multi-scale matching (capped ds<=448px coarse -> full-res {24,29,35}*s BGR verify >=0.65)."""
        full_h, full_w = icon_ann_bgr.shape[:2]
        # Audit Fix C3: cap downscaled annulus width <= 448px so OpenCV matchTemplate never crosses the 512px FFT cliff
        ds = min(0.75, 448.0 / max(1, full_w))
        ds_w = max(32, int(round(full_w * ds)))
        ds_h = max(32, int(round(full_h * ds)))
        ann_ds_gray = cv2.cvtColor(
            cv2.resize(icon_ann_bgr, (ds_w, ds_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

        cx_d = (cx_icon_a - ax0) * ds
        cy_d = (cy_icon_a - ay0) * ds
        rx_d = max(1.0, rx * ds)
        ry_d = max(1.0, ry * ds)

        # UE 5.7 Carousel floating item bubbles are uniform screen-space UI widgets (~23*s on BOTH upper & lower halves);
        # include f23 across the full annulus alongside perspective fallback scales {29, 35}*s.
        f23 = max(15, int(round(23.0 * s)))
        f29 = max(19, int(round(29.0 * s)))
        f35 = max(22, int(round(35.0 * s)))
        c17 = max(10, int(round(f23 * ds)))
        c22 = max(12, int(round(f29 * ds)))
        c26 = max(14, int(round(f35 * ds)))
        scale_specs = [
            (c17, f23, "full"),
            (c22, f29, "upper"),
            (c22, f29, "lower"),
            (c26, f35, "lower"),
        ]

        # Precompute & cache annulus inside_u8 masks per (full_w, full_h, s, cx_d, cy_d) under self._lock
        mask_key = (full_w, full_h, round(s, 3), int(round(cx_d)), int(round(cy_d)))
        with self._lock:
            cached_masks = self._carousel_mask_cache.get(mask_key)
            gen_snap = self._cache_gen
        if cached_masks is None:
            built_masks: List[Tuple[int, int, int, int, np.ndarray]] = []
            for tw_c, tw_f, half_mode in scale_specs:
                if tw_c >= ds_w - 2 or tw_c >= ds_h - 2 or tw_f >= full_w - 2 or tw_f >= full_h - 2:
                    continue
                if half_mode == "full":
                    sy0 = 0
                    sy1 = ds_h
                elif half_mode == "upper":
                    sy0 = 0
                    sy1 = min(ds_h, int(math.ceil(cy_d + 0.16 * ry_d)) + tw_c)
                else:
                    sy0 = max(0, int(math.floor(cy_d - 0.16 * ry_d)) - tw_c)
                    sy1 = ds_h
                if (sy1 - sy0) <= tw_c + 1:
                    continue
                rm_h = (sy1 - sy0) - tw_c + 1
                rm_w = ds_w - tw_c + 1
                yy, xx = np.ogrid[:rm_h, :rm_w]
                dx_n = ((xx + tw_c * 0.5) - cx_d) / rx_d
                dy_n = ((yy + sy0 + tw_c * 0.5) - cy_d) / ry_d
                r_sq = dx_n * dx_n + dy_n * dy_n
                # Tightened inner ring bound (0.70) excludes central carousel floor art while covering all 9 real ring items (rho~0.90..1.05)
                outside = (r_sq < (0.70 * 0.70)) | (r_sq > (1.35 * 1.35))
                if half_mode == "upper":
                    outside |= (dy_n > 0.16)
                elif half_mode == "lower":
                    outside |= (dy_n < -0.16)
                if not bool(outside.all()):
                    inside_u8 = (~outside).astype(np.uint8)
                    built_masks.append((tw_c, tw_f, sy0, sy1, inside_u8))
            cached_masks = built_masks
            with self._lock:
                if self._cache_gen == gen_snap:
                    if len(self._carousel_mask_cache) >= 32:
                        self._carousel_mask_cache.clear()
                    self._carousel_mask_cache[mask_key] = cached_masks

        scale_slices: List[Tuple[int, int, int, np.ndarray, np.ndarray]] = [
            (tw_c, tw_f, sy0, ann_ds_gray[sy0:sy1, :], inside_u8)
            for tw_c, tw_f, sy0, sy1, inside_u8 in cached_masks
        ]

        raw_hits: List[Tuple[float, str, float, float]] = []
        coarse_thresh = 0.54
        fine_thresh = 0.65
        fine_pad = max(3, int(round(3.5 * s)))
        rim_pad = max(3, int(round(4.0 * s)))

        for tw_c, tw_f, sy0, sub_g, inside_u8 in scale_slices:
            r_sup = max(3, tw_c // 2)
            for ik in cand_keys:
                c_pair = self._get_carousel_template(ik, tw_c)
                f_pair = self._get_carousel_template(ik, tw_f)
                if c_pair is None or f_pair is None:
                    continue
                _, tmpl_c_gray = c_pair
                tmpl_f_bgr, _ = f_pair

                res_g = cv2.matchTemplate(sub_g, tmpl_c_gray, cv2.TM_CCOEFF_NORMED)
                for _ in range(6):
                    _, max_g, _, max_loc_g = cv2.minMaxLoc(res_g, mask=inside_u8)
                    if max_g < coarse_thresh:
                        break
                    px, py = int(max_loc_g[0]), int(max_loc_g[1])
                    res_g[max(0, py - r_sup) : py + r_sup + 1, max(0, px - r_sup) : px + r_sup + 1] = -1.0

                    # Fast grayscale dynamic-range gate on coarse patch (rejects flat terrain gradients in ~2us)
                    c_patch = sub_g[py : py + tw_c, px : px + tw_c]
                    if int(c_patch.max()) - int(c_patch.min()) < 42:
                        continue

                    # Full-res BGR fine verify around coarse peak
                    fcx = (px + tw_c * 0.5) / ds
                    fcy = (py + sy0 + tw_c * 0.5) / ds
                    fx0 = max(0, int(math.floor(fcx - tw_f * 0.5)) - fine_pad)
                    fy0 = max(0, int(math.floor(fcy - tw_f * 0.5)) - fine_pad)
                    fx1 = min(full_w, int(math.ceil(fcx + tw_f * 0.5)) + fine_pad)
                    fy1 = min(full_h, int(math.ceil(fcy + tw_f * 0.5)) + fine_pad)
                    patch_f = icon_ann_bgr[fy0:fy1, fx0:fx1]
                    if patch_f.shape[0] < tw_f or patch_f.shape[1] < tw_f:
                        continue
                    res_b = cv2.matchTemplate(patch_f, tmpl_f_bgr, cv2.TM_CCOEFF_NORMED)
                    _, max_b, _, max_loc = cv2.minMaxLoc(res_b)
                    sc_val = float(max_b)
                    if sc_val >= fine_thresh:
                        # For medium-confidence hits (<0.82), verify dark UI item frame perimeter (rejects bright floor FPs)
                        if sc_val < 0.82 and not self._has_carousel_dark_item_frame(
                            icon_ann_bgr, fx0 + int(max_loc[0]), fy0 + int(max_loc[1]), tw_f, rim_pad
                        ):
                            continue
                        ix_abs = arena_ox + ax0 + fx0 + max_loc[0] + tw_f * 0.5
                        iy_abs = arena_oy + ay0 + fy0 + max_loc[1] + tw_f * 0.5
                        raw_hits.append((sc_val, ik, ix_abs, iy_abs))
        return raw_hits

    @staticmethod
    def _propose_carousel_bubbles(
        icon_ann_bgr: np.ndarray,
        cx_local: float,
        cy_local: float,
        rx: float,
        ry: float,
        s: float,
        max_proposals: int = 14,
    ) -> List[Tuple[int, int]]:
        """Fast Bubble Proposal on icon annulus via Sobel + HSV saturation mask + box filter (top 14 crops)."""
        fh, fw = icon_ann_bgr.shape[:2]
        if fh < 24 or fw < 24:
            return []
        ds = 0.5
        dw = max(24, int(round(fw * ds)))
        dh = max(24, int(round(fh * ds)))
        small = cv2.resize(icon_ann_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        sat_mask = ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 65)).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_norm = np.clip(np.hypot(gx, gy) / 180.0, 0.0, 1.0)
        sal = 0.55 * edge_norm + 0.45 * sat_mask

        k_sz = max(9, int(round(28.0 * s * ds)))
        if k_sz % 2 == 0:
            k_sz += 1
        resp = cv2.boxFilter(sal, ddepth=-1, ksize=(k_sz, k_sz), normalize=True)

        yy, xx = np.ogrid[:dh, :dw]
        dx_n = (xx - cx_local * ds) / max(1.0, rx * ds)
        dy_n = (yy - cy_local * ds) / max(1.0, ry * ds)
        r_sq = dx_n * dx_n + dy_n * dy_n
        resp[(r_sq < (0.68 * 0.68)) | (r_sq > (1.42 * 1.42))] = 0.0

        # Local maxima via 2D dilation + greedy NMS
        nms_k = max(7, int(round(24.0 * s * ds)))
        if nms_k % 2 == 0:
            nms_k += 1
        dil = cv2.dilate(resp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nms_k, nms_k)))
        is_peak = (resp >= dil - 1e-6) & (resp >= 0.08)
        pys, pxs = np.where(is_peak)
        if pys.size == 0:
            return []
        vals = resp[pys, pxs]
        order = np.argsort(vals)[::-1]
        min_d2 = (32.0 * s * ds) ** 2
        kept_ds: List[Tuple[int, int]] = []
        for idx_o in order:
            px, py = int(pxs[idx_o]), int(pys[idx_o])
            if any(((px - kx) ** 2 + (py - ky) ** 2) < min_d2 for kx, ky in kept_ds):
                continue
            kept_ds.append((px, py))
            if len(kept_ds) >= max_proposals:
                break

        return [
            (
                max(0, min(fw - 1, int(round(px / ds)))),
                max(0, min(fh - 1, int(round(py / ds)))),
            )
            for px, py in kept_ds
        ]

    def _get_carousel_vec16(self, ik: str) -> Optional[np.ndarray]:
        """Get cached zero-mean unit-norm 16x16 BGR float32 vector (768-D) for ultra-fast BLAS pre-screening."""
        with self._lock:
            vec = self._carousel_vec_cache.get(ik)
            if vec is not None:
                return vec
            src = self._carousel_raw_templates.get(ik)
            if src is None:
                src = self._templates.get(ik)
            gen_snap = self._cache_gen
        if src is None or src.size == 0:
            return None
        v = cv2.resize(src, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        v -= float(v.mean())
        nrm = float(np.linalg.norm(v))
        if nrm < 1e-5:
            return None
        v /= nrm
        with self._lock:
            if self._cache_gen == gen_snap:
                self._carousel_vec_cache[ik] = v
        return v

    def _classify_carousel_proposals(
        self,
        icon_ann_bgr: np.ndarray,
        proposals: List[Tuple[int, int]],
        ax0: int,
        ay0: int,
        arena_ox: int,
        arena_oy: int,
        cy_icon_local: float,
        s: float,
        cand_keys: List[str],
    ) -> List[Tuple[float, str, float, float]]:
        """Classify top bubble proposal crops at full-res (16x16 BGR BLAS shortlist -> full-res BGR verify >=0.65)."""
        if not proposals or not cand_keys:
            return []
        fh, fw = icon_ann_bgr.shape[:2]
        f23 = max(15, int(round(23.0 * s)))
        f29 = max(19, int(round(29.0 * s)))
        f35 = max(22, int(round(35.0 * s)))
        pad = max(8, int(round(9.0 * s)))
        rim_pad = max(3, int(round(4.0 * s)))
        fine_thresh = 0.65

        mat_key = tuple(cand_keys)
        with self._lock:
            cached_mat = self._carousel_tmpl_mat_cache.get(mat_key)
            gen_snap = self._cache_gen
        if cached_mat is None:
            valid_keys: List[str] = []
            vec_rows: List[np.ndarray] = []
            for ik in cand_keys:
                v = self._get_carousel_vec16(ik)
                if v is not None:
                    valid_keys.append(ik)
                    vec_rows.append(v)
            if not valid_keys:
                return []
            tmpl_mat = np.stack(vec_rows, axis=1)  # (768, N)
            with self._lock:
                if self._cache_gen == gen_snap:
                    if len(self._carousel_tmpl_mat_cache) >= 16:
                        self._carousel_tmpl_mat_cache.clear()
                    self._carousel_tmpl_mat_cache[mat_key] = (valid_keys, tmpl_mat)
        else:
            valid_keys, tmpl_mat = cached_mat
        n_cands = len(valid_keys)
        top_k = min(5, n_cands)
        shift_px = max(3, int(round(5.0 * s)))
        offsets = (
            (0, 0),
            (-shift_px, 0), (shift_px, 0), (0, -shift_px), (0, shift_px),
            (-shift_px, -shift_px), (shift_px, -shift_px), (-shift_px, shift_px), (shift_px, shift_px),
        )

        hits: List[Tuple[float, str, float, float]] = []
        for pcx, pcy in proposals:
            is_upper = pcy <= cy_icon_local
            scales = (f23, f29) if is_upper else (f23, f29, f35)
            nom_sz = int(round((24.0 if is_upper else 26.0) * s))
            half_nom = max(8, nom_sz // 2)

            # 1) Fast 3x3 shift-tolerant 16x16 BGR BLAS shortlist across all templates (<0.1ms/proposal)
            if n_cands > top_k:
                q_vecs: List[np.ndarray] = []
                for ox, oy in offsets:
                    qx0 = pcx + ox - half_nom
                    qy0 = pcy + oy - half_nom
                    qx1 = qx0 + nom_sz
                    qy1 = qy0 + nom_sz
                    if qx0 < 0 or qy0 < 0 or qx1 > fw or qy1 > fh:
                        continue
                    q = cv2.resize(icon_ann_bgr[qy0:qy1, qx0:qx1], (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                    q -= float(q.mean())
                    qn = float(np.linalg.norm(q))
                    if qn > 1e-5:
                        q_vecs.append(q / qn)
                if not q_vecs:
                    continue
                sims = np.stack(q_vecs, axis=0) @ tmpl_mat  # (K_shifts, N)
                max_sims = sims.max(axis=0)
                if float(max_sims.max()) < 0.30:
                    continue
                top_idx = np.argpartition(max_sims, -top_k)[-top_k:]
                top_idx = top_idx[np.argsort(max_sims[top_idx])[::-1]]
                shortlist_keys = [valid_keys[int(i)] for i in top_idx if float(max_sims[int(i)]) >= 0.28]
            else:
                shortlist_keys = valid_keys

            # 2) Exact full-res 3-channel BGR matchTemplate verify (>= 0.65) with dark UI frame gate & >= 0.84 early-exit
            max_tw = max(scales)
            half = max_tw // 2 + pad
            x0 = max(0, pcx - half)
            y0 = max(0, pcy - half)
            x1 = min(fw, pcx + half + 1)
            y1 = min(fh, pcy + half + 1)
            patch_bgr = icon_ann_bgr[y0:y1, x0:x1]
            if patch_bgr.shape[0] < min(scales) or patch_bgr.shape[1] < min(scales):
                continue

            best_sc = 0.0
            best_hit: Optional[Tuple[float, str, float, float]] = None
            early_done = False
            for ik in shortlist_keys:
                for tw_f in scales:
                    if patch_bgr.shape[0] < tw_f or patch_bgr.shape[1] < tw_f:
                        continue
                    pair = self._get_carousel_template(ik, tw_f)
                    if pair is None:
                        continue
                    tmpl_bgr, _ = pair
                    res_b = cv2.matchTemplate(patch_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
                    _, max_b, _, max_loc = cv2.minMaxLoc(res_b)
                    sc_val = float(max_b)
                    if sc_val >= fine_thresh and sc_val > best_sc:
                        mx0 = x0 + int(max_loc[0])
                        my0 = y0 + int(max_loc[1])
                        if sc_val < 0.82 and not self._has_carousel_dark_item_frame(
                            icon_ann_bgr, mx0, my0, tw_f, rim_pad
                        ):
                            continue
                        best_sc = sc_val
                        ix_abs = arena_ox + ax0 + mx0 + tw_f * 0.5
                        iy_abs = arena_oy + ay0 + my0 + tw_f * 0.5
                        best_hit = (sc_val, ik, ix_abs, iy_abs)
                        if sc_val >= 0.84:
                            early_done = True
                            break
                if early_done:
                    break
            if best_hit is not None:
                hits.append(best_hit)
        return hits

    def _verify_predicted_carousel_tracks(
        self,
        arena_bgr: np.ndarray,
        arena_ox: int,
        arena_oy: int,
        cy_icon_a: float,
        s: float,
        predicted_tracks: List[Dict[str, Any]],
    ) -> List[Tuple[float, str, float, float]]:
        """Fast local 64*s x 64*s BGR patch verification around predicted track icon positions (~5-8ms total)."""
        ah, aw = arena_bgr.shape[:2]
        f23 = max(15, int(round(23.0 * s)))
        f29 = max(19, int(round(29.0 * s)))
        f35 = max(22, int(round(35.0 * s)))
        half_p = max(20, int(round(32.0 * s)))
        rim_pad = max(3, int(round(4.0 * s)))
        fine_thresh = 0.65

        confirmed: List[Tuple[float, str, float, float]] = []
        for tr in predicted_tracks:
            if not isinstance(tr, dict):
                continue
            ik = str(tr.get("key") or tr.get("item_key") or "").strip().lower()
            if not ik:
                continue
            icon_xy = tr.get("icon_xy")
            if icon_xy is not None and len(icon_xy) >= 2:
                ix_pred, iy_pred = float(icon_xy[0]), float(icon_xy[1])
            elif "x" in tr and "y" in tr:
                ix_pred, iy_pred = float(tr["x"]), float(tr["y"])
            elif tr.get("xy") is not None and len(tr["xy"]) >= 2:
                ix_pred = float(tr["xy"][0])
                iy_pred = float(tr["xy"][1]) - 58.0 * s
            else:
                continue

            lx = ix_pred - arena_ox
            ly = iy_pred - arena_oy
            x0 = max(0, int(math.floor(lx)) - half_p)
            y0 = max(0, int(math.floor(ly)) - half_p)
            x1 = min(aw, int(math.ceil(lx)) + half_p)
            y1 = min(ah, int(math.ceil(ly)) + half_p)
            patch_bgr = arena_bgr[y0:y1, x0:x1]
            scales = (f23, f29) if ly <= cy_icon_a else (f23, f29, f35)
            if patch_bgr.shape[0] < min(scales) or patch_bgr.shape[1] < min(scales):
                continue

            best_sc = 0.0
            best_hit: Optional[Tuple[float, str, float, float]] = None
            for tw_f in scales:
                if patch_bgr.shape[0] < tw_f or patch_bgr.shape[1] < tw_f:
                    continue
                pair = self._get_carousel_template(ik, tw_f)
                if pair is None:
                    continue
                tmpl_bgr, _ = pair
                res_b = cv2.matchTemplate(patch_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
                _, max_b, _, max_loc = cv2.minMaxLoc(res_b)
                sc_val = float(max_b)
                if sc_val >= fine_thresh and sc_val > best_sc:
                    mx0 = x0 + int(max_loc[0])
                    my0 = y0 + int(max_loc[1])
                    matched_crop = arena_bgr[my0 : my0 + tw_f, mx0 : mx0 + tw_f]
                    if matched_crop.size == 0 or float(matched_crop.std()) < 14.0:
                        continue
                    if sc_val < 0.82 and not self._has_carousel_dark_item_frame(
                        arena_bgr, mx0, my0, tw_f, rim_pad
                    ):
                        continue
                    best_sc = sc_val
                    ix_abs = arena_ox + mx0 + tw_f * 0.5
                    iy_abs = arena_oy + my0 + tw_f * 0.5
                    best_hit = (sc_val, ik, ix_abs, iy_abs)
                    if sc_val >= 0.84:
                        break
            if best_hit is not None:
                confirmed.append(best_hit)
        return confirmed

    def scan_carousel_ring(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        stage_num: int = 2,
        arena_origin: Optional[Tuple[int, int]] = None,
        my_hp: Optional[int] = 100,
        colorblind_fallback: bool = False,
        predicted_tracks: Optional[List[Dict[str, Any]]] = None,
        scan_emblems: bool = True,
    ) -> Dict[str, Any]:
        """Scan Carousel arena (full-window OR cropped carousel_arena_rect) for Tacticians, items & cost rings."""
        default_res: Dict[str, Any] = {
            "center_xy": (960, 410),
            "ring_radii": (225.0, 142.0),
            "tactician_xy": None,
            "ally_candidates": [],
            "enemy_tacticians_xy": [],
            "items": [],
            "barrier_energy_patch_fn": lambda _xy, radius=None: 0.0,
        }
        if win_bgr is None or win_bgr.size == 0 or not win:
            return default_res

        ih, iw = win_bgr.shape[:2]
        win_left = int(win.get("left", 0))
        win_top = int(win.get("top", 0))
        win_w = int(win.get("width") or iw)
        win_h = int(win.get("height") or ih)
        win_right = win_left + win_w
        s = float(win.get("scale") or (win_h / 1080.0))
        cx = float(win.get("cx", win_left + win_w / 2.0))
        # Calibrated on live UE 5.7 1920x1200 Carousel (icon ring cy_icon=352*s=391px, rx=225*s=250px, ry=142*s=158px)
        cy_ground = win_top + 410.0 * s
        cy_icon = cy_ground - 58.0 * s
        rx = 225.0 * s
        ry = 142.0 * s
        center_xy = (int(round(cx)), int(round(cy_ground)))
        ring_radii = (round(float(rx), 2), round(float(ry), 2))

        if arena_origin is not None:
            arena = win_bgr
            arena_ox = int(arena_origin[0])
            arena_oy = int(arena_origin[1])
        else:
            car_rect = win.get("carousel_arena_rect")
            if isinstance(car_rect, (list, tuple)) and len(car_rect) >= 4:
                x0 = max(0, int(car_rect[0]) - win_left)
                # Extend top border to ~62*s (safely below top Stage/Timer HUD) so top-cage Tacticians are captured
                y0_car = max(0, int(car_rect[1]) - win_top)
                y0 = min(y0_car, max(0, int(round(62.0 * s))))
                x1 = min(iw, x0 + int(car_rect[2]))
                y1 = min(ih, y0_car + int(car_rect[3]))
            else:
                x0 = max(0, int(round((cx - 620.0 * s) - win_left)))
                y0 = max(0, int(round((win_top + 62.0 * s) - win_top)))
                x1 = min(iw, int(round((cx + 620.0 * s) - win_left)))
                y1 = min(ih, int(round((win_top + 920.0 * s) - win_top)))
            if (x1 - x0) < 64 or (y1 - y0) < 64:
                default_res["center_xy"] = center_xy
                default_res["ring_radii"] = ring_radii
                return default_res
            arena = win_bgr[y0:y1, x0:x1]
            arena_ox = win_left + x0
            arena_oy = win_top + y0

        ah, aw = arena.shape[:2]
        if ah < 64 or aw < 64:
            default_res["center_xy"] = center_xy
            default_res["ring_radii"] = ring_radii
            return default_res

        def _barrier_energy_fn(pt_xy: Tuple[int, int], radius: Optional[int] = None) -> float:
            return ItemBenchScanner._measure_barrier_energy(
                arena, pt_xy, origin_xy=(arena_ox, arena_oy), scale=s, radius=radius
            )

        # Full-res (ds=1.0) HP-invariant Ally & Enemy Tactician detection (multi-monitor relative coords)
        tac_res = BoardVisionScanner.detect_carousel_tacticians(
            arena,
            origin_x=arena_ox,
            origin_y=arena_oy,
            scale=s,
            my_hp=my_hp,
            colorblind_fallback=colorblind_fallback,
            win_right=win_right,
            win_left=win_left,
            win_top=win_top,
        )
        tac_xy = tac_res["ally_xy"]
        ally_candidates = tac_res["ally_candidates"]
        enemy_tacticians_xy = tac_res["enemies_xy"]

        with self._lock:
            has_templates = bool(self._templates)
        if not has_templates:
            return {
                "center_xy": center_xy,
                "ring_radii": ring_radii,
                "tactician_xy": tac_xy,
                "ally_candidates": ally_candidates,
                "enemy_tacticians_xy": enemy_tacticians_xy,
                "items": [],
                "barrier_energy_patch_fn": _barrier_energy_fn,
            }

        cx_icon_a = cx - arena_ox
        cy_icon_a = cy_icon - arena_oy
        max_tw_f = max(22, int(round(35.0 * s)))
        # Tight annulus bbox around floating item icons
        pad_ann = (max_tw_f // 2) + max(4, int(round(4.0 * s)))
        ax0 = max(0, int(math.floor(cx_icon_a - rx * 1.30)) - pad_ann)
        ay0 = max(0, int(math.floor(cy_icon_a - ry * 1.32)) - pad_ann)
        ax1 = min(aw, int(math.ceil(cx_icon_a + rx * 1.30)) + pad_ann)
        ay1 = min(ah, int(math.ceil(cy_icon_a + ry * 1.32)) + pad_ann)
        icon_ann_bgr = arena[ay0:ay1, ax0:ax1]

        raw_hits: List[Tuple[float, str, float, float]] = []
        used_fast_tracks = False
        if predicted_tracks and len(predicted_tracks) >= 6:
            fast_hits = self._verify_predicted_carousel_tracks(
                arena, arena_ox, arena_oy, cy_icon_a, s, predicted_tracks
            )
            if len(fast_hits) >= 5:
                raw_hits = fast_hits
                used_fast_tracks = True

        if not used_fast_tracks and icon_ann_bgr.shape[0] >= max_tw_f + 4 and icon_ann_bgr.shape[1] >= max_tw_f + 4:
            base_keys, emblem_keys, s5p_keys = self._get_carousel_key_pools()
            if stage_num <= 4:
                raw_hits = self._match_carousel_stage14(
                    icon_ann_bgr, ax0, ay0, arena_ox, arena_oy, cx_icon_a, cy_icon_a, rx, ry, s, base_keys
                )

                def _count_distinct(hits_list: List[Tuple[float, str, float, float]]) -> int:
                    tmp_r2 = (42.0 * s) ** 2
                    tmp_kept: List[Tuple[float, float]] = []
                    for _, _, hx, hy in sorted(hits_list, key=lambda t: t[0], reverse=True):
                        if all(((hx - kx) ** 2 + (hy - ky) ** 2) >= tmp_r2 for kx, ky in tmp_kept):
                            tmp_kept.append((hx, hy))
                    return len(tmp_kept)

                props_cached: Optional[List[Tuple[int, int]]] = None
                # Audit Fix C3: skip 21-emblem bubble scan on Stage 1 (base components only),
                # skip on Stage 2-4 when scan_emblems=False and >=6 distinct base components already matched,
                # and skip proposals already confidently matched (>=0.78) by a base component.
                skip_emblem_scan = (not scan_emblems) and (_count_distinct(raw_hits) >= 6)
                if emblem_keys and stage_num >= 2 and not skip_emblem_scan:
                    props_cached = self._propose_carousel_bubbles(
                        icon_ann_bgr, cx_icon_a - ax0, cy_icon_a - ay0, rx, ry, s, max_proposals=14
                    )
                    strong_base_pts = [(hx, hy) for sc_v, _ik, hx, hy in raw_hits if sc_v >= 0.78]
                    skip_r2 = (26.0 * s) ** 2
                    emblem_props = [
                        (pcx, pcy)
                        for pcx, pcy in props_cached
                        if not any(
                            ((arena_ox + ax0 + pcx - bx) ** 2 + (arena_oy + ay0 + pcy - by) ** 2) < skip_r2
                            for bx, by in strong_base_pts
                        )
                    ]
                    if emblem_props:
                        raw_hits.extend(
                            self._classify_carousel_proposals(
                                icon_ann_bgr, emblem_props, ax0, ay0, arena_ox, arena_oy, cy_icon_a - ay0, s, emblem_keys
                            )
                        )
                # Stage 4 auto-fallback: if < 3 distinct hits (e.g. completed/emblem/artifact carousel), classify via Stage 5+ pool on same frame
                if stage_num == 4 and _count_distinct(raw_hits) < 3:
                    props = props_cached if props_cached is not None else self._propose_carousel_bubbles(
                        icon_ann_bgr, cx_icon_a - ax0, cy_icon_a - ay0, rx, ry, s, max_proposals=14
                    )
                    raw_hits.extend(
                        self._classify_carousel_proposals(
                            icon_ann_bgr, props, ax0, ay0, arena_ox, arena_oy, cy_icon_a - ay0, s, s5p_keys
                        )
                    )
            else:
                props = self._propose_carousel_bubbles(
                    icon_ann_bgr, cx_icon_a - ax0, cy_icon_a - ay0, rx, ry, s, max_proposals=14
                )
                raw_hits = self._classify_carousel_proposals(
                    icon_ann_bgr, props, ax0, ay0, arena_ox, arena_oy, cy_icon_a - ay0, s, s5p_keys
                )

        # Non-Maximum Suppression across all items (radius = 42 * s)
        raw_hits.sort(key=lambda t: t[0], reverse=True)
        nms_r2 = (42.0 * s) ** 2
        kept: List[Tuple[float, str, float, float]] = []
        for sc_val, ik, ix_abs, iy_abs in raw_hits:
            if any(((ix_abs - kx) ** 2 + (iy_abs - ky) ** 2) < nms_r2 for _, _, kx, ky in kept):
                continue
            kept.append((sc_val, ik, ix_abs, iy_abs))
            if len(kept) >= 12:
                break

        items_out: List[Dict[str, Any]] = []
        for sc_val, ik, ix_abs, iy_abs in kept:
            gx_abs = ix_abs
            gy_abs = iy_abs + 58.0 * s
            champ_cost = self._classify_carousel_cost_ring(
                arena, gx_abs - arena_ox, gy_abs - arena_oy, scale=s
            )
            items_out.append({
                "key": ik,
                "score": round(float(sc_val), 3),
                "xy": (int(round(gx_abs)), int(round(gy_abs))),
                "icon_xy": (int(round(ix_abs)), int(round(iy_abs))),
                "champ_cost": champ_cost,
            })

        return {
            "center_xy": center_xy,
            "ring_radii": ring_radii,
            "tactician_xy": tac_xy,
            "ally_candidates": ally_candidates,
            "enemy_tacticians_xy": enemy_tacticians_xy,
            "items": items_out,
            "barrier_energy_patch_fn": _barrier_energy_fn,
        }


class AugmentModalScanner:
    """UE 5.7 3-Augment Modal Vision Scanner: dynamic card border refinement, tier, reroll & title OCR."""

    @staticmethod
    def _build_nominal_cards(
        win_left: int,
        win_top: int,
        win_w: int,
        win_h: int,
        hud_scale: float,
    ) -> List[Dict[str, Any]]:
        """Fallback nominal UE 5.7 Augment card coordinates matching TFTAutoROI.compute_augment_cards."""
        s = max(0.4, float(hud_scale))
        cx = win_left + win_w / 2.0
        modal_cy = win_top + win_h * (535.0 / 1080.0)
        gold_wide_top = int(round((win_top + win_h) - (1080.0 - 876.0) * s))
        cards: List[Dict[str, Any]] = []
        for idx, dx in enumerate((-430.0, 0.0, 430.0)):
            card_cx = cx + dx * s
            card_x = int(round(card_cx - 170.0 * s))
            card_y = int(round(modal_cy - 260.0 * s))
            card_w = max(1, int(round(340.0 * s)))
            card_h = max(1, int(round(520.0 * s)))
            cards.append(
                AugmentModalScanner._rebuild_card_dict(
                    idx, card_x, card_y, card_w, card_h, s, gold_wide_top=gold_wide_top
                )
            )
        return cards

    @staticmethod
    def _rebuild_card_dict(
        idx: int,
        abs_x: int,
        abs_y: int,
        w: int,
        h: int,
        hud_scale: float,
        gold_wide_top: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Rebuild all derived sub-rectangles & click points from a refined card_rect."""
        s = max(0.4, float(hud_scale))
        s_card = max(0.4, float(h) / 520.0)
        card_cx = abs_x + w * 0.5
        card_bottom = abs_y + h
        reroll_y = int(round(card_bottom + 52.0 * s))
        reroll_h = max(1, int(round(44.0 * s)))
        reroll_pt_y = int(round(card_bottom + 74.0 * s))
        if int(idx) == 1 and gold_wide_top is not None:
            max_mid_bottom = int(gold_wide_top) - 1
            if reroll_y + reroll_h > max_mid_bottom:
                reroll_h = max(12, max_mid_bottom - reroll_y)
                reroll_pt_y = min(reroll_pt_y, reroll_y + max(1, reroll_h // 2))
        return {
            "index": int(idx),
            "card_rect": [int(abs_x), int(abs_y), int(w), int(h)],
            "icon_rect": [
                int(round(card_cx - 88.0 * s_card)),
                int(round(abs_y + 70.0 * s_card)),
                max(1, int(round(176.0 * s_card))),
                max(1, int(round(152.0 * s_card))),
            ],
            "title_search_rect": [
                int(round(card_cx - 128.0 * s_card)),
                int(round(abs_y + 242.0 * s_card)),
                max(1, int(round(256.0 * s_card))),
                max(1, int(round(84.0 * s_card))),
            ],
            "title_rect": [
                int(round(card_cx - 126.0 * s_card)),
                int(round(abs_y + 258.0 * s_card)),
                max(1, int(round(252.0 * s_card))),
                max(1, int(round(56.0 * s_card))),
            ],
            "reroll_rect": [
                int(round(card_cx - 56.0 * s)),
                reroll_y,
                max(1, int(round(112.0 * s))),
                reroll_h,
            ],
            "click_pt": (int(round(card_cx)), int(round(abs_y + h * 0.5))),
            "reroll_pt": (int(round(card_cx)), reroll_pt_y),
        }

    @staticmethod
    def _eval_card_interior(v_card: np.ndarray) -> Tuple[float, float, float]:
        """Measure interior median(V), dark-margin median(V), and dark-margin std(V) on a card body."""
        ch, cw = v_card.shape[:2]
        if ch < 20 or cw < 20:
            return 255.0, 255.0, 255.0
        inner = v_card[int(ch * 0.08) : int(ch * 0.92), int(cw * 0.08) : int(cw * 0.92)]
        inner_med = float(np.median(inner)) if inner.size > 0 else 255.0

        # Sample smooth dark backdrop zones (avoiding center icon & title/desc text)
        left_strip = v_card[int(ch * 0.10) : int(ch * 0.90), int(cw * 0.07) : max(int(cw * 0.07) + 1, int(cw * 0.17))]
        right_strip = v_card[int(ch * 0.10) : int(ch * 0.90), int(cw * 0.83) : max(int(cw * 0.83) + 1, int(cw * 0.93))]
        top_l = v_card[int(ch * 0.08) : int(ch * 0.24), int(cw * 0.08) : int(cw * 0.28)]
        top_r = v_card[int(ch * 0.08) : int(ch * 0.24), int(cw * 0.72) : int(cw * 0.92)]
        bot_band = v_card[int(ch * 0.78) : int(ch * 0.93), int(cw * 0.10) : int(cw * 0.90)]
        parts = [p.ravel() for p in (left_strip, right_strip, top_l, top_r, bot_band) if p.size > 0]
        if not parts:
            return inner_med, inner_med, 255.0
        margins = np.concatenate(parts)
        return inner_med, float(np.median(margins)), float(margins.std())

    @staticmethod
    def refine_card_geometries(
        win_bgr: np.ndarray,
        win_left: int,
        win_top: int,
        nominal_cards: List[Dict[str, Any]],
        hud_scale: float = 1.0,
        log_modal_open: bool = False,
    ) -> Tuple[bool, List[Dict[str, Any]], float]:
        """Verify 3 symmetric dark modal cards and refine horizontal/vertical bounds (±35px drift)."""
        if win_bgr is None or win_bgr.size == 0 or not nominal_cards or len(nominal_cards) != 3:
            return False, list(nominal_cards or []), 0.0

        ih, iw = win_bgr.shape[:2]
        s = max(0.4, float(hud_scale or 1.0))
        max_shift = max(12, int(round(35.0 * s)))
        rim_t = max(2, int(round(3.5 * s)))
        in_off = max(4, int(round(7.0 * s)))
        in_w = max(10, int(round(18.0 * s)))

        # Normalize nominal cards into relative rectangles and clean fallback dicts
        gold_wide_top = int(round((win_top + ih) - (1080.0 - 876.0) * s))
        nom_rects: List[Tuple[int, int, int, int, int]] = []
        nom_clean: List[Dict[str, Any]] = []
        for i, card in enumerate(nominal_cards):
            idx = int(card.get("index", i))
            cr = card.get("card_rect") or []
            if len(cr) < 4:
                return False, list(nominal_cards), 0.0
            rx = int(cr[0]) - int(win_left)
            ry = int(cr[1]) - int(win_top)
            rw = max(24, int(cr[2]))
            rh = max(40, int(cr[3]))
            nom_rects.append((idx, rx, ry, rw, rh))
            nom_clean.append(
                AugmentModalScanner._rebuild_card_dict(
                    idx, int(cr[0]), int(cr[1]), rw, rh, s, gold_wide_top=gold_wide_top
                )
            )

        # Convert a single bounding box around all 3 cards (+search margin) to HSV once
        pad_roi = max_shift + in_off + in_w + 8
        bx0 = max(0, min(r[1] for r in nom_rects) - pad_roi)
        by0 = max(0, min(r[2] for r in nom_rects) - pad_roi)
        bx1 = min(iw, max(r[1] + r[3] for r in nom_rects) + pad_roi)
        by1 = min(ih, max(r[2] + r[4] for r in nom_rects) + pad_roi)
        if bx1 - bx0 < 60 or by1 - by0 < 60:
            return (True, nom_clean, 0.40) if log_modal_open else (False, nom_clean, 0.0)

        hsv_roi = cv2.cvtColor(win_bgr[by0:by1, bx0:bx1], cv2.COLOR_BGR2HSV)
        v_roi = hsv_roi[:, :, 2]
        rim_mask_roi = (v_roi >= 115).astype(np.float32)
        dark_mask_roi = (v_roi < 95).astype(np.float32)
        v_f_roi = v_roi.astype(np.float32) / 255.0
        rh_roi, rw_roi = v_roi.shape[:2]

        refined_rel: List[Tuple[int, int, int, int, int, float, bool]] = []
        for idx, nx0, ny0, nw, nh in nom_rects:
            # Map nominal rect into hsv_roi coordinates
            lx0 = nx0 - bx0
            ly0 = ny0 - by0
            lx1 = lx0 + nw
            ly1 = ly0 + nh

            # --- Step A: Horizontal edge refinement using safe inner vertical band [18%..82%] ---
            ym0 = max(0, min(rh_roi - 2, ly0 + int(round(nh * 0.18))))
            ym1 = max(ym0 + 2, min(rh_roi, ly0 + int(round(nh * 0.82))))
            col_rim = rim_mask_roi[ym0:ym1, :].mean(axis=0)
            col_dark = dark_mask_roi[ym0:ym1, :].mean(axis=0)
            col_v = v_f_roi[ym0:ym1, :].mean(axis=0)

            best_l, best_l_sc, best_l_rim = lx0, -1e9, 0.0
            l_lo = max(1, lx0 - max_shift)
            l_hi = min(rw_roi - in_off - in_w - 2, lx0 + max_shift)
            for x in range(l_lo, l_hi + 1):
                r_sc = float(col_rim[x : min(rw_roi, x + rim_t)].mean())
                d_sc = float(col_dark[x + in_off : min(rw_roi, x + in_off + in_w)].mean())
                rise = max(0.0, float(col_v[x] - col_v[x - 1]))
                prior = 0.03 * abs(x - lx0) / max(1.0, float(max_shift))
                sc_val = 0.55 * r_sc + 0.30 * d_sc + 0.15 * rise - prior
                if sc_val > best_l_sc:
                    best_l_sc = sc_val
                    best_l = x
                    best_l_rim = r_sc

            best_r, best_r_sc, best_r_rim = lx1, -1e9, 0.0
            r_lo = max(in_off + in_w + 2, lx1 - max_shift)
            r_hi = min(rw_roi - 2, lx1 + max_shift)
            for x in range(r_lo, r_hi + 1):
                r_sc = float(col_rim[max(0, x - rim_t) : x].mean())
                d_sc = float(col_dark[max(0, x - in_off - in_w) : max(1, x - in_off)].mean())
                rise = max(0.0, float(col_v[max(0, x - 1)] - col_v[min(rw_roi - 1, x)]))
                prior = 0.03 * abs(x - lx1) / max(1.0, float(max_shift))
                sc_val = 0.55 * r_sc + 0.30 * d_sc + 0.15 * rise - prior
                if sc_val > best_r_sc:
                    best_r_sc = sc_val
                    best_r = x
                    best_r_rim = r_sc

            use_x = (
                best_l_rim >= 0.28
                and best_r_rim >= 0.28
                and (0.86 * nw <= (best_r - best_l) <= 1.14 * nw)
            )
            if use_x:
                fx0, fx1 = best_l, best_r
            elif best_l_rim >= 0.38 and best_l_rim > best_r_rim:
                shift_x = best_l - lx0
                fx0, fx1 = lx0 + shift_x, lx1 + shift_x
            elif best_r_rim >= 0.38:
                shift_x = best_r - lx1
                fx0, fx1 = lx0 + shift_x, lx1 + shift_x
            else:
                fx0, fx1 = lx0, lx1

            fx0 = max(0, min(rw_roi - 20, fx0))
            fx1 = max(fx0 + 20, min(rw_roi, fx1))
            fw = fx1 - fx0

            # --- Step B: Vertical edge refinement using refined [fx0, fx1] ---
            xm0 = max(0, fx0 + int(round(fw * 0.10)))
            xm1 = max(xm0 + 2, fx1 - int(round(fw * 0.10)))
            row_rim = rim_mask_roi[:, xm0:xm1].mean(axis=1)
            row_v = v_f_roi[:, xm0:xm1].mean(axis=1)
            # Upper corner strips avoid the centered icon when checking dark interior below top border
            cl0, cl1 = max(0, fx0 + int(round(fw * 0.08))), max(1, fx0 + int(round(fw * 0.25)))
            cr0, cr1 = max(0, fx0 + int(round(fw * 0.75))), max(1, fx0 + int(round(fw * 0.92)))
            row_dark_top = 0.5 * (
                dark_mask_roi[:, cl0:cl1].mean(axis=1) + dark_mask_roi[:, cr0:cr1].mean(axis=1)
            )
            row_dark_bot = dark_mask_roi[:, xm0:xm1].mean(axis=1)

            best_t, best_t_sc, best_t_rim = ly0, -1e9, 0.0
            t_lo = max(1, ly0 - max_shift)
            t_hi = min(rh_roi - in_off - in_w - 2, ly0 + max_shift)
            for y in range(t_lo, t_hi + 1):
                r_sc = float(row_rim[y : min(rh_roi, y + rim_t)].mean())
                d_sc = float(row_dark_top[y + in_off : min(rh_roi, y + in_off + in_w)].mean())
                rise = max(0.0, float(row_v[y] - row_v[y - 1]))
                prior = 0.03 * abs(y - ly0) / max(1.0, float(max_shift))
                sc_val = 0.55 * r_sc + 0.30 * d_sc + 0.15 * rise - prior
                if sc_val > best_t_sc:
                    best_t_sc = sc_val
                    best_t = y
                    best_t_rim = r_sc

            best_b, best_b_sc, best_b_rim = ly1, -1e9, 0.0
            b_lo = max(in_off + in_w + 2, ly1 - max_shift)
            b_hi = min(rh_roi - 2, ly1 + max_shift)
            for y in range(b_lo, b_hi + 1):
                r_sc = float(row_rim[max(0, y - rim_t) : y].mean())
                d_sc = float(row_dark_bot[max(0, y - in_off - in_w) : max(1, y - in_off)].mean())
                rise = max(0.0, float(row_v[max(0, y - 1)] - row_v[min(rh_roi - 1, y)]))
                prior = 0.03 * abs(y - ly1) / max(1.0, float(max_shift))
                sc_val = 0.55 * r_sc + 0.30 * d_sc + 0.15 * rise - prior
                if sc_val > best_b_sc:
                    best_b_sc = sc_val
                    best_b = y
                    best_b_rim = r_sc

            use_y = (
                best_t_rim >= 0.28
                and best_b_rim >= 0.28
                and (0.86 * nh <= (best_b - best_t) <= 1.14 * nh)
            )
            if use_y:
                fy0, fy1 = best_t, best_b
            elif best_t_rim >= 0.38 and best_t_rim > best_b_rim:
                shift_y = best_t - ly0
                fy0, fy1 = ly0 + shift_y, ly1 + shift_y
            elif best_b_rim >= 0.38:
                shift_y = best_b - ly1
                fy0, fy1 = ly0 + shift_y, ly1 + shift_y
            else:
                fy0, fy1 = ly0, ly1

            fy0 = max(0, min(rh_roi - 32, fy0))
            fy1 = max(fy0 + 32, min(rh_roi, fy1))
            edge_rim_avg = 0.25 * (best_l_rim + best_r_rim + best_t_rim + best_b_rim)
            has_strong_border = (best_l_rim >= 0.28 or best_r_rim >= 0.28) and (best_t_rim >= 0.28 or best_b_rim >= 0.28)
            refined_rel.append((idx, fx0 + bx0, fy0 + by0, fx1 - fx0, fy1 - fy0, edge_rim_avg, has_strong_border))

        # Harmonize Y bounds if >=2 cards have strong border locks and agree closely
        strong_y = [(r[2], r[2] + r[4]) for r in refined_rel if r[6]]
        if len(strong_y) >= 2:
            med_yt = int(round(float(np.median([p[0] for p in strong_y]))))
            med_yb = int(round(float(np.median([p[1] for p in strong_y]))))
            if med_yb - med_yt >= 32:
                harmonized: List[Tuple[int, int, int, int, int, float, bool]] = []
                for idx, rx, ry, rw, rh, erim, strong in refined_rel:
                    if not strong:
                        ry = max(0, min(ih - 32, med_yt))
                        rh = max(32, min(ih - ry, med_yb - ry))
                    harmonized.append((idx, rx, ry, rw, rh, erim, strong))
                refined_rel = harmonized

        # Evaluate interior darkness, low backdrop noise, and 3-card symmetry
        dark_v_limit = 95.0 if log_modal_open else 92.0
        dark_ok_count = 0
        smooth_ok_count = 0
        strong_border_count = 0
        card_v_meds: List[float] = []
        card_rim_scores: List[float] = []
        refined_cards: List[Dict[str, Any]] = []

        for idx, rx, ry, rw, rh, erim, strong in refined_rel:
            x0c = max(0, min(iw - 1, rx))
            y0c = max(0, min(ih - 1, ry))
            x1c = max(x0c + 1, min(iw, rx + rw))
            y1c = max(y0c + 1, min(ih, ry + rh))
            v_slice = v_roi[max(0, y0c - by0) : max(1, y1c - by0), max(0, x0c - bx0) : max(1, x1c - bx0)]
            inner_med, margin_med, margin_std = AugmentModalScanner._eval_card_interior(v_slice)
            card_v_meds.append(inner_med)
            card_rim_scores.append(erim)
            if inner_med < dark_v_limit and margin_med < dark_v_limit:
                dark_ok_count += 1
            # Set 19 ornate Prismatic/Gold speaker-rim cards have bright side accents inside 7..17% strips
            # raising margin_std to ~75 while inner_med/margin_med remain pitch dark (<60/<65).
            if margin_std < 42.0 or (inner_med < 60.0 and margin_med < 65.0 and margin_std < 85.0):
                smooth_ok_count += 1
            if strong:
                strong_border_count += 1
            refined_cards.append(
                AugmentModalScanner._rebuild_card_dict(
                    idx, win_left + rx, win_top + ry, rw, rh, s, gold_wide_top=gold_wide_top
                )
            )

        # Symmetry validation across left/center/right cards
        cxs = [c["card_rect"][0] + c["card_rect"][2] * 0.5 for c in refined_cards]
        cys = [c["card_rect"][1] + c["card_rect"][3] * 0.5 for c in refined_cards]
        ws = [c["card_rect"][2] for c in refined_cards]
        hs = [c["card_rect"][3] for c in refined_cards]

        gap_l = cxs[1] - cxs[0]
        gap_r = cxs[2] - cxs[1]
        spacing_diff = abs(gap_l - gap_r)
        y_spread = max(cys) - min(cys)
        w_ratio = min(ws) / max(1.0, float(max(ws)))
        h_ratio = min(hs) / max(1.0, float(max(hs)))

        spacing_valid = (
            (250.0 * s <= gap_l <= 500.0 * s)
            and (250.0 * s <= gap_r <= 500.0 * s)
            and spacing_diff <= max(28.0, 42.0 * s)
            and y_spread <= max(20.0, 28.0 * s)
            and w_ratio >= 0.80
            and h_ratio >= 0.80
        )

        # Compute overall geometry confidence
        avg_v = sum(card_v_meds) / 3.0
        dark_score = max(0.0, min(1.0, (105.0 - avg_v) / 65.0)) * (dark_ok_count / 3.0)
        sym_score = max(0.0, 1.0 - spacing_diff / max(1.0, 50.0 * s)) * max(0.0, 1.0 - y_spread / max(1.0, 36.0 * s))
        rim_score = min(1.0, (sum(card_rim_scores) / 3.0) / 0.55)
        geom_conf = round(max(0.0, min(0.99, 0.45 * dark_score + 0.30 * sym_score + 0.25 * rim_score)), 3)

        # Keep valid refined_cards whenever >=2 strong borders locked symmetrically (never discard on fast-path!)
        if dark_ok_count == 3 and smooth_ok_count >= 2 and spacing_valid and strong_border_count >= 2:
            ref_conf = (
                min(0.99, max(geom_conf, round(1.0 - (sum(card_v_meds) / 3.0) / 160.0, 3)))
                if all(v < 60.0 for v in card_v_meds)
                else geom_conf
            )
            return True, refined_cards, ref_conf

        # Fast-path fallback on exact nominal UE 5.7 coordinates when all 3 card interiors are pitch dark (<60)
        # and straight-line edge refinement did not achieve a symmetric >=2 strong-border lock.
        nom_v_meds: List[float] = []
        nom_dark_ok = 0
        nom_smooth_ok = 0
        for _idx, nx0, ny0, nw, nh in nom_rects:
            v_nom = v_roi[max(0, ny0 - by0) : max(1, ny0 + nh - by0), max(0, nx0 - bx0) : max(1, nx0 + nw - bx0)]
            im, mm, ms = AugmentModalScanner._eval_card_interior(v_nom)
            nom_v_meds.append(im)
            if im < dark_v_limit and mm < dark_v_limit:
                nom_dark_ok += 1
            if ms < 42.0 or (im < 60.0 and mm < 65.0 and ms < 85.0):
                nom_smooth_ok += 1
        if nom_dark_ok == 3 and nom_smooth_ok == 3 and all(v < 60.0 for v in nom_v_meds):
            return True, nom_clean, max(0.88, round(1.0 - (sum(nom_v_meds) / 3.0) / 160.0, 3))

        # Strict pass: 3/3 dark smooth cards + symmetric layout (handles 1-border drifted/shifted modal layouts)
        if dark_ok_count == 3 and smooth_ok_count >= 2 and spacing_valid:
            if strong_border_count == 0:
                if log_modal_open or all(v < 60.0 for v in card_v_meds):
                    return True, nom_clean, max(0.55, geom_conf)
                return False, nom_clean, geom_conf
            return True, refined_cards, geom_conf

        # Clean fallback to nominal coordinates when log telemetry confirms modal is open
        if log_modal_open:
            return True, nom_clean, max(0.45, geom_conf)

        return False, nom_clean, geom_conf

    @staticmethod
    def classify_card_tier(
        card_bgr: np.ndarray,
        icon_bgr: Optional[np.ndarray] = None,
    ) -> Tuple[str, float]:
        """Classify Augment tier ('Silver' | 'Gold' | 'Prismatic').
        In Set 19 UE 5.7, all cards share purple speaker rims while the center icon color encodes exact rarity:
        Gold = amber-gold icon, Prismatic = luminous white+violet icon, Silver = cool silver-white icon.
        Falls back to outer metallic rim when icon_bgr is absent or blank.
        """
        if card_bgr is None or card_bgr.size == 0:
            return "Silver", 0.0
        ch, cw = card_bgr.shape[:2]
        if ch < 16 or cw < 16:
            return "Silver", 0.0

        # Primary Set 19 icon-color classifier (empirically 100x separation margin on live 2-1/3-2/4-2 captures!)
        if icon_bgr is not None and icon_bgr.size > 0:
            ih, iw = icon_bgr.shape[:2]
            if ih >= 16 and iw >= 16:
                ihsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
                ih_ch, is_ch, iv_ch = ihsv[:, :, 0], ihsv[:, :, 1], ihsv[:, :, 2]
                icon_gold = float(((ih_ch >= 12) & (ih_ch <= 36) & (is_ch >= 100) & (iv_ch >= 120)).mean())
                icon_violet = float(((ih_ch >= 115) & (ih_ch <= 165) & (is_ch >= 45) & (iv_ch >= 125)).mean())
                icon_white = float(((is_ch <= 55) & (iv_ch >= 165)).mean())
                icon_silver_blue = float(((ih_ch >= 96) & (ih_ch <= 114) & (is_ch >= 35) & (iv_ch >= 135)).mean())
                if icon_gold >= 0.08 and icon_gold > icon_violet * 2.0:
                    return "Gold", round(min(0.99, 0.72 + icon_gold * 1.4), 3)
                if (
                    icon_violet >= 0.045
                    and icon_white >= 0.04
                    and icon_gold < 0.04
                    and icon_silver_blue < icon_violet * 1.5
                ):
                    return "Prismatic", round(min(0.99, 0.72 + (icon_violet + icon_white) * 1.2), 3)
                if (
                    (icon_white + icon_silver_blue) >= 0.05
                    and icon_gold < 0.03
                    and (icon_violet < 0.04 or icon_silver_blue >= icon_violet * 1.5)
                ):
                    return "Silver", round(min(0.96, 0.68 + (icon_white + icon_silver_blue) * 1.2), 3)

        hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
        yt = max(2, int(round(ch * 0.07)))
        yb = min(ch - 2, int(round(ch * 0.93)))
        xl = max(2, int(round(cw * 0.06)))
        xr = min(cw - 2, int(round(cw * 0.94)))

        strips = [
            hsv[:yt, :, :].reshape(-1, 3),
            hsv[yb:, :, :].reshape(-1, 3),
        ]
        if yb > yt:
            strips.append(hsv[yt:yb, :xl, :].reshape(-1, 3))
            strips.append(hsv[yt:yb, xr:, :].reshape(-1, 3))

        rim_pixels = np.concatenate(strips, axis=0)

        # Optional icon halo (outer 16% perimeter ring of icon_bgr)
        if icon_bgr is not None and icon_bgr.size > 0:
            ih, iw = icon_bgr.shape[:2]
            if ih >= 12 and iw >= 12:
                ihsv = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2HSV)
                iyt = max(2, int(round(ih * 0.16)))
                iyb = min(ih - 2, int(round(ih * 0.84)))
                ixl = max(2, int(round(iw * 0.16)))
                ixr = min(iw - 2, int(round(iw * 0.84)))
                iparts = [
                    ihsv[:iyt, :, :].reshape(-1, 3),
                    ihsv[iyb:, :, :].reshape(-1, 3),
                ]
                if iyb > iyt:
                    iparts.append(ihsv[iyt:iyb, :ixl, :].reshape(-1, 3))
                    iparts.append(ihsv[iyt:iyb, ixr:, :].reshape(-1, 3))
                halo_px = np.concatenate(iparts, axis=0)
                rim_pixels = np.concatenate([rim_pixels, halo_px], axis=0)

        if rim_pixels.size == 0:
            return "Silver", 0.0

        h_ch = rim_pixels[:, 0]
        s_ch = rim_pixels[:, 1]
        v_ch = rim_pixels[:, 2]

        bright_mask = v_ch >= 125
        bright_frac = float(bright_mask.mean())
        if bright_frac < 0.02:
            return "Silver", 0.0

        n_bright = max(1, int(bright_mask.sum()))

        # Prismatic: pastel iridescent spread containing BOTH cyan/aqua and magenta/violet
        prism_cyan = (h_ch >= 75) & (h_ch <= 118) & (s_ch >= 42) & (v_ch >= 135)
        prism_mag = (h_ch >= 124) & (h_ch <= 172) & (s_ch >= 42) & (v_ch >= 135)
        p_cyan_b = float(prism_cyan.sum()) / n_bright
        p_mag_b = float(prism_mag.sum()) / n_bright
        prism_has_both = (
            (p_cyan_b >= 0.07 and p_mag_b >= 0.07)
            or (p_cyan_b >= 0.04 and p_mag_b >= 0.12)
            or (p_cyan_b >= 0.12 and p_mag_b >= 0.04)
        )
        prism_score = (p_cyan_b + p_mag_b) * (1.28 if prism_has_both else 0.12)

        # Gold: warm metallic yellow-gold (14<=H<=34, S>=105, V>=135) + bright gold specular highlights
        gold_core = (h_ch >= 14) & (h_ch <= 34) & (s_ch >= 105) & (v_ch >= 135)
        gold_hi = (h_ch >= 14) & (h_ch <= 36) & (s_ch >= 78) & (v_ch >= 185)
        gold_core_b = float(gold_core.sum()) / n_bright
        gold_all_b = float((gold_core | gold_hi).sum()) / n_bright
        gold_score = gold_all_b if gold_core_b >= 0.12 else gold_core_b * 0.85

        # Silver: low-saturation bright neutral (S<=62, V>=140) or cool metallic steel (no magenta)
        silver_neutral = (s_ch <= 62) & (v_ch >= 140)
        silver_cool = (h_ch >= 90) & (h_ch <= 125) & (s_ch <= 95) & (v_ch >= 135)
        silver_mask = silver_neutral if prism_has_both else (silver_neutral | silver_cool)
        silver_score = float(silver_mask.sum()) / n_bright

        scores = {
            "Prismatic": prism_score,
            "Gold": gold_score,
            "Silver": silver_score,
        }
        best_tier, best_val = max(scores.items(), key=lambda kv: kv[1])
        rim_presence = min(1.0, bright_frac / 0.10)
        conf = max(0.0, min(0.99, min(1.0, best_val) * (0.40 + 0.60 * rim_presence)))
        return best_tier, round(float(conf), 3)

    @staticmethod
    def detect_reroll_button_state(
        reroll_bgr: np.ndarray,
        hud_scale: float = 1.0,
    ) -> Tuple[bool, float]:
        """Detect active bright cyan/teal/gold-rimmed reroll button with crisp white icon/text vs dimmed/used/absent."""
        if reroll_bgr is None or reroll_bgr.size == 0:
            return False, 0.0
        rh, rw = reroll_bgr.shape[:2]
        if rh < 8 or rw < 12:
            return False, 0.0

        # Focus on inner button band [15%..80%] to avoid gold_wide_rect bleed at bottom of middle card
        by0, by1 = int(rh * 0.15), max(int(rh * 0.15) + 1, int(rh * 0.80))
        band_bgr = reroll_bgr[by0:by1, :]
        bh, bw = band_bgr.shape[:2]
        if bh < 4 or bw < 12:
            return False, 0.0

        hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        v_p10 = float(np.percentile(v_ch, 10))
        v_p95 = float(np.percentile(v_ch, 95))
        v_span = v_p95 - v_p10

        # Inner core white icon/text check
        x0, x1 = int(bw * 0.08), max(int(bw * 0.08) + 1, int(bw * 0.92))
        s_core = s_ch[:, x0:x1]
        v_core = v_ch[:, x0:x1]
        white_ratio = float(((v_core >= 175) & (s_core <= 95)).mean())

        # Bright cyan/teal OR UE 5.7 Set 19 bright gold-bordered reroll button with gold ↻ refresh arrow
        cyan_teal = (h_ch >= 76) & (h_ch <= 112) & (s_ch >= 70) & (v_ch >= 115)
        gold_rim = (h_ch >= 14) & (h_ch <= 36) & (s_ch >= 105) & (v_ch >= 165)
        gold_ratio = float(gold_rim.mean())
        accent_ratio = float((cyan_teal | gold_rim).mean())
        dark_fill_ratio = float((v_ch <= 135).mean())

        gold_ue5_active = (
            v_span >= 70.0
            and gold_ratio >= 0.14
            and dark_fill_ratio >= 0.25
        )
        cyan_white_active = (
            v_span >= 80.0
            and (0.012 <= white_ratio <= 0.55)
            and accent_ratio >= 0.04
            and dark_fill_ratio >= 0.25
        )
        is_active = gold_ue5_active or cyan_white_active
        if is_active:
            span_sc = min(1.0, (v_span - 55.0) / 110.0)
            accent_sc = min(1.0, max(accent_ratio / 0.16, gold_ratio / 0.22))
            icon_sc = min(1.0, max(white_ratio / 0.06, gold_ratio / 0.20))
            conf = max(0.55, min(0.99, 0.38 * span_sc + 0.37 * accent_sc + 0.25 * icon_sc))
            return True, round(float(conf), 3)

        dim_conf = max(
            0.50,
            min(0.98, 1.0 - min(0.48, accent_ratio * 2.8 + (0.22 if v_span >= 80.0 else 0.0))),
        )
        return False, round(float(dim_conf), 3)

    @staticmethod
    def localize_title_band(
        card_bgr: np.ndarray,
        hud_scale: float = 1.0,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Dynamically locate the 1- or 2-line white title ROI inside card_bgr (y=46.5%..61%), returning (x, y, w, h)."""
        if card_bgr is None or card_bgr.size == 0:
            return None
        ch, cw = card_bgr.shape[:2]
        if ch < 40 or cw < 40:
            return None
        s = max(0.4, float(hud_scale or 1.0))

        # Start cleanly below Set 19 icon/speaker bottom sparkle (0.431..0.455*ch) and stop above description text
        sy0 = int(round(ch * 0.465))
        sy1 = int(round(ch * 0.61))
        sx0 = int(round(cw * 0.14))
        sx1 = int(round(cw * 0.86))
        if sy1 - sy0 < 12 or sx1 - sx0 < 20:
            return None

        band = card_bgr[sy0:sy1, sx0:sx1]
        band_h, band_w = band.shape[:2]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 105)).astype(np.uint8)

        # Strip continuous vertical side-border glow pipes in outer 15% edges (prevents Prismatic rim bleed!)
        edge_cols = max(4, int(round(band_w * 0.15)))
        col_cov = mask.mean(axis=0)
        left_safe = 0
        right_safe = band_w
        for ci in range(edge_cols):
            if col_cov[ci] >= 0.42:
                c_end = min(band_w, ci + 3)
                mask[:, max(0, ci - 1) : c_end] = 0
                left_safe = max(left_safe, c_end)
        for ci in range(max(edge_cols, band_w - edge_cols), band_w):
            if col_cov[ci] >= 0.42:
                c_start = max(0, ci - 2)
                mask[:, c_start : min(band_w, ci + 2)] = 0
                right_safe = min(right_safe, c_start)

        row_counts = mask.sum(axis=1)
        min_row_px = max(2, int(round(3.0 * s)))

        raw_runs: List[Tuple[int, int]] = []
        in_run = False
        run_start = 0
        for y, cnt in enumerate(row_counts.tolist()):
            if cnt >= min_row_px:
                if not in_run:
                    run_start = y
                    in_run = True
            else:
                if in_run:
                    raw_runs.append((run_start, y - 1))
                    in_run = False
        if in_run:
            raw_runs.append((run_start, band_h - 1))
        if not raw_runs:
            return None

        # Merge diacritic fragments into parent line
        merge_gap = max(3, int(4 * s))
        merged: List[Tuple[int, int]] = []
        for y0, y1 in raw_runs:
            if merged and (y0 - merged[-1][1] - 1) <= merge_gap:
                merged[-1] = (merged[-1][0], y1)
            else:
                merged.append((y0, y1))

        thin_h = max(4, int(5 * s))
        tall_h = max(7, int(9 * s))
        diac_gap = max(5, int(6 * s))
        changed = True
        while changed and len(merged) >= 2:
            changed = False
            i = 0
            while i < len(merged):
                y0, y1 = merged[i]
                if (y1 - y0 + 1) <= thin_h:
                    best_nb: Optional[int] = None
                    best_g = diac_gap + 1
                    if i > 0:
                        py0, py1 = merged[i - 1]
                        g = y0 - py1 - 1
                        if (py1 - py0 + 1) >= tall_h and g <= diac_gap and g < best_g:
                            best_nb = i - 1
                            best_g = g
                    if i + 1 < len(merged):
                        ny0, ny1 = merged[i + 1]
                        g = ny0 - y1 - 1
                        if (ny1 - ny0 + 1) >= tall_h and g <= diac_gap and g < best_g:
                            best_nb = i + 1
                            best_g = g
                    if best_nb is not None:
                        ty0, ty1 = merged[best_nb]
                        merged[best_nb] = (min(ty0, y0), max(ty1, y1))
                        merged.pop(i)
                        changed = True
                        break
                i += 1

        min_line_h = max(5, int(6 * s))
        min_line_px = max(10, int(14 * s))
        top_edge_y = max(4, int(round(6.0 * s)))
        lines: List[Tuple[int, int]] = []
        for y0, y1 in merged:
            run_h = y1 - y0 + 1
            if run_h < min_line_h or int(mask[y0 : y1 + 1, :].sum()) < min_line_px:
                continue
            run_cols = np.where(mask[y0 : y1 + 1, :].sum(axis=0) > 0)[0]
            run_w = int(run_cols[-1] - run_cols[0] + 1) if run_cols.size > 0 else 0
            # Reject any thin border/sparkle run at top edge or wide thin horizontal divider bar
            if y0 <= top_edge_y and float(run_h) < 10.0 * s:
                continue
            if run_w > 0.85 * float(band_w) and float(run_h) < 12.0 * s:
                continue
            lines.append((y0, y1))
        if not lines:
            return None

        # Keep top 1-2 title lines (discard description line separated by a large gap or any 3rd+ line)
        kept = [lines[0]]
        if len(lines) >= 2 and (lines[1][0] - lines[0][1] - 1) <= max(16, int(round(18.0 * s))):
            kept.append(lines[1])

        top_y = kept[0][0]
        bot_y = kept[-1][1]
        col_has = mask[top_y : bot_y + 1, :].sum(axis=0) > 0
        xs = np.where(col_has)[0]
        if xs.size == 0:
            return None
        rx0, rx1 = int(xs[0]), int(xs[-1])

        pad_top = max(5, int(round(7.0 * s)))
        pad_bot = max(4, int(round(6.0 * s)))
        pad_x = max(8, int(round(12.0 * s)))

        x = max(sx0 + left_safe, sx0 + rx0 - pad_x)
        x2 = min(sx0 + right_safe, sx0 + rx1 + 1 + pad_x)
        y = max(0, sy0 + top_y - pad_top)
        y2 = min(ch, sy0 + bot_y + 1 + pad_bot)
        if len(lines) > len(kept):
            next_desc_y = sy0 + lines[len(kept)][0]
            y2 = min(y2, max(sy0 + bot_y + 2, next_desc_y - 2))

        w = x2 - x
        h = y2 - y
        if w < max(16, int(round(20.0 * s))) or h < max(10, int(round(12.0 * s))):
            return None
        return (int(x), int(y), int(w), int(h))

    def scan_augment_modal(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        ocr: Optional[TFTOcrEngine],
        log_modal_open: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Unified 3-Augment modal scan returning cards (title, tier, reroll, refined geometry), modal_tier & geom_conf."""
        if win_bgr is None or win_bgr.size == 0 or not win:
            return None

        ih, iw = win_bgr.shape[:2]
        win_left = int(win.get("left", 0))
        win_top = int(win.get("top", 0))
        win_w = int(win.get("width", iw))
        win_h = int(win.get("height", ih))
        hud_scale = float(win.get("hud_scale") or min(win_h / 1080.0, win_w / 1480.0))

        nominal_cards = list(win.get("augment_cards") or [])
        if len(nominal_cards) != 3:
            nominal_cards = self._build_nominal_cards(win_left, win_top, win_w, win_h, hud_scale)

        ok_geom, refined_cards, geom_conf = self.refine_card_geometries(
            win_bgr, win_left, win_top, nominal_cards, hud_scale, log_modal_open=log_modal_open
        )
        if not ok_geom or len(refined_cards) != 3:
            return None

        def _crop_abs(rect: Sequence[int]) -> Optional[np.ndarray]:
            if not rect or len(rect) < 4:
                return None
            rx = int(rect[0]) - win_left
            ry = int(rect[1]) - win_top
            rw, rh = int(rect[2]), int(rect[3])
            x0 = max(0, rx)
            y0 = max(0, ry)
            x1 = min(iw, rx + rw)
            y1 = min(ih, ry + rh)
            if x1 - x0 < 4 or y1 - y0 < 4:
                return None
            return win_bgr[y0:y1, x0:x1]

        staged: List[Dict[str, Any]] = []
        metallic_count = 0
        title_band_count = 0

        for i, card in enumerate(refined_cards):
            card_rect = list(card["card_rect"])
            icon_rect = list(card["icon_rect"])
            reroll_rect = list(card["reroll_rect"])
            card_bgr = _crop_abs(card_rect)
            if card_bgr is None or card_bgr.shape[0] < 32 or card_bgr.shape[1] < 24:
                if not log_modal_open:
                    return None
                card_bgr = np.zeros((40, 30, 3), dtype=np.uint8)

            icon_bgr = _crop_abs(icon_rect)
            tier, tier_conf = self.classify_card_tier(card_bgr, icon_bgr=icon_bgr)
            if tier_conf >= 0.35:
                metallic_count += 1

            reroll_bgr = _crop_abs(reroll_rect)
            reroll_avail, reroll_conf = self.detect_reroll_button_state(reroll_bgr, hud_scale=hud_scale)

            loc = self.localize_title_band(card_bgr, hud_scale=hud_scale)
            if loc is not None:
                lx, ly, lw, lh = loc
                title_rect = [card_rect[0] + lx, card_rect[1] + ly, lw, lh]
                title_bgr = card_bgr[ly : ly + lh, lx : lx + lw]
                has_band = True
            else:
                title_rect = list(card["title_rect"])
                title_bgr = _crop_abs(title_rect)
                has_band = False

            white_ok = False
            if title_bgr is not None and title_bgr.size > 0:
                thsv = cv2.cvtColor(title_bgr, cv2.COLOR_BGR2HSV)
                w_ratio = float(((thsv[:, :, 2] >= 165) & (thsv[:, :, 1] <= 90)).mean())
                white_ok = (0.010 <= w_ratio <= 0.45)
            if has_band and white_ok:
                title_band_count += 1

            staged.append({
                "index": int(card.get("index", i)),
                "tier": tier,
                "tier_conf": tier_conf,
                "reroll_available": bool(reroll_avail),
                "reroll_conf": reroll_conf,
                "card_rect": card_rect,
                "title_rect": title_rect,
                "icon_rect": icon_rect,
                "reroll_rect": reroll_rect,
                "click_pt": (int(card["click_pt"][0]), int(card["click_pt"][1])),
                "reroll_pt": (int(card["reroll_pt"][0]), int(card["reroll_pt"][1])),
                "_title_bgr": title_bgr,
                "_nom_title_rect": list(card["title_rect"]),
                "_orig_title_rect": list(nominal_cards[i]["title_rect"]) if i < len(nominal_cards) and nominal_cards[i].get("title_rect") else list(card["title_rect"]),
            })

        # CRITICAL ANTI-FALSE-POSITIVE GATE when log_modal_open=False
        if not log_modal_open:
            if metallic_count < 2 or title_band_count < 2:
                return None
            if any(c["_title_bgr"] is None or c["_title_bgr"].size == 0 for c in staged):
                return None

        def _count_valid_alnum(txt: str) -> int:
            return len(re.findall(r"[A-Za-z0-9\u00C0-\u1EF9]", txt or ""))

        def _read_title_crop(crop_bgr: Optional[np.ndarray]) -> str:
            if ocr is None or crop_bgr is None or crop_bgr.size == 0:
                return ""
            if hasattr(ocr, "read_augment_title"):
                return str(ocr.read_augment_title(crop_bgr, hud_scale=hud_scale) or "")
            if hasattr(ocr, "read_text_line_word_split"):
                return str(ocr.read_text_line_word_split(crop_bgr) or "")
            return ""

        out_cards: List[Dict[str, Any]] = []
        non_empty_ocr = 0
        for item in staged:
            tbgr = item.pop("_title_bgr")
            nom_tr = item.pop("_nom_title_rect")
            orig_tr = item.pop("_orig_title_rect")
            raw_title = _read_title_crop(tbgr)
            best_alnum = _count_valid_alnum(raw_title)

            # Fallback retry on nominal title_rect when localized band OCR returned < 3 alnum chars
            if ocr is not None and best_alnum < 3:
                for cand_tr in (nom_tr, orig_tr):
                    if not cand_tr or cand_tr == item["title_rect"]:
                        continue
                    cand_bgr = _crop_abs(cand_tr)
                    cand_txt = _read_title_crop(cand_bgr)
                    cand_alnum = _count_valid_alnum(cand_txt)
                    if cand_alnum > best_alnum:
                        raw_title = cand_txt
                        best_alnum = cand_alnum
                        item["title_rect"] = list(cand_tr)
                        if best_alnum >= 3:
                            break

            if len(raw_title.strip()) >= 2:
                non_empty_ocr += 1
            item["raw_title"] = raw_title
            out_cards.append(item)

        if not log_modal_open and ocr is not None and getattr(ocr, "has_ddddocr", True) and non_empty_ocr < 2:
            return None

        tier_weights: Dict[str, float] = {"Silver": 0.0, "Gold": 0.0, "Prismatic": 0.0}
        for c in out_cards:
            t = c["tier"]
            tier_weights[t] = tier_weights.get(t, 0.0) + max(0.05, float(c["tier_conf"]))
        modal_tier = max(tier_weights.items(), key=lambda kv: kv[1])[0]

        return {
            "cards": out_cards,
            "modal_tier": modal_tier,
            "geom_conf": round(float(geom_conf), 3),
        }
