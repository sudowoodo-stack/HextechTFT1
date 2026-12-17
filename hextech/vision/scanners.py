"""High-speed Hybrid OpenCV + Cost-Border + Nameplate OCR Scanners for TFT PC Shop, Board, Items & Orbs."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import CUSTOM_TEMPLATES_DIR, ICONS_CHAMP_DIR, ICONS_ITEM_DIR
from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    ITEM_ROLE_MAP,
    ITEM_VI_NAMES,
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

    def __init__(self, ocr: Optional[TFTOcrEngine] = None) -> None:
        self.ocr = ocr
        self._templates: Dict[str, np.ndarray] = {}      # champ_key -> grayscale core
        self._custom_keys: set[str] = set()              # user F6-captured exact templates
        self._champ_costs: Dict[str, int] = {}           # champ_key -> 1..7
        self._name_index: List[Tuple[str, str, int]] = []  # [(champ_key, norm_name, cost)]
        self._resize_cache: Dict[Tuple[str, int, int], np.ndarray] = {}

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
        self._champ_costs = new_costs
        self._name_index = new_index

    def load_templates(self, dirs: Optional[List[Path]] = None) -> int:
        search_dirs = dirs or [CUSTOM_TEMPLATES_DIR, ICONS_CHAMP_DIR]
        new_templates: Dict[str, np.ndarray] = {}
        new_custom_keys: set[str] = set()
        loaded = 0
        for d in search_dirs:
            if not d.exists():
                continue
            is_custom = (d == CUSTOM_TEMPLATES_DIR)
            for p in d.glob("*.png"):
                ck = normalize_champ_key(p.stem)
                if not ck:
                    continue
                if ck in new_custom_keys and not is_custom:
                    continue
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None or img.size == 0:
                    continue
                h, w = img.shape[:2]
                # Tight face-core crop for square CDN icons; wider crop for custom F6 shop captures
                if is_custom:
                    core = img[int(h * 0.08) : int(h * 0.88), int(w * 0.08) : int(w * 0.92)]
                    new_custom_keys.add(ck)
                else:
                    core = img[int(h * 0.16) : int(h * 0.78), int(w * 0.16) : int(w * 0.84)]
                if core.size > 0:
                    new_templates[ck] = core
                    loaded += 1
        self._templates = new_templates
        self._custom_keys = new_custom_keys
        self._resize_cache = {}
        return loaded

    @property
    def template_count(self) -> int:
        return len(self._templates)

    @staticmethod
    def is_slot_empty(slot_bgr: np.ndarray) -> bool:
        """Detect an already-purchased dark low-contrast empty shop slot."""
        if slot_bgr is None or slot_bgr.size == 0:
            return True
        gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
        return float(gray.std()) < 16.0 and float(gray.mean()) < 48.0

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
        # flat dark top/bottom/left/right margins + centered cream-white text (rejects normal & all-empty shops)
        top_m = gray[: max(4, int(sh * 0.20)), :]
        bot_m = gray[min(sh - 4, int(sh * 0.80)) :, :]
        left_m = gray[:, : max(8, int(sw * 0.15))]
        right_m = gray[:, min(sw - 8, int(sw * 0.85)) :]
        if (
            float(top_m.std()) < 8.0
            and float(bot_m.std()) < 8.0
            and float(left_m.std()) < 8.0
            and float(right_m.std()) < 8.0
        ):
            bg_med = float(
                np.median(
                    np.concatenate(
                        [top_m.ravel(), bot_m.ravel(), left_m.ravel(), right_m.ravel()]
                    )
                )
            )
            if 10.0 <= bg_med <= 70.0:
                center = gray[int(sh * 0.22) : int(sh * 0.78), int(sw * 0.20) : int(sw * 0.80)]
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
            # UE 5.7 Buy XP / Reroll buttons have dark navy-teal fill (H=90..125, V=20..120) + bright white text (>165)
            h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            dark_hud = float(((v_ch >= 14) & (v_ch <= 115) & (s_ch <= 155)).mean())
            bright_txt = float(((v_ch >= 155) & (s_ch <= 120)).mean())
            if dark_hud >= 0.42 and bright_txt >= 0.015:
                return True
        return False

    @staticmethod
    def is_shop_locked(lock_bgr: np.ndarray) -> bool:
        """Detect active golden/bright shop lock icon vs dim muted unlocked icon on shop_lock_rect."""
        if lock_bgr is None or lock_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(lock_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gold_glow = (h_ch >= 14) & (h_ch <= 38) & (s_ch >= 100) & (v_ch >= 145)
        bright_gold = (h_ch >= 12) & (h_ch <= 40) & (s_ch >= 80) & (v_ch >= 185)
        return float(gold_glow.mean()) >= 0.14 or float(bright_gold.mean()) >= 0.10

    @staticmethod
    def classify_slot_cost_border(slot_bgr: np.ndarray) -> Optional[int]:
        """Classify TFT shop card cost tier (1..5) from its bottom colored nameplate border via HSV (<0.15ms)."""
        if slot_bgr is None or slot_bgr.size == 0:
            return None
        sh, sw = slot_bgr.shape[:2]
        # Crop x=6%..72% to exclude bottom-right gold coin icon on 1-4g cards
        strip = slot_bgr[int(sh * 0.78) : int(sh * 0.98), int(sw * 0.06) : int(sw * 0.72)]
        if strip.size == 0:
            return None
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        colored = (sat >= 75) & (val >= 70)
        if float(colored.mean()) < 0.12:
            # Low saturation -> 1-cost slate gray card
            return 1
        hues = hsv[:, :, 0][colored]
        # HSV hue histogram bucket mode (handles circular red/gold wrap-around cleanly)
        bucket_counts = {
            2: int(np.count_nonzero((hues >= 45) & (hues <= 88))),
            3: int(np.count_nonzero((hues >= 90) & (hues <= 123))),
            4: int(np.count_nonzero((hues >= 124) & (hues <= 168))),
            5: int(np.count_nonzero(((hues >= 10) & (hues <= 38)) | (hues < 10) | (hues > 168))),
        }
        best_tier, best_cnt = max(bucket_counts.items(), key=lambda kv: kv[1])
        if best_cnt >= max(1, int(len(hues) * 0.30)):
            return best_tier
        return None

    def scan_shop(
        self,
        shop_bgr: np.ndarray,
        target_keys: Optional[List[str]] = None,
        threshold: float = 0.72,
        use_nameplate_ocr: bool = True,
    ) -> List[Optional[Tuple[str, float]]]:
        """Scan 5 TFT PC shop slots using Hybrid Portrait + Cost Border + Nameplate OCR."""
        if shop_bgr is None or shop_bgr.size == 0:
            return [None] * 5
        if self.is_sell_banner(shop_bgr):
            return [None] * 5
        sh, sw = shop_bgr.shape[:2]
        slot_w = sw / 5.0
        target_set = set(target_keys) if target_keys else None
        templates = self._templates
        champ_costs = self._champ_costs
        name_index = self._name_index
        candidates = list(target_keys) if target_keys else list(templates.keys())
        results: List[Optional[Tuple[str, float]]] = []

        for i in range(5):
            x0 = int(round(i * slot_w))
            x1 = int(round((i + 1) * slot_w))
            slot_bgr = shop_bgr[:, x0:x1]
            if self.is_slot_empty(slot_bgr):
                results.append(None)
                continue

            cost_hint = self.classify_slot_cost_border(slot_bgr)

            # Signal 1 (run ONCE per slot and cache): Nameplate OCR + Cost Border
            ocr_hit: Optional[Tuple[str, float]] = None
            if use_nameplate_ocr and self.ocr is not None and self.ocr.has_ddddocr and name_index:
                ocr_hit = self.ocr.read_shop_card_name(slot_bgr, name_index, cost_hint=cost_hint)
                if ocr_hit is not None:
                    ock, oscore = ocr_hit
                    if oscore >= 0.78:
                        if target_set is not None and ock not in target_set:
                            results.append(None)
                            continue
                        results.append((ock, oscore))
                        continue

            # Signal 2: Multi-scale portrait template matching (pre-filtered by cost_hint + cached resizes)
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
            best_k: Optional[str] = None
            best_s = 0.0

            if ph >= 16 and pw >= 16 and candidates:
                if cost_hint is not None and champ_costs:
                    scan_cands = [
                        ck for ck in candidates
                        if (ck not in champ_costs)
                        or (5 if champ_costs[ck] >= 5 else champ_costs[ck]) == cost_hint
                    ]
                    if not scan_cands and target_set is None:
                        scan_cands = candidates
                else:
                    scan_cands = candidates

                for ck in scan_cands:
                    tmpl = templates.get(ck)
                    if tmpl is None:
                        continue
                    th, tw = tmpl.shape[:2]
                    for frac in (0.72, 0.90):
                        target_h = max(14, int(ph * frac))
                        sc = target_h / max(1, th)
                        rw = max(12, int(round(tw * sc)))
                        rh = max(12, int(round(th * sc)))
                        if rh >= ph or rw >= pw:
                            continue
                        cache_key = (ck, rw, rh)
                        resized = self._resize_cache.get(cache_key)
                        if resized is None:
                            if len(self._resize_cache) >= 1024:
                                self._resize_cache.clear()
                            resized = cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA)
                            self._resize_cache[cache_key] = resized
                        res = cv2.matchTemplate(portrait_gray, resized, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        val = float(max_val)
                        c_cost = champ_costs.get(ck)
                        if cost_hint is not None and c_cost is not None:
                            if cost_hint == (5 if c_cost >= 5 else c_cost):
                                val += 0.04
                            else:
                                val -= 0.08
                        if val > best_s:
                            best_s = val
                            best_k = ck

            if best_k and best_s >= threshold:
                results.append((best_k, min(0.99, round(best_s, 3))))
                continue

            # Fallback: reuse cached lower-confidence Nameplate OCR (0.66..0.78) if template matching missed
            if ocr_hit is not None:
                ock, oscore = ocr_hit
                if target_set is None or ock in target_set:
                    results.append((ock, oscore))
                    continue

            results.append(None)
        return results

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
        """Detect ally green HP bars (<3ms) with black border validation to reject grass terrain."""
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
        bars: List[Tuple[int, int, int, int]] = []
        v_chan = hsv[:, :, 2]
        ih, iw = img_bgr.shape[:2]
        # UE 5.7 live champion HP bars measure ~63x4.5 @1080p (70x5 @1200p);
        # reject Tactician bar (~102x12) and small grass noise.
        min_w = max(32, int(38 * scale))
        max_w = int(94 * scale)
        min_h = max(2, int(2.5 * scale))
        max_h = max(8, int(9.0 * scale))

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_w <= w <= max_w and min_h <= h <= max_h):
                continue
            if w / max(1, h) < 4.2:
                continue
            top_y = max(0, y - 2)
            bot_y = min(ih - 1, y + h + 1)
            top_dark = float(v_chan[top_y, x : x + w].mean()) < 105.0
            bot_dark = float(v_chan[bot_y, x : x + w].mean()) < 105.0
            if not (top_dark or bot_dark):
                continue
            bars.append((origin_x + x + w // 2, origin_y + y + h // 2, w, h))
        return bars

    @staticmethod
    def detect_tactician_bar(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> Optional[Tuple[int, int]]:
        """Detect UE 5.7 wide green Tactician HP bar and return Tactician foot center (bx, by + 58*scale)."""
        if img_bgr is None or img_bgr.size == 0:
            return None
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([42, 100, 95], dtype=np.uint8),
            np.array([78, 255, 255], dtype=np.uint8),
        )
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(7 * scale)), 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        v_chan = hsv[:, :, 2]
        ih, iw = img_bgr.shape[:2]
        min_w = max(16, int(80 * scale))
        max_w = max(min_w + 1, int(148 * scale))
        min_h = max(3, int(7 * scale))
        max_h = max(min_h + 1, int(22 * scale))
        pad_y = max(1, int(round(2 * scale)))

        best_pt: Optional[Tuple[int, int]] = None
        best_score = 0.0
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_w <= w <= max_w and min_h <= h <= max_h):
                continue
            if w / max(1.0, float(h)) < 3.8:
                continue
            fill = cv2.contourArea(cnt) / max(1.0, float(w * h))
            if fill < 0.45:
                continue
            top_y = max(0, y - pad_y)
            bot_y = min(ih - 1, y + h + max(1, pad_y // 2))
            top_dark = float(v_chan[top_y, x : x + w].mean()) < 110.0
            bot_dark = float(v_chan[bot_y, x : x + w].mean()) < 110.0
            if not (top_dark or bot_dark):
                continue
            score = fill * float(w * h)
            if score > best_score:
                best_score = score
                bx = origin_x + x + w // 2
                by = origin_y + y + h // 2
                best_pt = (int(bx), int(by + int(58 * scale)))
        return best_pt

    @staticmethod
    def detect_red_hp_bars(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
    ) -> List[Tuple[int, int, int, int]]:
        """Detect enemy red HP bars (<2ms) with tick bridging, fill, aspect & dark border validation."""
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
        min_w = max(12, int(14 * scale))
        max_w = int(130 * scale)
        max_h = max(8, int(9.0 * scale))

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
            if not (top_dark or bot_dark):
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
        """Count equipped item icons (0..3) directly below a unit's HP bar (<0.1ms)."""
        ih, iw = img_bgr.shape[:2]
        y0 = int(bar_cy_rel + 8 * scale)
        y1 = int(bar_cy_rel + 24 * scale)
        x0 = int(bar_cx_rel - 28 * scale)
        x1 = int(bar_cx_rel + 28 * scale)
        if y0 < 0 or y1 > ih or x0 < 0 or x1 > iw or y1 <= y0 or x1 <= x0:
            return 0
        strip = img_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        sat_mask = (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 95)
        w = strip.shape[1]
        third = max(1, w // 3)
        count = 0
        for i in range(3):
            cell = sat_mask[:, i * third : (i + 1) * third]
            if cell.size > 0 and float(cell.mean()) > 0.28:
                count += 1
        return min(3, count)

    @staticmethod
    def map_bars_to_hexes(
        bars: List[Tuple[int, int, int, int]],
        board_hexes: Dict[Tuple[int, int], Tuple[int, int]],
        scale: float = 1.0,
    ) -> List[Tuple[int, int]]:
        """Map detected ally HP bars to the nearest occupied (row, col) board hexes."""
        occupied: List[Tuple[int, int]] = []
        y_foot_offset = 74.0 * scale
        max_dist = 78.0 * scale
        for bx, by, _bw, _bh in bars:
            foot_y = by + y_foot_offset
            best_rc: Optional[Tuple[int, int]] = None
            best_d = max_dist
            for rc, (hx, hy) in board_hexes.items():
                d = ((bx - hx) ** 2 + (foot_y - hy) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_rc = rc
            if best_rc is not None and best_rc not in occupied:
                occupied.append(best_rc)
        return occupied

    @staticmethod
    def map_bars_to_bench(
        bars: List[Tuple[int, int, int, int]],
        bench_slots: List[Tuple[int, int]],
        scale: float = 1.0,
    ) -> List[int]:
        """Map detected ally green HP bars in bench_scan_rect to occupied bench slot indices (0..8)."""
        occupied: List[int] = []
        max_dx = 62.0 * scale
        for bx, _by, _bw, _bh in bars:
            best_idx: Optional[int] = None
            best_d = max_dx
            for idx, (sx, _sy) in enumerate(bench_slots):
                d = abs(bx - sx)
                if d < best_d:
                    best_d = d
                    best_idx = idx
            if best_idx is not None and best_idx not in occupied:
                occupied.append(best_idx)
        return sorted(occupied)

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
    def detect_loot_orbs(
        img_bgr: np.ndarray,
        origin_x: int = 0,
        origin_y: int = 0,
        scale: float = 1.0,
        exclude_bars: Optional[Sequence[Sequence[int]]] = None,
    ) -> List[Tuple[int, int, str]]:
        """Detect Silver/Blue/Gold loot orbs & gold coins on the arena (<4ms) with interest-bank & unit exclusion."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        ih, iw = img_bgr.shape[:2]
        min_x = iw * 0.14
        max_x = iw * 0.86
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        orb_specs = [
            ("gold", np.array([18, 165, 185], np.uint8), np.array([34, 255, 255], np.uint8), 180.0 * (scale ** 2)),
            ("blue", np.array([86, 130, 160], np.uint8), np.array([120, 255, 255], np.uint8), 180.0 * (scale ** 2)),
            ("silver", np.array([0, 0, 235], np.uint8), np.array([180, 28, 255], np.uint8), 260.0 * (scale ** 2)),
        ]
        found: List[Tuple[float, int, int, str]] = []
        max_area = 5800.0 * (scale ** 2)
        excl_dx = 42.0 * scale
        excl_dy_down = 65.0 * scale
        excl_dy_up = 10.0 * scale

        for color_name, lo, hi, min_area in orb_specs:
            mask = cv2.inRange(hsv, lo, hi)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if not (min_area <= area <= max_area):
                    continue
                x, y, w, h = cv2.boundingRect(c)
                cx_rel = x + w // 2
                # Exclude left/right interest-bank outer strips where the 5 golden interest pods sit
                if cx_rel < min_x or cx_rel > max_x:
                    continue
                aspect = w / max(1.0, float(h))
                if not (0.65 <= aspect <= 1.55):
                    continue
                fill = area / max(1.0, float(w * h))
                if fill < 0.48:
                    continue
                perim = cv2.arcLength(c, True)
                if perim <= 0.0:
                    continue
                circularity = (4.0 * math.pi * area) / (perim * perim)
                if circularity < 0.56:
                    continue
                sx = origin_x + cx_rel
                sy = origin_y + y + h // 2
                if exclude_bars:
                    blocked = False
                    for bar in exclude_bars:
                        bx, by = bar[0], bar[1]
                        if abs(sx - bx) <= excl_dx and -excl_dy_up <= (sy - by) <= excl_dy_down:
                            blocked = True
                            break
                    if blocked:
                        continue
                found.append((area, sx, sy, color_name))
        found.sort(key=lambda t: t[0], reverse=True)
        return [(x, y, col) for _, x, y, col in found[:8]]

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
        "reforger",
        "championduplicator",
        "lesserchampionduplicator",
        "smallchampionduplicator",
        "lesserduplicator",
        "smallduplicator",
    })

    def __init__(self) -> None:
        self._templates: Dict[str, np.ndarray] = {}
        self._carousel_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}

    def load_icons(self) -> int:
        if not ICONS_ITEM_DIR.exists():
            return 0
        new_templates: Dict[str, np.ndarray] = {}
        for p in ICONS_ITEM_DIR.glob("*.png"):
            if p.stem.lower().endswith("radiant"):
                continue
            ik = normalize_item_key(p.stem)
            if not ik:
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue
            h, w = img.shape[:2]
            core = img[int(h * 0.14) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
            # Skip solid/blank CDN placeholder icons (std=0 causes TM_CCOEFF_NORMED to return 1.0!)
            if core.size > 0 and float(core.std()) >= 8.0:
                new_templates[ik] = cv2.resize(core, (24, 24), interpolation=cv2.INTER_AREA)
        self._templates = new_templates
        self._carousel_cache.clear()
        return len(new_templates)

    def scan_slots(self, win_bgr: np.ndarray, win_left: int, win_top: int, item_slots: List[List[int]]) -> List[Dict]:
        """Scan 10 item bench slots via translational 36x36 vs 24x24 matching (+ stacked-consumable & Radiant guards)."""
        templates = self._templates
        if win_bgr is None or win_bgr.size == 0 or not templates:
            return []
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
            # Detect stacked-consumable yellow number badge in top-left quadrant (e.g. Magnetic Remover x5)
            tl_hsv = cv2.cvtColor(slot_36[:15, :15], cv2.COLOR_BGR2HSV)
            has_stack_badge = float(((tl_hsv[:, :, 0] >= 16) & (tl_hsv[:, :, 0] <= 36) & (tl_hsv[:, :, 1] >= 130) & (tl_hsv[:, :, 2] >= 160)).mean()) > 0.18
            best_k = ""
            best_s = 0.0
            for ik, tmpl24 in templates.items():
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
            if best_k:
                is_radiant = False
                if best_k not in BASE_COMPONENTS_VI and best_k not in self.STACKABLE_CONSUMABLE_KEYS:
                    rim_hsv = cv2.cvtColor(slot_36, cv2.COLOR_BGR2HSV)
                    rh_v = rim_hsv[:, :, 0][rim_mask]
                    rs_v = rim_hsv[:, :, 1][rim_mask]
                    rv_v = rim_hsv[:, :, 2][rim_mask]
                    gold_white = (rv_v >= 200) & (
                        ((rh_v >= 12) & (rh_v <= 40) & (rs_v >= 55))
                        | ((rv_v >= 232) & (rs_v <= 75))
                    )
                    is_radiant = float(gold_white.mean()) >= 0.38 and float(rv_v.mean()) >= 170.0
                detected.append({
                    "slot": idx,
                    "key": best_k,
                    "name_vi": ITEM_VI_NAMES.get(best_k, best_k),
                    "is_component": best_k in BASE_COMPONENTS_VI,
                    "is_radiant": is_radiant,
                    "stacked": bool(has_stack_badge),
                    "score": round(best_s, 3),
                })
        return detected

    def scan_armory_modal(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        anvil_pending: bool = False,
    ) -> List[Dict[str, Any]]:
        """Dual-layout Armory / Anvil modal scanner (Layout A: 5 centered slots, Layout B: 4 centered Anvil slots)."""
        if win_bgr is None or win_bgr.size == 0 or not win:
            return []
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

        templates = self._templates
        min_score = 0.66 if anvil_pending else 0.78
        min_matches = 2 if anvil_pending else 3

        def _eval_layout(slots: List[Dict[str, Any]], layout_name: str) -> Tuple[int, int, float, List[Dict[str, Any]]]:
            dark_count = 0
            matched_dark = 0
            matched_scores: List[float] = []
            entries: List[Dict[str, Any]] = []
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
                txt_v = cv2.cvtColor(txt_roi, cv2.COLOR_BGR2HSV)[:, :, 2]
                if float(np.median(txt_v)) >= 105.0:
                    continue
                dark_count += 1

                best_k = ""
                best_s = 0.0
                if templates:
                    icon_roi = card[int(rh * 0.10) : int(rh * 0.58), int(rw * 0.18) : int(rw * 0.82)]
                    if icon_roi.size > 0 and float(icon_roi.std()) >= 10.0:
                        icon_52 = cv2.resize(icon_roi, (52, 52), interpolation=cv2.INTER_AREA)
                        for ik, tmpl24 in templates.items():
                            res = cv2.matchTemplate(icon_52, tmpl24, cv2.TM_CCOEFF_NORMED)
                            _, max_val, _, _ = cv2.minMaxLoc(res)
                            sc = float(max_val)
                            if sc >= min_score and sc > best_s:
                                best_s = sc
                                best_k = ik

                click_pt = sl.get("click_pt") or (int(rect[0]) + rw // 2, int(rect[1]) + rh // 2)
                click_xy = (int(click_pt[0]), int(click_pt[1]))
                slot_i = int(sl.get("index", i))
                if best_k:
                    matched_dark += 1
                    matched_scores.append(best_s)
                    entries.append({
                        "slot_idx": slot_i,
                        "index": slot_i,
                        "key": best_k,
                        "name": ITEM_VI_NAMES.get(best_k, best_k),
                        "rect": [int(rect[0]), int(rect[1]), rw, rh],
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
                        "rect": [int(rect[0]), int(rect[1]), rw, rh],
                        "click_pt": click_xy,
                        "score": 0.0,
                        "layout": layout_name,
                    })
            mean_sc = (sum(matched_scores) / len(matched_scores)) if matched_scores else 0.0
            return dark_count, matched_dark, mean_sc, entries

        evals = [
            ("armory_5", *_eval_layout(layout_a, "armory_5")),
            ("anvil_4", *_eval_layout(layout_b, "anvil_4")),
        ]
        # Valid layouts meeting dark-card & icon-match thresholds
        valid = [e for e in evals if e[1] >= 3 and e[2] >= min_matches]
        if valid:
            best = max(valid, key=lambda e: (e[2], e[3]))
            return best[4]

        # Anti-stuck fallback: if an Anvil was just opened and >=3 dark cards are visible,
        # return synthetic entries so the modal is ALWAYS dismissed cleanly.
        if anvil_pending:
            dark_only = [e for e in evals if e[1] >= 3]
            if dark_only:
                best = max(dark_only, key=lambda e: (e[2], e[3], 1 if e[0] == "anvil_4" else 0, e[1]))
                return [
                    {
                        "slot_idx": ent["slot_idx"],
                        "index": ent["index"],
                        "key": ent["key"],
                        "name": ent["name"] if ent["key"] else f"Món #{ent['slot_idx'] + 1}",
                        "rect": ent["rect"],
                        "click_pt": ent["click_pt"],
                        "score": ent["score"],
                    }
                    for ent in best[4]
                ]
        return []

    def scan_carousel_ring(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        stage_num: int = 2,
    ) -> Dict[str, Any]:
        """Scan Carousel arena ring for Tactician position and floating item icons (<10ms)."""
        if win_bgr is None or win_bgr.size == 0 or not win:
            return {"center_xy": (960, 505), "tactician_xy": None, "items": []}
        ih, iw = win_bgr.shape[:2]
        win_left = int(win.get("left", 0))
        win_top = int(win.get("top", 0))
        s = float(win.get("scale") or (ih / 1080.0))
        cx = float(win.get("cx", win_left + iw / 2.0))
        cy = win_top + 505.0 * s
        center_xy = (int(round(cx)), int(round(cy)))

        cx_rel = cx - win_left
        cy_rel = cy - win_top
        half_w = int(round(480.0 * s))
        half_h = int(round(340.0 * s))
        x0 = max(0, int(round(cx_rel)) - half_w)
        y0 = max(0, int(round(cy_rel)) - half_h)
        x1 = min(iw, int(round(cx_rel)) + half_w)
        y1 = min(ih, int(round(cy_rel)) + half_h)
        if x1 - x0 < 64 or y1 - y0 < 64:
            return {"center_xy": center_xy, "tactician_xy": None, "items": []}

        arena = win_bgr[y0:y1, x0:x1]
        ds = 0.5
        ah_w = max(32, int(round(arena.shape[1] * ds)))
        ah_h = max(32, int(round(arena.shape[0] * ds)))
        arena_half = cv2.resize(arena, (ah_w, ah_h), interpolation=cv2.INTER_AREA)

        tac_half = BoardVisionScanner.detect_tactician_bar(
            arena_half, origin_x=0, origin_y=0, scale=s * ds
        )
        tac_xy: Optional[Tuple[int, int]] = None
        if tac_half is not None:
            tac_xy = (
                int(round(win_left + x0 + tac_half[0] / ds)),
                int(round(win_top + y0 + tac_half[1] / ds)),
            )

        templates = self._templates
        if not templates:
            return {"center_xy": center_xy, "tactician_xy": tac_xy, "items": []}

        if stage_num <= 4:
            cand_keys = [k for k in BASE_COMPONENTS_VI.keys() if k in templates]
        else:
            cand_keys = [k for k in ITEM_ROLE_MAP.keys() if k in templates]
            if not cand_keys:
                cand_keys = [k for k in BASE_COMPONENTS_VI.keys() if k in templates]

        rx_h = max(1.0, 245.0 * s * ds)
        ry_h = max(1.0, 172.0 * s * ds)
        cx_h = (cx_rel - x0) * ds
        cy_h = (cy_rel - y0) * ds

        # Tight bounding box around the elliptical annulus (r_norm <= 1.45) to minimize matchTemplate area
        tw = max(10, int(round(22.0 * s * ds)))
        pad_px = tw + 4
        ax0 = max(0, int(math.floor(cx_h - rx_h * 1.45)) - pad_px)
        ay0 = max(0, int(math.floor(cy_h - ry_h * 1.45)) - pad_px)
        ax1 = min(ah_w, int(math.ceil(cx_h + rx_h * 1.45)) + pad_px)
        ay1 = min(ah_h, int(math.ceil(cy_h + ry_h * 1.45)) + pad_px)
        ann_bgr = arena_half[ay0:ay1, ax0:ax1]
        sub_h, sub_w = ann_bgr.shape[:2]
        if tw >= sub_w - 2 or tw >= sub_h - 2:
            return {"center_xy": center_xy, "tactician_xy": tac_xy, "items": []}

        ann_gray = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2GRAY)
        rm_h = sub_h - tw + 1
        rm_w = sub_w - tw + 1
        yy, xx = np.ogrid[:rm_h, :rm_w]
        dx_n = ((xx + ax0 + tw * 0.5) - cx_h) / rx_h
        dy_n = ((yy + ay0 + tw * 0.5) - cy_h) / ry_h
        r_sq = dx_n * dx_n + dy_n * dy_n
        outside_annulus = (r_sq < (0.45 * 0.45)) | (r_sq > (1.45 * 1.45))
        if bool(outside_annulus.all()):
            return {"center_xy": center_xy, "tactician_xy": tac_xy, "items": []}

        # Two-stage coarse grayscale screening (>=0.56) -> exact local 3-channel BGR verification (>=0.68)
        raw_hits: List[Tuple[float, str, float, float]] = []
        coarse_thresh = 0.56
        fine_thresh = 0.68
        peak_min_d2 = max(9, (tw // 2) ** 2)

        for ik in cand_keys:
            ck = (ik, tw)
            cached = self._carousel_cache.get(ck)
            if cached is None:
                if len(self._carousel_cache) >= 512:
                    self._carousel_cache.clear()
                tmpl_bgr = cv2.resize(templates[ik], (tw, tw), interpolation=cv2.INTER_AREA)
                tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)
                cached = (tmpl_bgr, tmpl_gray)
                self._carousel_cache[ck] = cached
            tmpl_bgr, tmpl_gray = cached

            res_g = cv2.matchTemplate(ann_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
            res_g[outside_annulus] = -1.0
            ys, xs = np.where(res_g >= coarse_thresh)
            if ys.size == 0:
                continue
            g_scores = res_g[ys, xs]
            order = np.argsort(g_scores)[::-1]
            local_peaks: List[Tuple[int, int]] = []
            for idx_o in order:
                py = int(ys[idx_o])
                px = int(xs[idx_o])
                if any(((px - lx) ** 2 + (py - ly) ** 2) < peak_min_d2 for lx, ly in local_peaks):
                    continue
                local_peaks.append((px, py))
                # Verify exact 3-channel BGR score in a tiny local patch around coarse peak
                px0 = max(0, px - 2)
                py0 = max(0, py - 2)
                px1 = min(sub_w, px + tw + 2)
                py1 = min(sub_h, py + tw + 2)
                patch = ann_bgr[py0:py1, px0:px1]
                if patch.shape[0] < tw or patch.shape[1] < tw:
                    continue
                res_b = cv2.matchTemplate(patch, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
                _, max_b, _, max_loc = cv2.minMaxLoc(res_b)
                sc_val = float(max_b)
                if sc_val >= fine_thresh:
                    bx = px0 + max_loc[0]
                    by = py0 + max_loc[1]
                    ix_abs = win_left + x0 + (ax0 + bx + tw * 0.5) / ds
                    iy_abs = win_top + y0 + (ay0 + by + tw * 0.5) / ds
                    raw_hits.append((sc_val, ik, ix_abs, iy_abs))
                if len(local_peaks) >= 8:
                    break

        # Non-Maximum Suppression across all items (radius = 44 * s)
        raw_hits.sort(key=lambda t: t[0], reverse=True)
        nms_r2 = (44.0 * s) ** 2
        kept: List[Tuple[float, str, float, float]] = []
        for sc_val, ik, ix_abs, iy_abs in raw_hits:
            if any(((ix_abs - kx) ** 2 + (iy_abs - ky) ** 2) < nms_r2 for _, _, kx, ky in kept):
                continue
            kept.append((sc_val, ik, ix_abs, iy_abs))
            if len(kept) >= 12:
                break

        items_out = [
            {
                "key": ik,
                "xy": (int(round(ix_abs)), int(round(iy_abs + 54.0 * s))),
                "score": round(sc_val, 3),
            }
            for sc_val, ik, ix_abs, iy_abs in kept
        ]
        return {
            "center_xy": center_xy,
            "tactician_xy": tac_xy,
            "items": items_out,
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
        modal_cy = win_top + 535.0 * s
        cards: List[Dict[str, Any]] = []
        for idx, dx in enumerate((-430.0, 0.0, 430.0)):
            card_cx = cx + dx * s
            card_x = int(round(card_cx - 170.0 * s))
            card_y = int(round(modal_cy - 260.0 * s))
            card_w = max(1, int(round(340.0 * s)))
            card_h = max(1, int(round(520.0 * s)))
            card_bottom = card_y + card_h
            cards.append({
                "index": idx,
                "card_rect": [card_x, card_y, card_w, card_h],
                "icon_rect": [
                    int(round(card_cx - 88.0 * s)),
                    int(round(card_y + 70.0 * s)),
                    max(1, int(round(176.0 * s))),
                    max(1, int(round(152.0 * s))),
                ],
                "title_search_rect": [
                    int(round(card_cx - 134.0 * s)),
                    int(round(card_y + 233.0 * s)),
                    max(1, int(round(268.0 * s))),
                    max(1, int(round(96.0 * s))),
                ],
                "title_rect": [
                    int(round(card_cx - 130.0 * s)),
                    int(round(card_y + 245.0 * s)),
                    max(1, int(round(260.0 * s))),
                    max(1, int(round(62.0 * s))),
                ],
                "reroll_rect": [
                    int(round(card_cx - 56.0 * s)),
                    int(round(card_bottom + 53.0 * s)),
                    max(1, int(round(112.0 * s))),
                    max(1, int(round(58.0 * s))),
                ],
                "click_pt": (int(round(card_cx)), int(round(modal_cy))),
                "reroll_pt": (int(round(card_cx)), int(round(card_bottom + 82.0 * s))),
            })
        return cards

    @staticmethod
    def _rebuild_card_dict(
        idx: int,
        abs_x: int,
        abs_y: int,
        w: int,
        h: int,
        hud_scale: float,
    ) -> Dict[str, Any]:
        """Rebuild all derived sub-rectangles & click points from a refined card_rect."""
        s = max(0.4, float(hud_scale))
        s_card = max(0.4, float(h) / 520.0)
        card_cx = abs_x + w * 0.5
        card_bottom = abs_y + h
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
                int(round(card_cx - 134.0 * s_card)),
                int(round(abs_y + 233.0 * s_card)),
                max(1, int(round(268.0 * s_card))),
                max(1, int(round(96.0 * s_card))),
            ],
            "title_rect": [
                int(round(card_cx - 130.0 * s_card)),
                int(round(abs_y + 245.0 * s_card)),
                max(1, int(round(260.0 * s_card))),
                max(1, int(round(62.0 * s_card))),
            ],
            "reroll_rect": [
                int(round(card_cx - 56.0 * s)),
                int(round(card_bottom + 53.0 * s)),
                max(1, int(round(112.0 * s))),
                max(1, int(round(58.0 * s))),
            ],
            "click_pt": (int(round(card_cx)), int(round(abs_y + h * 0.5))),
            "reroll_pt": (int(round(card_cx)), int(round(card_bottom + 82.0 * s))),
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
            nom_clean.append(AugmentModalScanner._rebuild_card_dict(idx, int(cr[0]), int(cr[1]), rw, rh, s))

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
                AugmentModalScanner._rebuild_card_dict(idx, win_left + rx, win_top + ry, rw, rh, s)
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

        # Fast-path lock on exact nominal UE 5.7 coordinates when all 3 card interiors are pitch dark (<60).
        # Prevents ornate curved Set 19 Prismatic speaker borders or bright Loot Orbs near the top edge
        # (e.g. live Stage 4-2) from pulling straight-line edge refinement off-center!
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

        # Strict pass: 3/3 dark smooth cards + symmetric layout (handles drifted/shifted modal layouts)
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
                if icon_gold >= 0.08 and icon_gold > icon_violet * 2.0:
                    return "Gold", round(min(0.99, 0.72 + icon_gold * 1.4), 3)
                if icon_violet >= 0.045 and icon_white >= 0.04 and icon_gold < 0.04:
                    return "Prismatic", round(min(0.99, 0.72 + (icon_violet + icon_white) * 1.2), 3)
                if icon_white >= 0.05 and icon_violet < 0.04 and icon_gold < 0.03:
                    return "Silver", round(min(0.96, 0.68 + icon_white * 1.4), 3)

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

        hsv = cv2.cvtColor(reroll_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        v_p10 = float(np.percentile(v_ch, 10))
        v_p95 = float(np.percentile(v_ch, 95))
        v_span = v_p95 - v_p10

        # Inner core white icon/text check
        y0, y1 = int(rh * 0.12), max(int(rh * 0.12) + 1, int(rh * 0.88))
        x0, x1 = int(rw * 0.08), max(int(rw * 0.08) + 1, int(rw * 0.92))
        s_core = s_ch[y0:y1, x0:x1]
        v_core = v_ch[y0:y1, x0:x1]
        white_ratio = float(((v_core >= 175) & (s_core <= 95)).mean())

        # Bright cyan/teal OR UE 5.7 Set 19 gold-bordered reroll button with gold ↻ refresh arrow
        cyan_teal = (h_ch >= 76) & (h_ch <= 112) & (s_ch >= 70) & (v_ch >= 115)
        gold_rim = (h_ch >= 14) & (h_ch <= 36) & (s_ch >= 80) & (v_ch >= 120)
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
        """Dynamically locate the 1- or 2-line white title ROI inside card_bgr (y=33%..58%), returning (x, y, w, h)."""
        if card_bgr is None or card_bgr.size == 0:
            return None
        ch, cw = card_bgr.shape[:2]
        if ch < 40 or cw < 40:
            return None
        s = max(0.4, float(hud_scale or 1.0))

        sy0 = int(round(ch * 0.47))
        sy1 = int(round(ch * 0.65))
        sx0 = int(round(cw * 0.13))
        sx1 = int(round(cw * 0.87))
        if sy1 - sy0 < 12 or sx1 - sx0 < 20:
            return None

        band = card_bgr[sy0:sy1, sx0:sx1]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 105)).astype(np.uint8)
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
            raw_runs.append((run_start, band.shape[0] - 1))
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
        lines = [
            (y0, y1)
            for y0, y1 in merged
            if (y1 - y0 + 1) >= min_line_h and int(mask[y0 : y1 + 1, :].sum()) >= min_line_px
        ]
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

        x = max(sx0, sx0 + rx0 - pad_x)
        x2 = min(sx1, sx0 + rx1 + 1 + pad_x)
        y = max(max(0, sy0 - max(2, int(round(4.0 * s)))), sy0 + top_y - pad_top)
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
            })

        # CRITICAL ANTI-FALSE-POSITIVE GATE when log_modal_open=False
        if not log_modal_open:
            if metallic_count < 2 or title_band_count < 2:
                return None
            if any(c["_title_bgr"] is None or c["_title_bgr"].size == 0 for c in staged):
                return None

        out_cards: List[Dict[str, Any]] = []
        non_empty_ocr = 0
        for item in staged:
            tbgr = item.pop("_title_bgr")
            raw_title = ""
            if ocr is not None and tbgr is not None and tbgr.size > 0:
                if hasattr(ocr, "read_augment_title"):
                    raw_title = ocr.read_augment_title(tbgr, hud_scale=hud_scale)
                elif hasattr(ocr, "read_text_line_word_split"):
                    raw_title = ocr.read_text_line_word_split(tbgr)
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
