"""High-speed Hybrid OpenCV + Cost-Border + Nameplate OCR Scanners for TFT PC Shop, Board, Items & Orbs."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import CUSTOM_TEMPLATES_DIR, ICONS_CHAMP_DIR, ICONS_ITEM_DIR
from ..data.game_constants import (
    BASE_COMPONENTS_VI,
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
        """Detect 'Sell for Xg' dark-red/amber full-width overlay when dragging a unit over the shop."""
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

        bottom_red = float(red_amber[int(sh * 0.78) : int(sh * 0.98), int(sw * 0.05) : int(sw * 0.95)].mean())
        if bottom_red >= 0.48 and red_fifths >= 4:
            gray = cv2.cvtColor(shop_bgr, cv2.COLOR_BGR2GRAY)
            mid_gray = gray[int(sh * 0.15) : int(sh * 0.75), int(sw * 0.08) : int(sw * 0.92)]
            if mid_gray.size > 0 and float(mid_gray.std()) < 48.0:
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
        return len(new_templates)

    def scan_slots(self, win_bgr: np.ndarray, win_left: int, win_top: int, item_slots: List[List[int]]) -> List[Dict]:
        """Scan 10 item bench slots via translational 36x36 vs 24x24 matching (+ stacked-consumable & Radiant guards)."""
        templates = self._templates
        if win_bgr is None or win_bgr.size == 0 or not templates:
            return []
        ih, iw = win_bgr.shape[:2]
        detected: List[Dict] = []
        empty_streak = 0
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
            if float(crop.std()) < 18.0:
                empty_streak += 1
                if empty_streak >= 2:
                    break
                continue
            empty_streak = 0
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
                    "score": round(best_s, 3),
                })
        return detected
