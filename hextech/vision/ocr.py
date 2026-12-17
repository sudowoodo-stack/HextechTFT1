"""HSV white-digit & ddddocr Vietnamese OCR Engine: Gold coin-anchor, Level/XP, Shop Nameplate, 3-Augment Cards."""

from __future__ import annotations

import difflib
import re
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import DIGIT_TEMPLATES_DIR, ensure_dirs
from ..data.game_constants import strip_accents

try:
    import ddddocr  # type: ignore
except Exception:
    ddddocr = None


def _ensure_digit_templates() -> Dict[str, np.ndarray]:
    """Generate clean procedural 0-9 tight-cropped grayscale templates if missing, then load into RAM."""
    ensure_dirs()
    templates: Dict[str, np.ndarray] = {}
    font = None
    for font_name in ("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(font_name, 26)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    for d in "0123456789":
        p = DIGIT_TEMPLATES_DIR / f"{d}.png"
        if not p.exists():
            canvas = Image.new("L", (40, 44), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 4), d, fill=255, font=font)
            arr = np.asarray(canvas, dtype=np.uint8)
            ys, xs = np.where(arr > 80)
            if len(xs) > 0 and len(ys) > 0:
                crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                cv2.imwrite(str(p), crop)
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is not None and img.size > 0:
            ys, xs = np.where(img > 70)
            if len(xs) > 0 and len(ys) > 0:
                img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            templates[d] = img
    return templates


class TFTOcrEngine:
    """Fast multi-scale digit template matching + HSV coin-anchor + ddddocr Vietnamese/English OCR."""

    def __init__(self) -> None:
        self.digit_templates: Dict[str, np.ndarray] = _ensure_digit_templates()
        self._ocr_lock = threading.Lock()
        self._ocr_inst = None
        if ddddocr is not None:
            try:
                self._ocr_inst = ddddocr.DdddOcr(show_ad=False)
            except Exception:
                self._ocr_inst = None

    @property
    def has_ddddocr(self) -> bool:
        return self._ocr_inst is not None

    @staticmethod
    def filter_white_hud_text(bgr: np.ndarray, val_min: int = 165, sat_max: int = 80) -> np.ndarray:
        """Isolate crisp white HUD digits/letters via HSV (strips gold coins, frames, XP bar)."""
        if bgr is None or bgr.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([0, 0, val_min], dtype=np.uint8),
            np.array([180, sat_max, 255], dtype=np.uint8),
        )
        return mask

    def _classify_mask_ocr(self, mask: np.ndarray) -> str:
        """Run ddddocr on a clean binary white-on-black mask (inverted to black-on-white with padding)."""
        if self._ocr_inst is None or mask is None or mask.size == 0:
            return ""
        # Invert to dark text on white background with border padding -> much higher ddddocr accuracy
        inv = cv2.bitwise_not(mask)
        padded = cv2.copyMakeBorder(inv, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
        ok, buf = cv2.imencode(".png", padded)
        if not ok:
            return ""
        try:
            with self._ocr_lock:
                return (self._ocr_inst.classification(buf.tobytes()) or "").strip()
        except Exception:
            return ""

    def _match_digits_multiscale(self, gray: np.ndarray, min_score: float = 0.62) -> Optional[int]:
        """Recognize an integer (0..999) via multi-scale template matching with baseline filtering."""
        if gray is None or gray.size == 0 or not self.digit_templates:
            return None
        gh, gw = gray.shape[:2]
        if gh < 6 or gw < 4:
            return None

        best_val: Optional[int] = None
        best_avg_score = 0.0

        for scale in (0.72, 0.85, 1.0, 1.15, 1.28):
            hits: List[Tuple[int, int, int, float, str]] = []
            for digit, tmpl in self.digit_templates.items():
                tw = max(3, int(round(tmpl.shape[1] * scale)))
                th = max(5, int(round(tmpl.shape[0] * scale)))
                if th >= gh or tw >= gw:
                    continue
                resized = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(gray, resized, cv2.TM_CCOEFF_NORMED)
                loc_y, loc_x = np.where(res >= min_score)
                for y, x in zip(loc_y.tolist(), loc_x.tolist()):
                    hits.append((x, y, tw, float(res[y, x]), digit))

            if not hits:
                continue

            hits.sort(key=lambda h: h[3], reverse=True)
            kept: List[Tuple[int, int, int, float, str]] = []
            for h in hits:
                if all(abs(h[0] - k[0]) >= max(4, min(h[2], k[2]) * 0.55) for k in kept):
                    kept.append(h)

            if not kept:
                continue
            median_y = float(np.median([k[1] for k in kept]))
            aligned = [k for k in kept if abs(k[1] - median_y) <= max(4.0, gh * 0.24)]
            if not aligned or len(aligned) > 3:
                continue
            aligned.sort(key=lambda k: k[0])
            avg_score = sum(k[3] for k in aligned) / len(aligned)
            num_str = "".join(k[4] for k in aligned)
            if num_str.isdigit() and avg_score > best_avg_score:
                val = int(num_str)
                if 0 <= val <= 999:
                    best_avg_score = avg_score
                    best_val = val

        return best_val

    def read_gold(self, bgr: np.ndarray) -> Optional[int]:
        """Read player gold (0..999) via HSV white-digit filtering + ddddocr (Beaufort font) + multiscale fallback."""
        if bgr is None or bgr.size == 0:
            return None
        mask = self.filter_white_hud_text(bgr)
        if mask.shape[0] < 24:
            mask = cv2.resize(mask, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        # Prefer ddddocr first on real TFT Beaufort font (fixes '52' -> '5' template misses)
        if self._ocr_inst is not None:
            raw = self._classify_mask_ocr(mask)
            trans = str.maketrans({"o": "0", "O": "0", "D": "0", "l": "1", "I": "1", "|": "1", "s": "5", "S": "5", "b": "8", "B": "8", "z": "2", "Z": "2"})
            digits = re.sub(r"[^0-9]", "", raw.translate(trans))
            if digits and len(digits) <= 3:
                return int(digits)
        val = self._match_digits_multiscale(mask, min_score=0.60)
        if val is not None:
            return val
        return None

    def read_gold_with_coin_anchor(self, wide_bgr: np.ndarray) -> Optional[int]:
        """Locate golden coin icon in gold_wide_rect via HSV and crop digits tightly to its right."""
        if wide_bgr is None or wide_bgr.size == 0:
            return None
        hsv = cv2.cvtColor(wide_bgr, cv2.COLOR_BGR2HSV)
        coin_mask = cv2.inRange(
            hsv,
            np.array([15, 130, 150], dtype=np.uint8),
            np.array([36, 255, 255], dtype=np.uint8),
        )
        cnts, _ = cv2.findContours(coin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ih, iw = wide_bgr.shape[:2]
        coin_box = None
        best_area = 0.0
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            area = float(w * h)
            if 25 <= area <= ih * ih * 0.8 and 0.55 <= (w / max(1.0, float(h))) <= 1.65:
                if area > best_area:
                    best_area = area
                    coin_box = (x, y, w, h)
        if coin_box is not None:
            cx, cy, cw, ch = coin_box
            x0 = min(iw - 2, cx + cw + 1)
            x1 = min(iw, x0 + max(int(ih * 1.45), int(cw * 4.2)))
            y0 = max(0, cy - 4)
            y1 = min(ih, cy + ch + 4)
            if x1 > x0 + 6 and y1 > y0 + 6:
                roi_crop = wide_bgr[y0:y1, x0:x1]
                roi_mask = self.filter_white_hud_text(roi_crop)
                if float(roi_mask.mean()) < 0.8:
                    return None
                val = self.read_gold(roi_crop)
                if val is not None:
                    return val
        return self.read_gold(wide_bgr)

    @staticmethod
    def _normalize_level_suffix(token: str) -> Optional[int]:
        """Fix common OCR confusions in 'Cấp N' ('S'->'5', 'l0'->'10', 'B'->'8', 'O'->'0')."""
        trans = str.maketrans({
            "s": "5", "S": "5",
            "l": "1", "I": "1", "|": "1", "!": "1",
            "o": "0", "O": "0", "D": "0",
            "b": "8", "B": "8", "g": "9", "q": "9",
            "z": "2", "Z": "2", "G": "6", "A": "4",
        })
        cleaned = re.sub(r"[^0-9]", "", token.translate(trans))
        if not cleaned:
            return None
        val = int(cleaned)
        return val if 1 <= val <= 11 else None

    def read_level(self, bgr: np.ndarray) -> Optional[int]:
        """Read player level (1..11) from 'Cấp X' / 'Lvl X' panel."""
        if bgr is None or bgr.size == 0:
            return None
        mask = self.filter_white_hud_text(bgr)
        ocr_mask = mask
        if ocr_mask.shape[0] < 42:
            scale = max(1.6, 44.0 / max(1, ocr_mask.shape[0]))
            ocr_mask = cv2.resize(ocr_mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if self._ocr_inst is not None:
            raw = self._classify_mask_ocr(ocr_mask)
            if raw:
                m = re.search(
                    r"(?:c[aâăáàảãạấầẩẫậ]p|cap|c[a-z]?p|lvl\.?|lv\.?|ap)\s*[:\-]?\s*([0-9sSlI|!oODbGBzZqgA]{1,2})\b",
                    raw,
                    flags=re.I,
                )
                if m:
                    lv = self._normalize_level_suffix(m.group(1))
                    if lv is not None:
                        return lv
                m_trail = re.search(r"(\d{1,2})\s*$", raw)
                if m_trail:
                    val = int(m_trail.group(1))
                    if 1 <= val <= 11:
                        return val
        h, w = mask.shape[:2]
        right_crop = mask[:, int(w * 0.42) :]
        val = self._match_digits_multiscale(right_crop, min_score=0.58)
        if val is not None and 1 <= val <= 11:
            return val
        return None

    def read_xp(self, bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Read XP progress ('2/6', '10/18', '44/68', 'MAX', etc.) next to Level label."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return None, None
        mask = self.filter_white_hud_text(bgr, val_min=140, sat_max=95)
        if mask.shape[0] < 44:
            scale = max(1.6, 46.0 / max(1, mask.shape[0]))
            mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        raw = self._classify_mask_ocr(mask)
        if not raw:
            return None, None
        if "max" in raw.lower():
            return 0, 0
        trans = str.maketrans({
            "o": "0", "O": "0", "D": "0",
            "l": "1", "I": "1", "|": "1",
            "s": "5", "S": "5",
            "b": "8", "B": "8",
            "z": "2", "Z": "2",
            "G": "6", "A": "4",
        })
        norm = raw.translate(trans)
        m = re.search(r"(\d{1,3})\s*/\s*(\d{1,3})", norm)
        if m:
            cur, max_xp = int(m.group(1)), int(m.group(2))
            if max_xp > 0 and 0 <= cur <= max_xp:
                return cur, max_xp
        digits = re.sub(r"[^0-9]", "", norm)
        for valid_max in (100, 84, 80, 76, 68, 60, 56, 48, 40, 36, 34, 32, 20, 18, 10, 6, 4, 2):
            ms = str(valid_max)
            if digits.endswith(ms) and len(digits) > len(ms):
                cur = int(digits[: -len(ms)])
                if 0 <= cur <= valid_max:
                    return cur, valid_max
        return None, None

    def read_stage(self, bgr: np.ndarray) -> Optional[str]:
        """Read current stage ('1-2', '2-2', '4-2', etc.) from top-center warm-cream stage text."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return None
        mask = self.filter_white_hud_text(bgr, val_min=145, sat_max=100)
        if mask.shape[0] < 42:
            scale = max(1.6, 44.0 / max(1, mask.shape[0]))
            mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        raw = self._classify_mask_ocr(mask)
        if not raw:
            return None
        trans = str.maketrans({
            "l": "1", "I": "1", "|": "1",
            "z": "2", "Z": "2",
            "s": "5", "S": "5",
            "b": "8", "B": "8",
            "G": "6", "A": "4",
            "o": "0", "O": "0",
        })
        norm = raw.translate(trans)

        def _valid_stage(s_val: int, r_val: int) -> Optional[str]:
            if not (1 <= s_val <= 8 and 1 <= r_val <= 7):
                return None
            if s_val == 1 and r_val > 4:
                return None
            return f"{s_val}-{r_val}"

        m = re.search(r"([1-8])\s*[-–_:.]\s*([1-7])", norm)
        if m:
            res = _valid_stage(int(m.group(1)), int(m.group(2)))
            if res:
                return res
        digits = re.sub(r"[^0-9]", "", norm)
        if len(digits) == 2:
            res = _valid_stage(int(digits[0]), int(digits[1]))
            if res:
                return res
        return None

    def read_text_line_word_split(self, bgr: np.ndarray) -> str:
        """Split a white text line into horizontal words before running ddddocr (ideal for Vietnamese augments)."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return ""
        mask = self.filter_white_hud_text(bgr, val_min=160, sat_max=85)
        if mask.shape[0] < 24:
            mask = cv2.resize(mask, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        col_sum = mask.sum(axis=0)
        in_word = False
        words: List[Tuple[int, int]] = []
        start = 0
        gap_count = 0
        for x, val in enumerate(col_sum):
            if val > 0:
                if not in_word:
                    start = x
                    in_word = True
                gap_count = 0
            else:
                if in_word:
                    gap_count += 1
                    if gap_count >= 5:
                        words.append((start, x - gap_count + 1))
                        in_word = False
        if in_word:
            words.append((start, len(col_sum)))

        tokens: List[str] = []
        for x0, x1 in words:
            if x1 - x0 < 3:
                continue
            crop = mask[:, max(0, x0 - 2) : min(mask.shape[1], x1 + 2)]
            t = self._classify_mask_ocr(crop)
            if t:
                tokens.append(t)
        return " ".join(tokens)

    def read_round_timer(self, bgr: np.ndarray) -> Optional[int]:
        """Read UE 5.7 top-center round countdown seconds (0..60) from timer_rect."""
        val = self.read_gold(bgr)
        if val is not None and 0 <= val <= 60:
            return val
        return None

    def read_shop_card_name(
        self,
        slot_bgr: np.ndarray,
        champ_name_index: List[Tuple[str, str, int]],
        cost_hint: Optional[int] = None,
    ) -> Optional[Tuple[str, float]]:
        """Read bottom-left champion nameplate of a TFT PC shop card via ddddocr and fuzzy-match against Set 19 names.

        champ_name_index: [(champ_key, normalized_name, cost), ...]
        """
        if self._ocr_inst is None or slot_bgr is None or slot_bgr.size == 0 or not champ_name_index:
            return None
        sh, sw = slot_bgr.shape[:2]
        # Tight bottom-left strip (y=80%..96%) avoids bright top divider line that previously blurred 'Annie'->'amie'
        strip = slot_bgr[int(sh * 0.80) : int(sh * 0.96), int(sw * 0.03) : int(sw * 0.76)]
        if strip.size == 0:
            return None
        mask = self.filter_white_hud_text(strip, val_min=160, sat_max=85)
        if float(mask.mean()) < 2.5:
            return None
        if mask.shape[0] < 26:
            mask = cv2.resize(mask, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        raw = self._classify_mask_ocr(mask)
        if not raw or len(raw) < 2:
            return None
        q_raw = re.sub(r"[^a-z0-9]", "", strip_accents(raw).lower())
        if len(q_raw) < 2:
            return None
        q = q_raw.translate(str.maketrans({"0": "o", "1": "i", "5": "s"}))

        best_key: Optional[str] = None
        best_score = 0.0
        for ck, norm_name, cost in champ_name_index:
            ratio = difflib.SequenceMatcher(None, q, norm_name).ratio()
            if q == norm_name or q_raw == norm_name:
                ratio = 1.0
            elif min(len(q), len(norm_name)) >= 3 and (q in norm_name or norm_name in q):
                ratio = max(ratio, 0.86)
            if cost_hint is not None and cost_hint == (5 if cost >= 5 else cost):
                ratio += 0.06
            if ratio > best_score:
                best_score = ratio
                best_key = ck

        if best_key and best_score >= 0.66:
            return best_key, min(0.99, round(best_score, 3))
        return None

    def detect_and_read_augment_cards(
        self,
        win_bgr: np.ndarray,
        win_left: int,
        win_top: int,
        augment_cards: List[Dict],
    ) -> List[str]:
        """Detect if the 3-Augment selection modal is currently open and read all 3 Vietnamese/English titles."""
        if self._ocr_inst is None or win_bgr is None or win_bgr.size == 0 or len(augment_cards) != 3:
            return []
        ih, iw = win_bgr.shape[:2]

        # Guard against combat floating damage numbers: verify >= 2 of 3 card bodies are dark modal backdrops
        dark_cards = 0
        for card in augment_cards:
            crect = card.get("card_rect")
            if not crect or len(crect) < 4:
                continue
            cx0 = max(0, int(crect[0]) - win_left)
            cy0 = max(0, int(crect[1]) - win_top)
            cx1 = min(iw, int(crect[0]) - win_left + int(crect[2]))
            cy1 = min(ih, int(crect[1]) - win_top + int(crect[3]))
            cw, ch = cx1 - cx0, cy1 - cy0
            if cw < 20 or ch < 40:
                continue
            body = win_bgr[cy0:cy1, cx0:cx1]
            v_chan = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)[:, :, 2]
            x_a, x_b = int(cw * 0.10), max(int(cw * 0.10) + 1, int(cw * 0.90))
            upper = v_chan[int(ch * 0.06) : max(int(ch * 0.06) + 1, int(ch * 0.20)), x_a:x_b]
            lower = v_chan[int(ch * 0.74) : max(int(ch * 0.74) + 1, int(ch * 0.92)), x_a:x_b]
            samples = np.concatenate([upper.ravel(), lower.ravel()])
            if samples.size > 0 and float(np.median(samples)) < 105.0:
                dark_cards += 1
        if dark_cards < 2:
            return []

        crops: List[np.ndarray] = []
        for card in augment_cards:
            rx, ry, rw, rh = card["title_rect"]
            x0, y0 = rx - win_left, ry - win_top
            if x0 < 0 or y0 < 0 or x0 + rw > iw or y0 + rh > ih:
                return []
            crop = win_bgr[y0 : y0 + rh, x0 : x0 + rw]
            # Every open augment title bar has bright white text over dark backdrop
            wmask = self.filter_white_hud_text(crop, val_min=175, sat_max=70)
            white_ratio = float((wmask > 0).mean())
            if not (0.015 <= white_ratio <= 0.35):
                return []
            crops.append(crop)

        titles = [self.read_text_line_word_split(c) for c in crops]
        if sum(1 for t in titles if len(t.strip()) >= 3) < 2:
            return []
        return titles
