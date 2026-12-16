"""HSV white-digit OCR engine: procedural tight-cropped digit templates + optional ddddocr fallback."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import DIGIT_TEMPLATES_DIR, ensure_dirs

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
            # Tight-crop to ink bounds so adjacent digits don't bleed into each other
            ys, xs = np.where(img > 70)
            if len(xs) > 0 and len(ys) > 0:
                img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            templates[d] = img
    return templates


class TFTOcrEngine:
    """Fast multi-scale digit template matching + HSV white-text filtering + optional ddddocr."""

    def __init__(self) -> None:
        self.digit_templates: Dict[str, np.ndarray] = _ensure_digit_templates()
        self._ocr_inst = None
        if ddddocr is not None:
            try:
                self._ocr_inst = ddddocr.DdddOcr(show_ad=False)
            except Exception:
                self._ocr_inst = None

    @staticmethod
    def filter_white_hud_text(bgr: np.ndarray) -> np.ndarray:
        """Isolate crisp white HUD digits/letters via HSV (strips gold coins, yellow frames, XP bar)."""
        if bgr is None or bgr.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Low saturation + high value = white/bright cream HUD typography
        mask = cv2.inRange(hsv, np.array([0, 0, 165], dtype=np.uint8), np.array([180, 75, 255], dtype=np.uint8))
        return mask

    def _match_digits_multiscale(self, gray: np.ndarray, min_score: float = 0.62) -> Optional[int]:
        """Recognize an integer (0..999) via multi-scale template matching with horizontal baseline filtering."""
        if gray is None or gray.size == 0 or not self.digit_templates:
            return None
        gh, gw = gray.shape[:2]
        if gh < 6 or gw < 4:
            return None

        best_val: Optional[int] = None
        best_avg_score = 0.0

        for scale in (0.75, 0.88, 1.0, 1.12, 1.25):
            hits: List[Tuple[int, int, int, float, str]] = []  # (x, y, w, score, digit)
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

            # Non-maximum suppression along X axis
            hits.sort(key=lambda h: h[3], reverse=True)
            kept: List[Tuple[int, int, int, float, str]] = []
            for h in hits:
                if all(abs(h[0] - k[0]) >= max(4, min(h[2], k[2]) * 0.55) for k in kept):
                    kept.append(h)

            if not kept:
                continue
            # Keep only digits aligned to the dominant vertical baseline
            median_y = float(np.median([k[1] for k in kept]))
            aligned = [k for k in kept if abs(k[1] - median_y) <= max(4.0, gh * 0.22)]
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
        """Read player gold (0..999) from gold ROI using HSV white-digit isolation + template matching."""
        if bgr is None or bgr.size == 0:
            return None
        mask = self.filter_white_hud_text(bgr)
        # Upscale slightly if small
        if mask.shape[0] < 24:
            mask = cv2.resize(mask, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        val = self._match_digits_multiscale(mask, min_score=0.60)
        if val is not None:
            return val
        if self._ocr_inst is not None:
            try:
                ok, buf = cv2.imencode(".png", mask)
                if ok:
                    raw = self._ocr_inst.classification(buf.tobytes())
                    digits = re.sub(r"[^0-9]", "", raw or "")
                    if digits and len(digits) <= 3:
                        return int(digits)
            except Exception:
                pass
        return None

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
        cleaned = token.translate(trans)
        cleaned = re.sub(r"[^0-9]", "", cleaned)
        if not cleaned:
            return None
        val = int(cleaned)
        return val if 1 <= val <= 11 else None

    def read_level(self, bgr: np.ndarray) -> Optional[int]:
        """Read player level (1..11) from 'Cấp X' / 'Lvl X' panel."""
        if bgr is None or bgr.size == 0:
            return None
        mask = self.filter_white_hud_text(bgr)
        # Right half usually holds the numeric digit(s) after 'Cấp ' / 'Lvl '
        h, w = mask.shape[:2]
        right_crop = mask[:, int(w * 0.42) :]
        val = self._match_digits_multiscale(right_crop, min_score=0.58)
        if val is not None and 1 <= val <= 11:
            return val
        if self._ocr_inst is not None:
            try:
                ok, buf = cv2.imencode(".png", mask)
                if ok:
                    raw = self._ocr_inst.classification(buf.tobytes()) or ""
                    m = re.search(
                        r"(?:c[aâăáàảãạấầẩẫậ]p|cap|c[a-z]?p|lv\.?|lvl\.?|ap)\s*[:\-]?\s*([0-9sSlI|!oODbGBzZqgA]{1,2})\b",
                        raw,
                        flags=re.I,
                    )
                    if m:
                        return self._normalize_level_suffix(m.group(1))
                    # Fallback last token
                    return self._normalize_level_suffix(raw[-2:])
            except Exception:
                pass
        return None

    def read_xp(self, bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Read XP progress ('2/6', '44/68', etc.) next to Level label."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return None, None
        mask = self.filter_white_hud_text(bgr)
        try:
            ok, buf = cv2.imencode(".png", mask)
            if not ok:
                return None, None
            raw = self._ocr_inst.classification(buf.tobytes()) or ""
            m = re.search(r"(\d{1,2})\s*/\s*(\d{1,3})", raw)
            if m:
                return int(m.group(1)), int(m.group(2))
            # Handle missing slash (e.g. '4468' -> 44/68)
            digits = re.sub(r"[^0-9]", "", raw)
            for valid_max in (2, 6, 10, 20, 36, 48, 68, 76, 84, 100):
                ms = str(valid_max)
                if digits.endswith(ms) and len(digits) > len(ms):
                    cur = int(digits[: -len(ms)])
                    if 0 <= cur <= valid_max:
                        return cur, valid_max
        except Exception:
            pass
        return None, None

    def read_text_line_word_split(self, bgr: np.ndarray) -> str:
        """Split a white text line into horizontal word segments before running OCR (improves Vietnamese augments)."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return ""
        mask = self.filter_white_hud_text(bgr)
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
            ok, buf = cv2.imencode(".png", crop)
            if ok:
                try:
                    t = (self._ocr_inst.classification(buf.tobytes()) or "").strip()
                    if t:
                        tokens.append(t)
                except Exception:
                    pass
        return " ".join(tokens)
