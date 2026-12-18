"""HSV white-digit & ddddocr Vietnamese OCR Engine: Gold coin-anchor, Level/XP, Shop Nameplate, 3-Augment Cards."""

from __future__ import annotations

import difflib
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
        self._cost_digit_mat: Optional[np.ndarray] = self._build_cost_digit_matrix()
        self._ocr_lock = threading.Lock()
        self._ocr_inst = None
        if ddddocr is not None:
            try:
                self._ocr_inst = ddddocr.DdddOcr(show_ad=False)
            except Exception:
                self._ocr_inst = None

    def _build_cost_digit_matrix(self) -> Optional[np.ndarray]:
        """Precompute L2-normalized 16x14 aspect-preserving vectors for digits 0..9 (<0.2ms shop cost reads)."""
        if not self.digit_templates or not all(str(d) in self.digit_templates for d in range(10)):
            return None
        cols: List[np.ndarray] = []
        for d in range(10):
            tmpl = self.digit_templates[str(d)]
            th, tw = tmpl.shape[:2]
            sc = 16.0 / float(max(1, th))
            nw = min(14, max(2, int(round(tw * sc))))
            rt = cv2.resize(tmpl, (nw, 16), interpolation=cv2.INTER_AREA)
            canv = np.zeros((16, 14), dtype=np.float32)
            ox = (14 - nw) // 2
            canv[:, ox : ox + nw] = rt
            vec = canv.ravel()
            vec -= float(vec.mean())
            norm = float(np.linalg.norm(vec))
            cols.append(vec / (norm if norm > 1e-5 else 1.0))
        return np.ascontiguousarray(np.stack(cols, axis=1))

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

    def _classify_gray_ocr(self, inv_gray: np.ndarray, pad: int = 8) -> str:
        """Run ddddocr on an antialiased dark-text-on-white-background grayscale crop with white border."""
        if self._ocr_inst is None or inv_gray is None or inv_gray.size == 0:
            return ""
        p = max(0, int(pad))
        padded = cv2.copyMakeBorder(inv_gray, p, p, p, p, cv2.BORDER_CONSTANT, value=255) if p > 0 else inv_gray
        ok, buf = cv2.imencode(".png", padded)
        if not ok:
            return ""
        try:
            with self._ocr_lock:
                return (self._ocr_inst.classification(buf.tobytes()) or "").strip()
        except Exception:
            return ""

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

    @staticmethod
    def _normalize_mask_height_for_digits(mask: np.ndarray, target_h: int = 32) -> np.ndarray:
        """Normalize binary mask height to ~32px before multiscale digit template matching (720p/1080p/1440p/4K)."""
        if mask is None or mask.size == 0:
            return mask
        mh, mw = mask.shape[:2]
        if mh > 0 and abs(mh - target_h) > 4:
            sc = float(target_h) / float(mh)
            interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
            return cv2.resize(
                mask,
                (max(4, int(round(mw * sc))), int(target_h)),
                interpolation=interp,
            )
        return mask

    def read_gold(self, bgr: np.ndarray) -> Optional[int]:
        """Read player gold (0..999) via HSV white-digit filtering + ddddocr (Beaufort font) + multiscale fallback."""
        if bgr is None or bgr.size == 0:
            return None
        trans = str.maketrans({
            "o": "0", "O": "0", "D": "0",
            "l": "1", "I": "1", "|": "1",
            "s": "5", "S": "5",
            "b": "8", "B": "8",
            "z": "2", "Z": "2",
            "G": "6", "A": "4", "g": "9", "q": "9",
        })
        for val_min, sat_max in ((165, 80), (110, 105)):
            mask = self.filter_white_hud_text(bgr, val_min=val_min, sat_max=sat_max)
            if not np.any(mask):
                continue
            ocr_mask = mask
            if ocr_mask.shape[0] < 24:
                ocr_mask = cv2.resize(ocr_mask, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            # Prefer ddddocr first on real TFT Beaufort font (fixes '52' -> '5' template misses)
            if self._ocr_inst is not None:
                raw = self._classify_mask_ocr(ocr_mask)
                digits = re.sub(r"[^0-9]", "", raw.translate(trans))
                if digits and len(digits) <= 3:
                    return int(digits)
            # Normalize ROI height to ~32px before multiscale digit template matching (720p/1080p/1440p/4K)
            tmpl_mask = self._normalize_mask_height_for_digits(mask, target_h=32)
            val = self._match_digits_multiscale(tmpl_mask, min_score=0.60)
            if val is not None:
                return val
        return None

    def read_gold_with_coin_anchor(self, wide_bgr: np.ndarray) -> Optional[int]:
        """Locate golden coin icon in gold_wide_rect via HSV and crop digits tightly to its right."""
        if wide_bgr is None or wide_bgr.size == 0:
            return None
        hsv = cv2.cvtColor(wide_bgr, cv2.COLOR_BGR2HSV)
        ih, iw = wide_bgr.shape[:2]
        min_area = max(16, int((ih * 0.22) ** 2))
        pad_y = max(4, int(round(ih * 0.12)))

        # Try bright HUD coin first, then dimmed-HUD coin fallback (during Augment/Armory modals)
        coin_box = None
        for coin_lo, coin_hi in (
            (np.array([15, 130, 150], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8)),
            (np.array([14, 95, 105], dtype=np.uint8), np.array([38, 255, 255], dtype=np.uint8)),
        ):
            coin_mask = cv2.inRange(hsv, coin_lo, coin_hi)
            cnts, _ = cv2.findContours(coin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_area = 0.0
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                area = float(w * h)
                if min_area <= area <= ih * ih * 0.8 and 0.55 <= (w / max(1.0, float(h))) <= 1.65:
                    if area > best_area:
                        best_area = area
                        coin_box = (x, y, w, h)
            if coin_box is not None:
                break

        if coin_box is not None:
            cx, cy, cw, ch = coin_box
            x0 = min(iw - 2, cx + cw + 1)
            x1 = min(iw, x0 + max(int(ih * 1.45), int(cw * 4.2)))
            y0 = max(0, cy - pad_y)
            y1 = min(ih, cy + ch + pad_y)
            if x1 > x0 + 6 and y1 > y0 + 6:
                roi_crop = wide_bgr[y0:y1, x0:x1]
                roi_mask_hi = self.filter_white_hud_text(roi_crop, val_min=165, sat_max=80)
                roi_mask_lo = self.filter_white_hud_text(roi_crop, val_min=110, sat_max=105)
                if float(roi_mask_hi.mean()) < 0.8 and float(roi_mask_lo.mean()) < 0.8:
                    return None
                val = self.read_gold(roi_crop)
                if val is not None:
                    return val

        # Mask out yellow coin region before fallback read_gold so coin never misreads as '0'
        fallback_bgr = wide_bgr.copy()
        yellow_mask = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 90)
        fallback_bgr[yellow_mask] = 0
        return self.read_gold(fallback_bgr)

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
        return val if 1 <= val <= 10 else None

    @classmethod
    def _parse_level_text(cls, raw: str) -> Optional[int]:
        """Parse player level (1..10) from OCR text across EN ('Lvl. 6', 'Lv16', 'Lv110') & VI ('Cấp 8')."""
        if not raw:
            return None
        cleaned_raw = raw.strip().rstrip(".,;:'\" ")
        if not cleaned_raw:
            return None
        patterns = (
            r"(?:c[aâăáàảãạấầẩẫậ]p|cap|c[a-z]?p|lvl|[1lI|]vl|ap)\s*[.,:\-_]?\s*([0-9sSlI|!oODbGBzZqgA]{1,2})\s*$",
            r"(?:lv|[1lI|]v)[1lI|]\s*[.,:\-_]?\s*([0-9sSlI|!oODbGBzZqgA]{1,2})\s*$",
            r"(?:lv|[1lI|]v)\s*[.,:\-_]?\s*([0-9sSlI|!oODbGBzZqgA]{1,2})\s*$",
        )
        for candidate in (cleaned_raw, strip_accents(cleaned_raw)):
            for pat in patterns:
                m = re.search(pat, candidate, flags=re.I)
                if m:
                    lv = cls._normalize_level_suffix(m.group(1))
                    if lv is not None:
                        return lv
        m_trail = re.search(r"(?:^|\s)(\d{1,2})\s*$", cleaned_raw)
        if m_trail:
            val = int(m_trail.group(1))
            if 1 <= val <= 10:
                return val
        return None

    def read_level(self, bgr: np.ndarray) -> Optional[int]:
        """Read player level (1..10) from 'Cấp X' / 'Lvl. X' panel (with dimmed-HUD fallback)."""
        if bgr is None or bgr.size == 0:
            return None
        masks: List[np.ndarray] = []
        for val_min, sat_max in ((145, 95), (110, 105)):
            mask = self.filter_white_hud_text(bgr, val_min=val_min, sat_max=sat_max)
            masks.append(mask)
            ocr_mask = mask
            if ocr_mask.shape[0] < 42:
                scale = max(1.6, 44.0 / max(1, ocr_mask.shape[0]))
                ocr_mask = cv2.resize(ocr_mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if self._ocr_inst is not None:
                raw = self._classify_mask_ocr(ocr_mask)
                lv = self._parse_level_text(raw)
                if lv is not None:
                    return lv
        for mask in masks:
            h, w = mask.shape[:2]
            right_crop = mask[:, int(w * 0.42) :]
            tmpl_crop = self._normalize_mask_height_for_digits(right_crop, target_h=32)
            val = self._match_digits_multiscale(tmpl_crop, min_score=0.58)
            if val is not None and 1 <= val <= 10:
                return val
        return None

    @staticmethod
    def _parse_xp_text(raw: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse 'cur/max' XP text enforcing even 0 <= cur < max_xp (including '/'->'1' & slash-dropped strings)."""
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
            if max_xp > 0 and 0 <= cur < max_xp and cur % 2 == 0:
                return cur, max_xp
        digits = re.sub(r"[^0-9]", "", norm)
        valid_max_caps = (100, 84, 80, 76, 72, 68, 66, 60, 58, 56, 48, 36, 34, 20, 18, 10, 8, 6, 4, 2)

        raw_match: Optional[Tuple[int, int]] = None
        raw_any_odd = False
        for valid_max in valid_max_caps:
            ms = str(valid_max)
            if digits.endswith(ms) and len(digits) > len(ms):
                cur = int(digits[: -len(ms)])
                if 0 <= cur < valid_max:
                    if cur % 2 == 0:
                        raw_match = (cur, valid_max)
                        break
                    raw_any_odd = True

        # '/' -> '1' recovery (e.g. '4/8'->'418', '4/58'->'4158', '28/34'->'28134')
        slash1_match: Optional[Tuple[int, int]] = None
        for valid_max in valid_max_caps:
            ms = str(valid_max)
            if digits.endswith(ms) and len(digits) >= len(ms) + 2:
                prefix = digits[: -len(ms)]
                if prefix.endswith("1") and len(prefix) >= 2:
                    cur = int(prefix[:-1])
                    if 0 <= cur < valid_max and cur % 2 == 0:
                        slash1_match = (cur, valid_max)
                        break

        if slash1_match is not None:
            if (
                raw_match is None
                or raw_any_odd
                or (raw_match[1] == 18 and slash1_match[0] < 10 and digits.endswith("18"))
            ):
                return slash1_match
        if raw_match is not None:
            return raw_match
        return None, None

    def read_xp(self, bgr: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Read XP progress ('2/4', '0/58', '28/34', 'MAX', etc.) next to Level label."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return None, None
        for val_min, sat_max in ((140, 95), (105, 110)):
            mask = self.filter_white_hud_text(bgr, val_min=val_min, sat_max=sat_max)
            if mask.shape[0] < 44:
                scale = max(1.6, 46.0 / max(1, mask.shape[0]))
                mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            raw = self._classify_mask_ocr(mask)
            cur, max_xp = self._parse_xp_text(raw)
            if cur is not None and max_xp is not None:
                return cur, max_xp
        return None, None

    @staticmethod
    def _parse_stage_text(raw: str, require_sep: bool = False) -> Optional[str]:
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

        for m in re.finditer(r"([1-8])\s*[-–—_:.]\s*([1-7])", norm):
            res = _valid_stage(int(m.group(1)), int(m.group(2)))
            if res:
                return res
        if not require_sep:
            digits = re.sub(r"[^0-9]", "", norm)
            if len(digits) == 2:
                res = _valid_stage(int(digits[0]), int(digits[1]))
                if res:
                    return res
        return None

    def read_stage(self, bgr: np.ndarray) -> Optional[str]:
        """Read current stage ('1-2', '2-2', '4-2', etc.) from top-center stage ROI or wide Stage-1 Top Bar."""
        if bgr is None or bgr.size == 0 or self._ocr_inst is None:
            return None
        for val_min, sat_max in ((145, 100), (105, 110)):
            mask = self.filter_white_hud_text(bgr, val_min=val_min, sat_max=sat_max)
            if mask.shape[0] < 42:
                scale = max(1.6, 44.0 / max(1, mask.shape[0]))
                mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            mh, mw = mask.shape[:2]
            is_wide = mw > mh * 3.2
            raw = self._classify_mask_ocr(mask)
            res = self._parse_stage_text(raw, require_sep=is_wide)
            if res is not None:
                return res
            # Wide Top-Bar strip fallback (e.g. Stage 1-2/1-3/1-4 with round timer separated on the right)
            if is_wide:
                col_sum = mask.sum(axis=0)
                gap_thr = max(10, int(mh * 0.45))
                clusters: List[Tuple[int, int]] = []
                in_c = False
                c_start = 0
                gaps = 0
                for x, v in enumerate(col_sum.tolist()):
                    if v > 0:
                        if not in_c:
                            c_start = x
                            in_c = True
                        gaps = 0
                    elif in_c:
                        gaps += 1
                        if gaps >= gap_thr:
                            clusters.append((c_start, x - gaps + 1))
                            in_c = False
                if in_c:
                    clusters.append((c_start, mw))
                for x0, x1 in clusters:
                    if x1 - x0 < 6:
                        continue
                    sub_raw = self._classify_mask_ocr(mask[:, max(0, x0 - 3) : min(mw, x1 + 3)])
                    sub_res = self._parse_stage_text(sub_raw, require_sep=True)
                    if sub_res is not None:
                        return sub_res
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
        """Read UE 5.7 top-center round countdown seconds (0..60) from timer_rect (with dimmed-modal fallback)."""
        if bgr is None or bgr.size == 0:
            return None
        bh, bw = bgr.shape[:2]
        crop_bgr = bgr[:, : max(1, int(round(bw * 0.94)))] if bw > bh * 1.1 else bgr
        trans = str.maketrans({
            "o": "0", "O": "0", "D": "0",
            "l": "1", "I": "1", "|": "1",
            "s": "5", "S": "5",
            "b": "8", "B": "8",
            "z": "2", "Z": "2",
            "G": "6",
        })
        for val_min, sat_max in ((145, 100), (105, 110)):
            mask = self.filter_white_hud_text(crop_bgr, val_min=val_min, sat_max=sat_max)
            t_mask = mask
            if t_mask.shape[0] < 24:
                t_mask = cv2.resize(t_mask, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            if self._ocr_inst is not None:
                raw = self._classify_mask_ocr(t_mask)
                digits = re.sub(r"[^0-9]", "", raw.translate(trans))
                if digits and len(digits) <= 3:
                    val = int(digits)
                    if 0 <= val <= 60:
                        return val
            tmpl_mask = self._normalize_mask_height_for_digits(mask, target_h=32)
            val = self._match_digits_multiscale(tmpl_mask, min_score=0.60)
            if val is not None and 0 <= val <= 60:
                return val
        return None

    def read_shop_card_cost(self, slot_bgr: np.ndarray) -> Optional[int]:
        """Fast (<0.5ms) digit-template read of bottom-right gold cost badge (0, 1, 2, 3, 4, 5, 7).

        Returns None on synthetic cards without a rendered digit or when uncertain.
        """
        if slot_bgr is None or slot_bgr.size == 0 or not self.digit_templates:
            return None
        mat = self._cost_digit_mat
        if mat is None:
            mat = self._build_cost_digit_matrix()
            self._cost_digit_mat = mat
            if mat is None:
                return None

        sh, sw = slot_bgr.shape[:2]
        if sh < 20 or sw < 30:
            return None
        badge = slot_bgr[int(sh * 0.78) : int(sh * 0.98), int(sw * 0.76) : int(sw * 0.98)]
        if badge.size == 0:
            return None
        bh, bw = badge.shape[:2]
        if bh < 8 or bw < 10:
            return None

        # Trim leftmost 36% (gold coin icon) and rightmost 4% (bright card edge highlight)
        x0 = int(bw * 0.36)
        x1 = max(x0 + 6, int(bw * 0.96))
        sub_bgr = badge[:, x0:x1]
        if sub_bgr.size == 0:
            return None
        _sub_h, sub_w = sub_bgr.shape[:2]
        hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)

        min_dh = max(5, int(round(bh * 0.26)))
        max_dh = max(min_dh + 2, int(round(bh * 0.78)))
        max_dw = max(4, int(round(bh * 0.72)))
        valid_costs = (0, 1, 2, 3, 4, 5, 7)

        for pass_idx, (val_min, sat_max) in enumerate(((150, 95), (105, 105))):
            mask = cv2.inRange(
                hsv,
                np.array([0, 0, val_min], dtype=np.uint8),
                np.array([180, sat_max, 255], dtype=np.uint8),
            )
            nz = int(cv2.countNonZero(mask))
            if nz < 10 or nz > int(mask.size * 0.65):
                continue

            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_box: Optional[Tuple[int, int, int, int]] = None
            best_rank = -1.0
            for c in cnts:
                bx, by, cw, ch = cv2.boundingRect(c)
                if not (min_dh <= ch <= max_dh and 2 <= cw <= max_dw):
                    continue
                ar = cw / float(max(1, ch))
                if not (0.20 <= ar <= 1.05):
                    continue
                # Exclude circular coin icon to the left of the cost digit
                if (bx + 0.5 * cw) < (sub_w * 0.40):
                    continue
                # Prefer rightmost valid digit contour (with height sanity) so wider left coin rings never beat narrow '1'
                rank = float(bx + cw) * 1.5 + float(ch) * 0.75
                if rank > best_rank:
                    best_rank = rank
                    best_box = (bx, by, cw, ch)

            if best_box is None:
                continue

            bx, by, cw, ch = best_box
            crop = mask[by : by + ch, bx : bx + cw]
            sc = 16.0 / float(max(1, ch))
            nw = min(14, max(2, int(round(cw * sc))))
            interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
            rc = cv2.resize(crop, (nw, 16), interpolation=interp)
            canv = np.zeros((16, 14), dtype=np.float32)
            ox = (14 - nw) // 2
            canv[:, ox : ox + nw] = rc
            vec = canv.ravel()
            vec -= float(vec.mean())
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-4:
                continue

            scores = (vec / norm) @ mat
            # Top-2 across ALL 10 digits (0..9) prevents 6/8/9 noise from misclassifying as 0
            top_idx = int(np.argmax(scores))
            top_s = float(scores[top_idx])
            sec_s = float(np.partition(scores, -2)[-2])
            margin = top_s - sec_s

            if top_idx not in valid_costs:
                continue
            if top_idx == 0:
                # 0-gold cards (e.g. Set 19 Accordion) are always affordable & bright white; dimmed Pass 2 must NEVER return 0
                if pass_idx != 0:
                    continue
                # Extra hollow-center sanity check so solid white rectangles never read as '0'
                cy0, cy1 = max(0, ch // 3), max(ch // 3 + 1, (2 * ch) // 3)
                cx0, cx1 = max(0, cw // 3), max(cw // 3 + 1, (2 * cw) // 3)
                center_patch = crop[cy0:cy1, cx0:cx1]
                if center_patch.size > 0 and float(center_patch.mean()) >= 220.0:
                    continue
                if top_s >= 0.66 and margin >= 0.06:
                    return 0
            else:
                if top_s >= 0.58 and margin >= 0.03:
                    return top_idx
        return None

    @staticmethod
    def _normalize_name_index_entries(
        name_index: Union[Dict[str, str], Sequence[Tuple[str, str, int]]],
        champ_costs: Optional[Dict[str, int]] = None,
    ) -> List[Tuple[str, str, int]]:
        """Accept either [(champ_key, norm_name, cost), ...] or Dict[str, str] seamlessly."""
        if not name_index:
            return []
        if isinstance(name_index, dict):
            entries: List[Tuple[str, str, int]] = []
            # Detect whether dict maps {norm_name -> champ_key} or {champ_key -> display_name}
            keys_in_costs = sum(1 for k in name_index.keys() if champ_costs and k in champ_costs)
            vals_in_costs = sum(1 for v in name_index.values() if champ_costs and v in champ_costs)
            key_is_ck = bool(champ_costs and keys_in_costs > vals_in_costs)
            for k, v in name_index.items():
                if key_is_ck:
                    ck = str(k)
                    norm_n = re.sub(r"[^a-z0-9]", "", strip_accents(str(v)).lower())
                else:
                    norm_n = re.sub(r"[^a-z0-9]", "", strip_accents(str(k)).lower())
                    ck = str(v)
                if ck and norm_n:
                    cost = int(champ_costs.get(ck, 0) or 0) if champ_costs else 0
                    entries.append((ck, norm_n, cost))
            return entries

        out: List[Tuple[str, str, int]] = []
        for item in name_index:
            if len(item) >= 3:
                ck, norm_n, cost = str(item[0]), str(item[1]), int(item[2] or 0)
            elif len(item) == 2:
                ck, norm_n = str(item[0]), str(item[1])
                cost = int(champ_costs.get(ck, 0) or 0) if champ_costs else 0
            else:
                continue
            if cost <= 0 and champ_costs is not None:
                cost = int(champ_costs.get(ck, 0) or 0)
            if ck and norm_n:
                out.append((ck, norm_n, cost))
        return out

    def read_shop_card_name_detailed(
        self,
        slot_bgr: np.ndarray,
        name_index: Union[Dict[str, str], Sequence[Tuple[str, str, int]]],
        cost_hint: Optional[int] = None,
        champ_costs: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Read bottom-left champion nameplate and return full confidence diagnostics.

        Returns {"champ_key": Optional[str], "score": float, "raw_ratio": float, "raw_text": str, "margin": float}.
        Preserves raw_text & raw_ratio even when champ_key is None so callers can reject readable non-champions.
        """
        empty_res: Dict[str, Any] = {
            "champ_key": None,
            "score": 0.0,
            "raw_ratio": 0.0,
            "raw_text": "",
            "margin": 0.0,
        }
        if self._ocr_inst is None or slot_bgr is None or slot_bgr.size == 0 or not name_index:
            return empty_res
        entries = self._normalize_name_index_entries(name_index, champ_costs=champ_costs)
        if not entries:
            return empty_res

        sh, sw = slot_bgr.shape[:2]
        # Tight bottom-left strip (y=80%..96%) avoids bright top divider line that previously blurred 'Annie'->'amie'
        strip = slot_bgr[int(sh * 0.80) : int(sh * 0.96), int(sw * 0.03) : int(sw * 0.76)]
        if strip.size == 0:
            return empty_res

        best_fallback: Optional[Dict[str, Any]] = None
        # Try crisp bright nameplate first, then dimmed unaffordable-card text fallback (so LOCK_SHOP works!)
        for pass_idx, (val_min, sat_max) in enumerate(((160, 85), (105, 105))):
            mask = self.filter_white_hud_text(strip, val_min=val_min, sat_max=sat_max)
            mask_mean = float(mask.mean())
            if mask_mean < 2.5:
                continue
            ocr_mask = (
                cv2.resize(mask, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                if mask.shape[0] < 26
                else mask
            )
            raw = self._classify_mask_ocr(ocr_mask)
            if not raw or len(raw) < 2:
                continue
            q_raw = re.sub(r"[^a-z0-9]", "", strip_accents(raw).lower())
            if len(q_raw) < 2:
                continue
            q = q_raw.translate(str.maketrans({"0": "o", "1": "i", "5": "s"}))

            # Aggregate best (score, raw_ratio) per distinct champion key so margin compares distinct champions
            per_ck: Dict[str, Tuple[float, float]] = {}
            for ck, norm_name, cost in entries:
                raw_r = difflib.SequenceMatcher(None, q, norm_name).ratio()
                min_len = min(len(q), len(norm_name))
                max_len = max(len(q), len(norm_name))
                if q == norm_name or q_raw == norm_name:
                    raw_r = 1.0
                elif min_len >= 4 and (min_len / max(1, max_len)) >= 0.65 and (q in norm_name or norm_name in q):
                    raw_r = max(raw_r, 0.86)
                eff_s = raw_r
                if cost_hint is not None and cost > 0 and (
                    cost == cost_hint or (cost_hint == 5 and cost >= 5)
                ):
                    eff_s += 0.06
                prev = per_ck.get(ck)
                if prev is None or eff_s > prev[0] or (eff_s == prev[0] and raw_r > prev[1]):
                    per_ck[ck] = (eff_s, raw_r)

            if not per_ck:
                continue
            ranked = sorted(per_ck.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)
            top_ck, (top_eff, top_raw_r) = ranked[0]
            runner_raw_r = max((v[1] for _, v in ranked[1:]), default=0.0)
            margin = max(0.0, top_raw_r - runner_raw_r)
            cand = {
                "champ_key": top_ck if top_eff >= 0.66 else None,
                "score": min(0.99, round(top_eff, 3)),
                "raw_ratio": round(top_raw_r, 3),
                "raw_text": raw,
                "margin": round(margin, 3),
            }
            if cand["champ_key"] is not None:
                return cand
            if best_fallback is None or cand["raw_ratio"] > best_fallback["raw_ratio"]:
                best_fallback = cand
            # If bright pass already produced plenty of crisp text (e.g. 'saccordion'), skip redundant dim OCR call
            if pass_idx == 0 and mask_mean >= 10.0 and len(q_raw) >= 4:
                break

        return best_fallback if best_fallback is not None else empty_res

    def read_shop_card_name(
        self,
        slot_bgr: np.ndarray,
        champ_name_index: Union[Sequence[Tuple[str, str, int]], Dict[str, str]],
        cost_hint: Optional[int] = None,
        champ_costs: Optional[Dict[str, int]] = None,
    ) -> Optional[Tuple[str, float]]:
        """Read bottom-left champion nameplate of a TFT PC shop card via ddddocr and fuzzy-match against Set 19 names.

        champ_name_index: [(champ_key, normalized_name, cost), ...] or Dict[str, str]
        """
        det = self.read_shop_card_name_detailed(
            slot_bgr,
            champ_name_index,
            cost_hint=cost_hint,
            champ_costs=champ_costs,
        )
        ck = det.get("champ_key")
        sc = float(det.get("score") or 0.0)
        if ck and sc >= 0.66:
            return str(ck), sc
        return None

    def read_augment_title(self, title_bgr: np.ndarray, hud_scale: float = 1.0) -> str:
        """Read 1-line or 2-line Vietnamese/English Augment title using diacritic-safe row split + soft grayscale invert."""
        if self._ocr_inst is None or title_bgr is None or title_bgr.size == 0:
            return ""
        th, tw = title_bgr.shape[:2]
        if th < 8 or tw < 12:
            return ""
        s = max(0.5, float(hud_scale or 1.0))

        # 1) Y-axis text row segmentation with relaxed mask (V >= 140, S <= 105)
        hsv = cv2.cvtColor(title_bgr, cv2.COLOR_BGR2HSV)
        row_mask = ((hsv[:, :, 2] >= 140) & (hsv[:, :, 1] <= 105)).astype(np.uint8)
        row_counts = row_mask.sum(axis=1)
        min_row_px = 2 if tw >= 40 else 1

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
            raw_runs.append((run_start, th - 1))
        if not raw_runs:
            return ""

        # 2) Merge diacritic fragments within <= max(3, int(4*s)) rows into their parent line
        merge_gap = max(3, int(4 * s))
        merged: List[Tuple[int, int]] = []
        for y0, y1 in raw_runs:
            if merged and (y0 - merged[-1][1] - 1) <= merge_gap:
                merged[-1] = (merged[-1][0], y1)
            else:
                merged.append((y0, y1))

        # Also fold tiny isolated Vietnamese accent/dot fragments (h <= max(4, int(5*s))) into nearest taller line
        thin_h = max(4, int(5 * s))
        tall_h = max(7, int(9 * s))
        diac_gap = max(5, int(6 * s))
        changed = True
        while changed and len(merged) >= 2:
            changed = False
            i = 0
            while i < len(merged):
                y0, y1 = merged[i]
                h_cur = y1 - y0 + 1
                if h_cur <= thin_h:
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

        # Filter noise bands
        min_line_h = max(5, int(6 * s))
        min_line_px = max(10, int(12 * s))
        lines: List[Tuple[int, int]] = []
        for y0, y1 in merged:
            if (y1 - y0 + 1) >= min_line_h and int(row_mask[y0 : y1 + 1, :].sum()) >= min_line_px:
                lines.append((y0, y1))
        if not lines:
            return ""

        # 3) Keep top 1-2 title lines (discard any 3rd line separated by >= max(10, int(13*s)) or beyond 2 title lines)
        desc_gap_3rd = max(10, int(13 * s))
        desc_gap_2nd = max(16, int(round(18 * s)))
        kept_lines: List[Tuple[int, int]] = [lines[0]]
        if len(lines) >= 2:
            gap12 = lines[1][0] - lines[0][1] - 1
            if gap12 < desc_gap_2nd:
                kept_lines.append(lines[1])
        # Explicitly ignore 3rd+ lines (description text; especially separated by >= desc_gap_3rd)
        if len(lines) >= 3 and (lines[2][0] - lines[1][1] - 1) >= desc_gap_3rd:
            kept_lines = kept_lines[:2]

        # 4) Pad vertically [y0 - 5*s, y1 + 3*s], upscale to ~36px height via INTER_CUBIC, soft grayscale invert, word-split OCR
        pad_top = max(3, int(round(5.0 * s)))
        pad_bot = max(2, int(round(3.0 * s)))
        target_h = 36
        all_tokens: List[str] = []

        for idx, (y0, y1) in enumerate(kept_lines):
            min_y = 0 if idx == 0 else max(0, (kept_lines[idx - 1][1] + y0) // 2 + 1)
            max_y = th if idx + 1 >= len(kept_lines) else min(th, (y1 + kept_lines[idx + 1][0]) // 2 + 1)
            if idx + 1 == len(kept_lines) and len(lines) > len(kept_lines):
                # Do not bleed into discarded description line below
                next_desc_y0 = lines[len(kept_lines)][0]
                max_y = min(max_y, max(y1 + 2, next_desc_y0 - 1))

            py0 = max(min_y, y0 - pad_top)
            py1 = min(max_y, y1 + 1 + pad_bot)
            if py1 - py0 < 4:
                continue

            line_bgr = title_bgr[py0:py1, :]
            lh, lw = line_bgr.shape[:2]
            scale = float(target_h) / max(1.0, float(lh))
            new_w = max(8, int(round(lw * scale)))
            up_bgr = cv2.resize(line_bgr, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

            up_hsv = cv2.cvtColor(up_bgr, cv2.COLOR_BGR2HSV)
            s_r = up_hsv[:, :, 1].astype(np.float32)
            v_r = up_hsv[:, :, 2].astype(np.float32)
            clean = np.where((v_r >= 95.0) & (s_r <= 115.0), v_r, 0.0)
            inv = np.clip((255.0 - clean - 25.0) * (255.0 / 160.0), 0.0, 255.0).astype(np.uint8)

            # X-axis word segmentation (constant gap_thr=6 for fixed target_h=36px)
            col_ink = (inv < 215).any(axis=0)
            gap_thr = 6
            words: List[Tuple[int, int]] = []
            in_word = False
            w_start = 0
            gap_count = 0
            for x, has_ink in enumerate(col_ink.tolist()):
                if has_ink:
                    if not in_word:
                        w_start = x
                        in_word = True
                    gap_count = 0
                elif in_word:
                    gap_count += 1
                    if gap_count >= gap_thr:
                        words.append((w_start, x - gap_count + 1))
                        in_word = False
            if in_word:
                words.append((w_start, new_w))

            for wx0, wx1 in words:
                if wx1 - wx0 < 3:
                    continue
                wcrop = inv[:, max(0, wx0 - 2) : min(new_w, wx1 + 2)]
                tok = self._classify_gray_ocr(wcrop, pad=8)
                if tok:
                    all_tokens.append(tok)

        out = re.sub(r"\s+", " ", " ".join(all_tokens)).strip()
        if "十" in out:
            out = out.replace("十", "+")
            out = re.sub(r"\s*\+\s*\+", "++", out)
            out = re.sub(r"(?<=[A-Za-z0-9])\s+\+(?=\s|$)", "+", out)
        return out

    def detect_and_read_augment_cards(
        self,
        win_bgr: np.ndarray,
        win_left: int,
        win_top: int,
        augment_cards: List[Dict],
        hud_scale: float = 1.0,
    ) -> List[str]:
        """Detect if the 3-Augment selection modal is currently open and read all 3 Vietnamese/English titles."""
        if self._ocr_inst is None or win_bgr is None or win_bgr.size == 0 or len(augment_cards) != 3:
            return []
        from .scanners import AugmentModalScanner

        ih, iw = win_bgr.shape[:2]
        eff_scale = (
            float(hud_scale)
            if (hud_scale and abs(float(hud_scale) - 1.0) > 1e-3)
            else min(ih / 1080.0, iw / 1480.0)
        )
        win_stub = {
            "left": int(win_left),
            "top": int(win_top),
            "width": int(iw),
            "height": int(ih),
            "hud_scale": eff_scale,
            "augment_cards": augment_cards,
        }
        res = AugmentModalScanner().scan_augment_modal(
            win_bgr, win_stub, self, log_modal_open=False
        )
        if not res or len(res.get("cards") or []) != 3:
            return []
        titles = [str(c.get("raw_title") or "").strip() for c in res["cards"]]
        if sum(1 for t in titles if len(t) >= 3) < 2:
            return []
        return titles
