"""Set-of-Marks (SoM) Coordinate Grounder & Optional VLM Fallback Adapter for TFT Computer-Use."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import requests

from .actions import ActionType, AgentAction


@dataclass
class SoMElement:
    som_id: int
    tag: str
    label: str
    rect: List[int]  # [x, y, w, h] in absolute screen coords
    center: Tuple[int, int]
    category: str  # shop | bench | board | item | augment | armory | button | arena


_CATEGORY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "shop": (212, 245, 0),      # cyan-mint
    "bench": (245, 190, 70),    # sky blue
    "board": (130, 230, 110),   # emerald
    "item": (80, 185, 255),     # amber-gold
    "augment": (235, 130, 215), # violet-pink
    "armory": (90, 215, 255),   # gold
    "button": (140, 140, 255),  # coral
    "arena": (190, 190, 190),   # silver
}

BOARD_ROW_TORSO_OFFSETS_REF: Tuple[float, float, float, float] = (18.0, 14.0, 10.0, 6.0)
BENCH_TORSO_OFFSET_REF: float = 8.0


class SetOfMarksGrounder:
    """Maps symbolic TFT targets (shop[0..4], board[r,c], bench[0..8], item[0..9], aug/armory) to exact screen coords."""

    def build_elements(self, win: Dict[str, Any]) -> List[SoMElement]:
        """Build numbered Set-of-Marks element list from a TFTAutoROI window geometry dict."""
        elems: List[SoMElement] = []
        sid = 1
        sc = float(win.get("scale") or 1.0)
        hs = float(win.get("hud_scale") or sc)

        # 1) 5 Shop cards
        for i, r in enumerate(win.get("shop_slots") or []):
            cx, cy = r[0] + r[2] // 2, r[1] + r[3] // 2
            elems.append(SoMElement(sid, f"shop:{i}", f"Shop {i + 1}", list(r), (cx, cy), "shop"))
            sid += 1

        # 2) Core HUD buttons (XP, Roll, Shop Lock)
        for tag, label, rk, pk in (
            ("xp_btn", "Mua XP [F]", "xp_btn_rect", "xp_btn_pt"),
            ("roll_btn", "Đổi Shop [D]", "roll_btn_rect", "roll_btn_pt"),
            ("shop_lock", "Khóa Shop", "shop_lock_rect", "shop_lock_pt"),
        ):
            pt = win.get(pk)
            rect = win.get(rk)
            if pt and rect:
                elems.append(SoMElement(sid, tag, label, list(rect), (int(pt[0]), int(pt[1])), "button"))
                sid += 1

        # 3) 9 Bench slots
        bw = max(24, int(round(78 * sc)))
        bh = max(24, int(round(64 * sc)))
        for i, pt in enumerate(win.get("bench_slots") or []):
            px, py = int(pt[0]), int(pt[1])
            elems.append(SoMElement(sid, f"bench:{i}", f"Bench #{i + 1}", [px - bw // 2, py - bh // 2, bw, bh], (px, py), "bench"))
            sid += 1

        # 4) 28 Board hexes
        hw = max(28, int(round(88 * sc)))
        hh = max(24, int(round(68 * sc)))
        board_hexes = win.get("board_hexes") or {}
        for r in range(4):
            for c in range(7):
                pt = board_hexes.get((r, c))
                if not pt:
                    continue
                px, py = int(pt[0]), int(pt[1])
                elems.append(SoMElement(sid, f"board:{r},{c}", f"Hex ({r},{c})", [px - hw // 2, py - hh // 2, hw, hh], (px, py), "board"))
                sid += 1

        # 5) 10 Item bench slots
        for i, rect in enumerate(win.get("item_slots") or []):
            cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
            elems.append(SoMElement(sid, f"item:{i}", f"Item #{i + 1}", list(rect), (cx, cy), "item"))
            sid += 1

        # 6) 3 Augment cards + 3 Augment reroll buttons
        for card in win.get("augment_cards") or []:
            idx = int(card.get("index", 0))
            pt = card.get("click_pt")
            rect = card.get("card_rect")
            if pt and rect:
                elems.append(SoMElement(sid, f"aug:{idx}", f"Lõi #{idx + 1}", list(rect), (int(pt[0]), int(pt[1])), "augment"))
                sid += 1
            rpt = card.get("reroll_pt")
            if rpt:
                rrect = card.get("reroll_rect")
                rx, ry = int(rpt[0]), int(rpt[1])
                if rrect and len(rrect) >= 4:
                    elems.append(SoMElement(sid, f"aug_reroll:{idx}", f"Đổi Lõi #{idx + 1}", list(rrect), (rx, ry), "augment"))
                else:
                    rw, rh = max(36, int(round(90 * hs))), max(20, int(round(36 * hs)))
                    elems.append(SoMElement(sid, f"aug_reroll:{idx}", f"Đổi Lõi #{idx + 1}", [rx - rw // 2, ry - rh // 2, rw, rh], (rx, ry), "augment"))
                sid += 1

        # 7) 5 Armory slots
        for slot in win.get("armory_slots") or []:
            idx = int(slot.get("index", 0))
            pt = slot.get("click_pt")
            rect = slot.get("rect")
            if pt and rect:
                elems.append(SoMElement(sid, f"armory:{idx}", f"Armory #{idx + 1}", list(rect), (int(pt[0]), int(pt[1])), "armory"))
                sid += 1

        # 8) Arena center & Inspect dismiss corner
        ac = win.get("arena_center_pt")
        if ac:
            elems.append(SoMElement(sid, "arena_center", "Giữa Sân", [ac[0] - 40, ac[1] - 30, 80, 60], (int(ac[0]), int(ac[1])), "arena"))
            sid += 1
        ic = win.get("inspect_close_pt")
        if ic:
            elems.append(SoMElement(sid, "inspect_close", "Đóng Inspect", [ic[0] - 16, ic[1] - 16, 32, 32], (int(ic[0]), int(ic[1])), "button"))
            sid += 1

        return elems

    def index_by_tag(self, win: Dict[str, Any]) -> Dict[str, SoMElement]:
        return {e.tag: e for e in self.build_elements(win)}

    def resolve_tag(self, win: Dict[str, Any], tag: str) -> Optional[Tuple[int, int]]:
        el = self.index_by_tag(win).get(tag)
        return el.center if el else None

    def resolve_unit_point(self, win: Dict[str, Any], zone: str, loc: Any, torso: bool = False) -> Optional[Tuple[int, int]]:
        pt: Optional[Tuple[int, int]] = None
        off_ref: float = 14.0
        if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
            try:
                r_idx = int(loc[0])
                c_idx = int(loc[1])
                pt = (win.get("board_hexes") or {}).get((r_idx, c_idx))
                if 0 <= r_idx < len(BOARD_ROW_TORSO_OFFSETS_REF):
                    off_ref = BOARD_ROW_TORSO_OFFSETS_REF[r_idx]
            except (TypeError, ValueError):
                pt = None
        elif zone == "bench":
            slots = win.get("bench_slots") or []
            try:
                idx = int(loc)
            except (TypeError, ValueError):
                return None
            if 0 <= idx < len(slots):
                pt = slots[idx]
                off_ref = BENCH_TORSO_OFFSET_REF
        if pt is None:
            return None
        if torso:
            sc = float(win.get("scale") or 1.0)
            return int(pt[0]), int(round(pt[1] - off_ref * sc))
        return int(pt[0]), int(pt[1])

    def item_centers(self, win: Dict[str, Any]) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for r in win.get("item_slots") or []:
            out.append((r[0] + r[2] // 2, r[1] + r[3] // 2))
        return out

    def attach_coordinates(self, win: Dict[str, Any], action: AgentAction) -> AgentAction:
        """Populate action.src_xy and action.dst_xy for execution & Shadow Dry-Run HUD rendering."""
        at = action.action_type
        p = action.params
        by_tag = self.index_by_tag(win)

        def pt(tag: str) -> Optional[Tuple[int, int]]:
            el = by_tag.get(tag)
            return el.center if el else None

        action.src_xy = None
        action.dst_xy = None

        if at == ActionType.BUY_SHOP:
            action.dst_xy = pt(f"shop:{int(p.get('slot', 0))}")
        elif at == ActionType.ROLL_SHOP:
            action.dst_xy = pt("roll_btn")
        elif at == ActionType.BUY_XP:
            action.dst_xy = pt("xp_btn")
        elif at == ActionType.LOCK_SHOP:
            action.dst_xy = pt("shop_lock")
        elif at == ActionType.SELL_BENCH:
            action.dst_xy = pt(f"bench:{int(p.get('bench_idx', 0))}")
        elif at == ActionType.SELL_BOARD:
            action.dst_xy = pt(f"board:{int(p.get('row', 0))},{int(p.get('col', 0))}")
        elif at == ActionType.DEPLOY_BENCH_TO_BOARD:
            action.src_xy = pt(f"bench:{int(p.get('bench_idx', 0))}")
            action.dst_xy = pt(f"board:{int(p.get('row', 0))},{int(p.get('col', 0))}")
        elif at == ActionType.BENCH_FROM_BOARD:
            action.src_xy = pt(f"board:{int(p.get('row', 0))},{int(p.get('col', 0))}")
            action.dst_xy = pt(f"bench:{int(p.get('bench_idx', 0))}")
        elif at == ActionType.SWAP_BOARD_UNITS:
            action.src_xy = pt(f"board:{int(p.get('src_row', 0))},{int(p.get('src_col', 0))}")
            action.dst_xy = pt(f"board:{int(p.get('dst_row', 0))},{int(p.get('dst_col', 0))}")
        elif at == ActionType.MIRROR_BOARD:
            hexes = p.get("occupied_hexes") or []
            if hexes:
                r0, c0 = int(hexes[0][0]), int(hexes[0][1])
                action.src_xy = pt(f"board:{r0},{c0}")
                action.dst_xy = pt(f"board:{r0},{6 - c0}")
            else:
                action.src_xy = pt("board:3,0")
                action.dst_xy = pt("board:3,6")
        elif at == ActionType.INSPECT_UNIT:
            # Ground to torso for Shadow HUD ring; ClosedLoopExecutor passes foot point (torso=False) to inspect_unit_at()
            action.dst_xy = self.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=True)
        elif at == ActionType.CLOSE_INSPECT:
            action.dst_xy = pt("inspect_close")
        elif at in (
            ActionType.EQUIP_ITEM,
            ActionType.USE_MAGNETIC_REMOVER,
            ActionType.USE_REFORGER,
            ActionType.USE_DUPLICATOR,
        ):
            action.src_xy = pt(f"item:{int(p.get('slot_idx', 0))}")
            action.dst_xy = self.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=True)
        elif at == ActionType.CRAFT_BIS_PAIR:
            hi = max(int(p.get("slot_a", 0)), int(p.get("slot_b", 1)))
            action.src_xy = pt(f"item:{hi}")
            action.dst_xy = self.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=True)
        elif at == ActionType.OPEN_ANVIL:
            action.src_xy = pt(f"item:{int(p.get('slot_idx', 0))}")
            if p.get("loc") is not None:
                action.dst_xy = self.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=True)
            else:
                action.dst_xy = pt("arena_center")
        elif at == ActionType.PICK_ARMORY:
            if p.get("xy"):
                action.dst_xy = (int(p["xy"][0]), int(p["xy"][1]))
            else:
                action.dst_xy = pt(f"armory:{int(p.get('index', 0))}")
        elif at == ActionType.PICK_AUGMENT:
            if p.get("xy"):
                action.dst_xy = (int(p["xy"][0]), int(p["xy"][1]))
            else:
                action.dst_xy = pt(f"aug:{int(p.get('index', 0))}")
        elif at == ActionType.REROLL_AUGMENT:
            if p.get("xy"):
                action.dst_xy = (int(p["xy"][0]), int(p["xy"][1]))
            else:
                action.dst_xy = pt(f"aug_reroll:{int(p.get('index', 0))}")
        elif at == ActionType.CAROUSEL_MOVE:
            if p.get("tactician_xy"):
                action.src_xy = (int(p["tactician_xy"][0]), int(p["tactician_xy"][1]))
            if p.get("waypoint_xy"):
                action.dst_xy = (int(p["waypoint_xy"][0]), int(p["waypoint_xy"][1]))
            else:
                action.dst_xy = pt("arena_center")
        elif at == ActionType.PICKUP_ORB:
            if p.get("tactician_xy"):
                action.src_xy = (int(p["tactician_xy"][0]), int(p["tactician_xy"][1]))
            if p.get("click_xy"):
                action.dst_xy = (int(p["click_xy"][0]), int(p["click_xy"][1]))
            elif p.get("xy"):
                action.dst_xy = (int(p["xy"][0]), int(p["xy"][1]))
        elif at in (ActionType.SCOUT_NEXT_BOARD, ActionType.RETURN_HOME_BOARD):
            action.dst_xy = pt("arena_center")
        elif at == ActionType.SOM_CLICK:
            if p.get("xy"):
                action.dst_xy = (int(p["xy"][0]), int(p["xy"][1]))
            elif p.get("tag"):
                action.dst_xy = pt(str(p["tag"]))
            elif p.get("som_id") is not None:
                try:
                    target_sid = int(p["som_id"])
                except (TypeError, ValueError):
                    target_sid = -1
                el_match = next((el for el in by_tag.values() if el.som_id == target_sid), None)
                if el_match is not None:
                    action.dst_xy = el_match.center
        return action

    def ground_action(self, win: Dict[str, Any], action: AgentAction) -> AgentAction:
        """Alias for attach_coordinates() to ground symbolic actions (including dynamic xy overrides)."""
        return self.attach_coordinates(win, action)

    def annotate_som_image(
        self,
        win_bgr: np.ndarray,
        win: Dict[str, Any],
        categories: Optional[Set[str]] = None,
    ) -> Tuple[np.ndarray, List[SoMElement]]:
        """Draw Set-of-Marks numbered bounding boxes onto a BGR copy of the TFT window."""
        canvas = win_bgr.copy()
        left = int(win.get("left", 0))
        top = int(win.get("top", 0))
        h, w = canvas.shape[:2]

        all_elems = self.build_elements(win)
        shown = [e for e in all_elems if categories is None or e.category in categories]

        for el in shown:
            rx = max(0, min(w - 2, el.rect[0] - left))
            ry = max(0, min(h - 2, el.rect[1] - top))
            rw = max(4, min(w - rx, el.rect[2]))
            rh = max(4, min(h - ry, el.rect[3]))
            color = _CATEGORY_COLORS_BGR.get(el.category, (220, 220, 220))
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), color, 1, cv2.LINE_AA)

            badge = str(el.som_id)
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            bx2 = min(w - 1, rx + tw + 8)
            by2 = min(h - 1, ry + th + 6)
            cv2.rectangle(canvas, (rx, ry), (bx2, by2), (16, 20, 32), -1)
            cv2.rectangle(canvas, (rx, ry), (bx2, by2), color, 1, cv2.LINE_AA)
            cv2.putText(canvas, badge, (rx + 4, ry + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        return canvas, shown

    def query_vlm_som_choice(
        self,
        annotated_bgr: np.ndarray,
        elements: List[SoMElement],
        instruction: str,
        ollama_url: str = "http://127.0.0.1:11434",
        vlm_model: str = "qwen2.5vl:3b",
        timeout: float = 3.5,
    ) -> Optional[Dict[str, Any]]:
        """Optional VLM Set-of-Marks fallback (local Ollama VLM or Gemini API if GEMINI_API_KEY is set)."""
        if annotated_bgr is None or annotated_bgr.size == 0 or not elements:
            return None
        ok, buf = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return None
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
        valid_ids = {e.som_id: e for e in elements}
        prompt = (
            f"TFT Set-of-Marks UI selection. Goal: {instruction}\n"
            f"Valid numbered boxes: {', '.join(f'{e.som_id}:{e.label}' for e in elements[:72])}.\n"
            'Respond ONLY with strict JSON: {"som_id": <int>, "reason": "<short Vietnamese reason>"}'
        )

        # 1) Try local Ollama VLM first (zero cloud latency & zero cost)
        try:
            r = requests.post(
                f"{ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": vlm_model,
                    "prompt": prompt,
                    "images": [b64_img],
                    "stream": False,
                    "format": "json",
                },
                timeout=timeout,
            )
            if r.status_code == 200:
                raw = (r.json().get("response") or "").strip()
                parsed = _extract_json_dict(raw)
                if parsed and int(parsed.get("som_id", -1)) in valid_ids:
                    sid = int(parsed["som_id"])
                    return {"som_id": sid, "element": valid_ids[sid], "reason": str(parsed.get("reason", "")), "backend": "ollama-vlm"}
        except Exception:
            pass

        # 2) Optional Gemini API fallback when user sets GEMINI_API_KEY
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                            ]
                        }
                    ]
                }
                r = requests.post(url, json=payload, timeout=timeout + 2.0)
                if r.status_code == 200:
                    cands = r.json().get("candidates") or []
                    text = cands[0]["content"]["parts"][0]["text"] if cands else ""
                    parsed = _extract_json_dict(text)
                    if parsed and int(parsed.get("som_id", -1)) in valid_ids:
                        sid = int(parsed["som_id"])
                        return {"som_id": sid, "element": valid_ids[sid], "reason": str(parsed.get("reason", "")), "backend": "gemini-vlm"}
            except Exception:
                pass
        return None


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except (ValueError, json.JSONDecodeError):
            pass
        pos = idx + 1
