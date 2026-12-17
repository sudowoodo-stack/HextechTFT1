"""Thread-safe TFTGameStateTracker: tracks full match state, 3x star merges, JSON snapshots & JSONL dataset."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import DATASET_DIR, ensure_dirs
from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CRAFT_RECIPES,
    ITEM_VI_NAMES,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)


def _canonical_augment_key(raw: str) -> str:
    """Normalize VI/EN/Riot augment strings (stripping TFT\\d+_Augment_ / DA_ prefixes) for deduplication."""
    s = strip_accents(str(raw or "")).lower().strip()
    if not s:
        return ""
    s = re.sub(r"^(?:tft\d*_augment_|da_(?:\d+_)?)", "", s)
    plus_suffix = ""
    if s.endswith("++") or s.endswith("plusplus"):
        plus_suffix = "++"
        s = re.sub(r"(?:\+\+|plusplus)$", "", s)
    elif s.endswith("+") or s.endswith("plus"):
        plus_suffix = "+"
        s = re.sub(r"(?:\+|plus)$", "", s)
    tok = re.sub(r"[^a-z0-9]", "", s)
    return f"{tok}{plus_suffix}" if tok else ""


def _is_raw_augment_api_id(raw: str) -> bool:
    return bool(re.match(r"^(?:DA_|TFT\d*_Augment_)", str(raw or "").strip(), re.I))


def _parse_stage_tuple(stage_str: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$", str(stage_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


@dataclass
class TrackedUnit:
    key: str
    star: int = 1
    items: List[str] = field(default_factory=list)
    missing_ticks: int = 0


class TFTGameStateTracker:
    """Thread-safe central match memory (Stage, HP, Gold, Level, XP, Streak, Shop, 9 Bench, 28 Board, 10 Items, 3 Augments)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.stage: str = "1-1"
        self.hp: int = 100
        self.gold: int = 0
        self.level: int = 1
        self.cur_xp: int = 0
        self.max_xp: int = 2
        self.streak: int = 0
        self.in_combat: bool = False
        self.target_comp_title: str = ""
        self.target_champs: List[str] = []

        self.shop: List[Optional[str]] = [None] * 5
        self.bench: Dict[int, TrackedUnit] = {}  # 0..8
        self.board: Dict[Tuple[int, int], TrackedUnit] = {}  # (0..3, 0..6)
        self.item_bench: List[Dict[str, Any]] = []  # up to 10 slots
        self.augments_picked: List[str] = []
        self._augment_token_map: Dict[str, set[str]] = {}
        self.opening_encounter: str = ""
        self.unlocked_champs: List[str] = []
        self.equipped_counts: Dict[str, int] = {}
        # Per-domain mutation timestamps so stale passive vision frames never clobber fresher executor state
        self._domain_ts: Dict[str, float] = {
            "shop": 0.0,
            "gold": 0.0,
            "item_bench": 0.0,
            "board": 0.0,
            "bench": 0.0,
        }
        # Pending 2-frame confirmation for multi-level / multi-stage passive OCR jumps [H3]
        self._pending_level: Optional[Tuple[int, int]] = None
        self._pending_stage: Optional[Tuple[str, int]] = None
        # Stale TFTEoGStats.json item-overwrite guard (prevents same-round EoG from restoring removed items!)
        self._last_eog_version: float = -1.0
        self._item_mutated_units: set[Tuple[int, int]] = set()

    def _touch_domain(self, *domains: str, ts: Optional[float] = None) -> None:
        stamp = time.time() if ts is None else float(ts)
        for d in domains:
            if stamp > self._domain_ts.get(d, 0.0):
                self._domain_ts[d] = stamp

    def _is_stale(self, domain: str, capture_ts: Optional[float]) -> bool:
        if capture_ts is None:
            return False
        return float(capture_ts) < self._domain_ts.get(domain, 0.0)

    def stage_tuple(self) -> Tuple[int, int]:
        """Return parsed (stage_num, round_num) tuple, defaulting to (2, 1) if unparseable."""
        with self._lock:
            return _parse_stage_tuple(self.stage) or (2, 1)

    def reset(self) -> None:
        with self._lock:
            self.stage = "1-1"
            self.hp = 100
            self.gold = 0
            self.level = 1
            self.cur_xp = 0
            self.max_xp = 2
            self.streak = 0
            self.in_combat = False
            self.shop = [None] * 5
            self.bench.clear()
            self.board.clear()
            self.item_bench.clear()
            self.augments_picked.clear()
            self._augment_token_map.clear()
            self.opening_encounter = ""
            self.unlocked_champs.clear()
            self.equipped_counts.clear()
            for k in self._domain_ts:
                self._domain_ts[k] = 0.0
            self._pending_level = None
            self._pending_stage = None
            self._last_eog_version = -1.0
            self._item_mutated_units.clear()

    def update_hud(
        self,
        stage: Optional[str] = None,
        hp: Optional[int] = None,
        gold: Optional[int] = None,
        level: Optional[int] = None,
        cur_xp: Optional[int] = None,
        max_xp: Optional[int] = None,
        streak: Optional[int] = None,
        in_combat: Optional[bool] = None,
        shop: Optional[List[Optional[str]]] = None,
        item_bench: Optional[List[Dict[str, Any]]] = None,
        capture_ts: Optional[float] = None,
        allow_level_decrease: bool = False,
        allow_stage_decrease: bool = False,
    ) -> None:
        """Selectively update non-None HUD fields with monotonic & freshness guards."""
        with self._lock:
            if stage is not None:
                cur_st = _parse_stage_tuple(self.stage)
                new_st = _parse_stage_tuple(stage)
                if allow_stage_decrease or cur_st is None or new_st is None:
                    self.stage = stage
                    self._pending_stage = None
                elif new_st >= cur_st:
                    # Passive OCR multi-stage or multi-round jump: require 2 consecutive identical readings [H3 / P2-3]
                    old_s, old_r = cur_st
                    new_s, new_r = new_st
                    is_stage_jump = (new_s > old_s + 1) or (new_s == old_s and new_r > old_r + 1)
                    if capture_ts is not None and is_stage_jump:
                        if self._pending_stage is not None and self._pending_stage[0] == stage:
                            cnt = self._pending_stage[1] + 1
                            if cnt >= 2:
                                self.stage = stage
                                self._pending_stage = None
                            else:
                                self._pending_stage = (stage, cnt)
                        else:
                            self._pending_stage = (stage, 1)
                    else:
                        self.stage = stage
                        self._pending_stage = None
                else:
                    self._pending_stage = None
            if hp is not None:
                self.hp = hp
            if gold is not None and not self._is_stale("gold", capture_ts):
                self.gold = int(gold)
                self._touch_domain("gold", ts=capture_ts)
            if level is not None:
                lvl_int = int(level)
                if allow_level_decrease:
                    self.level = lvl_int
                    self._pending_level = None
                elif lvl_int >= self.level:
                    # Passive OCR multi-level jump or premature +1 jump with >8 XP remaining: require 2 consecutive identical readings [H3 / P2-3]
                    is_level_jump = (
                        lvl_int > self.level + 1
                        or (
                            lvl_int == self.level + 1
                            and self.max_xp > 0
                            and (self.max_xp - self.cur_xp) > 8
                        )
                    )
                    if capture_ts is not None and is_level_jump:
                        if self._pending_level is not None and self._pending_level[0] == lvl_int:
                            cnt = self._pending_level[1] + 1
                            if cnt >= 2:
                                self.level = lvl_int
                                self._pending_level = None
                            else:
                                self._pending_level = (lvl_int, cnt)
                        else:
                            self._pending_level = (lvl_int, 1)
                    else:
                        self.level = lvl_int
                        self._pending_level = None
                else:
                    self._pending_level = None
            if cur_xp is not None:
                self.cur_xp = cur_xp
            if max_xp is not None:
                self.max_xp = max_xp
            if streak is not None:
                self.streak = streak
            if in_combat is not None:
                self.in_combat = in_combat
            if shop is not None and not self._is_stale("shop", capture_ts):
                self.shop = list(shop[:5]) + [None] * max(0, 5 - len(shop))
                self._touch_domain("shop", ts=capture_ts)
            if item_bench is not None and not self._is_stale("item_bench", capture_ts):
                self.item_bench = list(item_bench)
                self._touch_domain("item_bench", ts=capture_ts)

    def clear_shop_slot(self, slot_idx: int) -> None:
        """Thread-safely clear a purchased shop slot and stamp shop domain freshness."""
        with self._lock:
            if 0 <= slot_idx < len(self.shop):
                self.shop[slot_idx] = None
                self._touch_domain("shop")

    def add_augment(self, name: str, canonical_key: str = "") -> None:
        """Thread-safely record a picked augment, deduplicating canonically across VI names & Riot API IDs."""
        clean = str(name or "").strip()
        canon_raw = str(canonical_key or "").strip()
        if not clean and not canon_raw:
            return
        if not clean:
            clean = canon_raw

        cand_tokens = {
            tok
            for tok in (_canonical_augment_key(clean), _canonical_augment_key(canon_raw))
            if tok
        }
        with self._lock:
            for idx, existing in enumerate(self.augments_picked):
                existing_tokens = set(self._augment_token_map.get(existing, set()))
                ex_tok = _canonical_augment_key(existing)
                if ex_tok:
                    existing_tokens.add(ex_tok)
                if clean == existing or (cand_tokens and (cand_tokens & existing_tokens)):
                    merged_tokens = existing_tokens | cand_tokens
                    if _is_raw_augment_api_id(existing) and not _is_raw_augment_api_id(clean):
                        self.augments_picked[idx] = clean
                        self._augment_token_map.pop(existing, None)
                        self._augment_token_map[clean] = merged_tokens
                    else:
                        self._augment_token_map[existing] = merged_tokens
                    return
            self.augments_picked.append(clean)
            self._augment_token_map[clean] = cand_tokens

    def confirm_star_up(self, champ_key: str, star: int) -> None:
        """Reconcile an exact UE 5.7 TFT.log StarUp.2Star / StarUp.3Star event directly into board/bench."""
        ck = normalize_champ_key(champ_key)
        st_val = max(2, min(3, int(star)))
        if not ck:
            return
        with self._lock:
            # Prefer upgrading highest-star copy already on board, else bench
            board_locs = sorted(
                (rc for rc, u in self.board.items() if u.key == ck),
                key=lambda rc: (self.board[rc].star, len(self.board[rc].items)),
                reverse=True,
            )
            bench_locs = sorted(
                (idx for idx, u in self.bench.items() if u.key == ck),
                key=lambda idx: (self.bench[idx].star, len(self.bench[idx].items)),
                reverse=True,
            )
            if board_locs:
                keeper = self.board[board_locs[0]]
                if keeper.star < st_val:
                    keeper.star = st_val
                # Collapse lower-star duplicates that merged into this star-up
                merged_items: List[str] = list(keeper.items)
                for bi in [i for i in bench_locs if self.bench[i].star < st_val][:2]:
                    merged_items.extend(self.bench[bi].items)
                    del self.bench[bi]
                keeper.items = merged_items[:3]
                self._recount_equipped()
                self._touch_domain("board", "bench")
            elif bench_locs:
                keeper = self.bench[bench_locs[0]]
                if keeper.star < st_val:
                    keeper.star = st_val
                merged_items = list(keeper.items)
                for bi in [i for i in bench_locs[1:] if self.bench[i].star < st_val][:2]:
                    merged_items.extend(self.bench[bi].items)
                    del self.bench[bi]
                keeper.items = merged_items[:3]
                self._recount_equipped()
                self._touch_domain("bench")
            else:
                # Unit wasn't tracked yet -> record upgraded copy on first free bench slot (or replace an 'unknown')
                dst_b = next(
                    (i for i in range(9) if i not in self.bench),
                    next((i for i, u in self.bench.items() if u.key == "unknown"), None),
                )
                if dst_b is not None:
                    self.bench[dst_b] = TrackedUnit(key=ck, star=st_val, items=[])
                    self._touch_domain("bench")

    def remove_bench_unit(self, slot: int) -> Optional[TrackedUnit]:
        """Thread-safely remove a sold/displaced bench unit and recount equipped items."""
        with self._lock:
            u = self.bench.pop(int(slot), None)
            if u is not None:
                self._recount_equipped()
            self._touch_domain("bench")
            return u

    def remove_board_unit(self, rc: Tuple[int, int]) -> Optional[TrackedUnit]:
        """Thread-safely remove a sold/displaced board unit and recount equipped items."""
        with self._lock:
            key = (int(rc[0]), int(rc[1]))
            u = self.board.pop(key, None)
            if u is not None:
                self._recount_equipped()
            self._touch_domain("board")
            return u

    def consume_item_slots(self, physical_slots: List[int]) -> None:
        """Remove consumed physical item slots and shift higher slot indices upward (TFT 1x10 shift)."""
        removed_sorted = sorted({int(s) for s in physical_slots if s is not None})
        if not removed_sorted:
            return
        removed_set = set(removed_sorted)
        with self._lock:
            updated: List[Dict[str, Any]] = []
            for i, it in enumerate(self.item_bench):
                orig_slot = int(it.get("slot", i))
                if orig_slot in removed_set:
                    continue
                shift = sum(1 for rs in removed_sorted if rs < orig_slot)
                new_slot = max(0, orig_slot - shift)
                new_entry = dict(it)
                new_entry["slot"] = new_slot
                updated.append(new_entry)
            self.item_bench = updated
            self._touch_domain("item_bench")

    def add_unit_item(self, zone: str, loc: Any, item_key: str) -> bool:
        """Attach normalized item_key to a unit (combining loose base components if applicable) and recount."""
        ik = normalize_item_key(item_key)
        if not ik:
            return False
        with self._lock:
            target: Optional[TrackedUnit] = None
            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                target = self.board.get((int(loc[0]), int(loc[1])))
            elif zone == "bench":
                try:
                    target = self.bench.get(int(loc))
                except (TypeError, ValueError):
                    target = None
            if target is None:
                return False

            # If equipping a base component onto a unit holding a loose component, auto-combine via CRAFT_RECIPES
            if ik in BASE_COMPONENTS_VI:
                for idx, held_raw in enumerate(target.items):
                    held = normalize_item_key(held_raw)
                    if held in BASE_COMPONENTS_VI:
                        pair = tuple(sorted((held, ik)))
                        rec = CRAFT_RECIPES.get(pair)
                        if rec:
                            target.items[idx] = rec[0]
                            self._recount_equipped()
                            self._touch_domain("board" if zone == "board" else "bench")
                            return True

            if len(target.items) >= 3:
                return False
            target.items.append(ik)
            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                self._item_mutated_units.add((int(loc[0]), int(loc[1])))
            self._recount_equipped()
            self._touch_domain("board" if zone == "board" else "bench")
            return True

    def mirror_board_state(self) -> None:
        """Flip all tracked board unit coordinates horizontally: (r, c) -> (r, 6 - c)."""
        with self._lock:
            self.board = {(r, 6 - c): u for (r, c), u in self.board.items()}
            self._touch_domain("board")

    def _check_star_merge(self, ck: str) -> bool:
        """Automatically merge 3 identical-star units (1★->2★->3★) prioritizing units on board."""
        merged_any = False
        for star in (1, 2):
            board_locs = [rc for rc, u in self.board.items() if u.key == ck and u.star == star]
            # Sort real bench slots (0..8) before any temporary sentinel (-1) so real slots are kept & sentinel consumed first
            bench_locs = sorted(
                (idx for idx, u in self.bench.items() if u.key == ck and u.star == star),
                key=lambda idx: (1 if idx < 0 else 0, idx),
            )
            total = len(board_locs) + len(bench_locs)
            while total >= 3:
                all_items: List[str] = []
                removed = 0
                keeper_loc: Optional[Tuple[str, Any]] = None
                if board_locs:
                    rc0 = board_locs.pop(0)
                    keeper_loc = ("board", rc0)
                    all_items.extend(self.board[rc0].items)
                    removed += 1
                else:
                    b0 = bench_locs.pop(0)
                    keeper_loc = ("bench", b0)
                    all_items.extend(self.bench[b0].items)
                    removed += 1

                # Consume remaining 2 copies (prefer consuming sentinel/bench first)
                while removed < 3 and bench_locs:
                    bi = bench_locs.pop()
                    all_items.extend(self.bench[bi].items)
                    del self.bench[bi]
                    removed += 1
                while removed < 3 and board_locs:
                    rc = board_locs.pop(0)
                    all_items.extend(self.board[rc].items)
                    del self.board[rc]
                    removed += 1

                if keeper_loc[0] == "board":
                    u = self.board[keeper_loc[1]]
                else:
                    u = self.bench[keeper_loc[1]]
                u.star = star + 1
                u.items = all_items[:3]
                merged_any = True
                board_locs = [rc for rc, unit in self.board.items() if unit.key == ck and unit.star == star]
                bench_locs = sorted(
                    (idx for idx, unit in self.bench.items() if unit.key == ck and unit.star == star),
                    key=lambda idx: (1 if idx < 0 else 0, idx),
                )
                total = len(board_locs) + len(bench_locs)
        return merged_any

    def record_buy(self, champ_key: str) -> Optional[int]:
        """Record a champion purchase into the first free bench slot (or merge on 9/9 full bench) and run star-merge."""
        ck = normalize_champ_key(champ_key)
        if not ck:
            return None
        with self._lock:
            slot = next((i for i in range(9) if i not in self.bench), None)
            if slot is not None:
                self.bench[slot] = TrackedUnit(key=ck, star=1)
                self._check_star_merge(ck)
                self._recount_equipped()
                self._touch_domain("bench", "board")
                return slot
            # Bench 9/9 full: allow legal 3-copy merge via temporary sentinel slot (-1)
            c1_board = sum(1 for u in self.board.values() if u.key == ck and u.star == 1)
            c1_bench = sum(1 for u in self.bench.values() if u.key == ck and u.star == 1)
            if c1_board + c1_bench >= 2:
                self.bench[-1] = TrackedUnit(key=ck, star=1)
                merged = self._check_star_merge(ck)
                if -1 in self.bench:
                    sentinel_u = self.bench.pop(-1)
                    if merged:
                        free = next((i for i in range(9) if i not in self.bench), None)
                        if free is not None:
                            self.bench[free] = sentinel_u
                self._recount_equipped()
                self._touch_domain("bench", "board")
                return -1 if merged else None
            return None

    def set_board_unit(self, row: int, col: int, champ_key: str, star: int = 1, items: Optional[List[str]] = None) -> None:
        ck = normalize_champ_key(champ_key)
        with self._lock:
            norm_items = [normalize_item_key(x) for x in (items or []) if normalize_item_key(x)]
            self.board[(row, col)] = TrackedUnit(key=ck, star=star, items=norm_items)
            self._recount_equipped()
            self._touch_domain("board")

    def set_bench_unit(self, slot: int, champ_key: str, star: int = 1, items: Optional[List[str]] = None) -> None:
        ck = normalize_champ_key(champ_key)
        with self._lock:
            if 0 <= slot < 9:
                norm_items = [normalize_item_key(x) for x in (items or []) if normalize_item_key(x)]
                self.bench[slot] = TrackedUnit(key=ck, star=star, items=norm_items)
                self._recount_equipped()
                self._touch_domain("bench")

    def move_unit(self, src: Tuple[str, Any], dst: Tuple[str, Any]) -> None:
        """Record drag/swap between ('bench', idx) and ('board', (r, c))."""
        with self._lock:
            src_map = self.bench if src[0] == "bench" else self.board
            dst_map = self.bench if dst[0] == "bench" else self.board
            u_src = src_map.pop(src[1], None)
            u_dst = dst_map.pop(dst[1], None)
            if u_src is not None:
                dst_map[dst[1]] = u_src
            if u_dst is not None:
                src_map[src[1]] = u_dst
            self._recount_equipped()
            self._touch_domain("bench" if src[0] == "bench" else "board", "bench" if dst[0] == "bench" else "board")

    def clear_unit_items(self, zone: str, loc: Any) -> List[str]:
        """Normalize loc, clear items from the target unit, recount equipped items, and return removed item keys."""
        with self._lock:
            target: Optional[TrackedUnit] = None
            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                target = self.board.get((int(loc[0]), int(loc[1])))
            elif zone == "bench":
                try:
                    target = self.bench.get(int(loc))
                except (TypeError, ValueError):
                    target = None
            if target is None:
                return []
            removed_items = [normalize_item_key(x) for x in target.items if normalize_item_key(x)]
            target.items.clear()
            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                self._item_mutated_units.add((int(loc[0]), int(loc[1])))
            self._recount_equipped()
            self._touch_domain("board" if zone == "board" else "bench")
            return removed_items

    def return_items_to_bench(self, item_keys: List[str]) -> None:
        """Append stripped/sold item keys into free physical item_bench slots (0..9) and decrement equipped_counts cleanly."""
        if not item_keys:
            return
        norm_keys = [normalize_item_key(x) for x in item_keys if normalize_item_key(x)]
        # Thief's Gloves generates 2 temporary bonus items each round — ONLY return the Gloves itself!
        tg = next((k for k in norm_keys if k in ("thiefsgloves", "thiefsglovesradiant")), None)
        if tg is not None:
            norm_keys = [tg]
        with self._lock:
            used_slots = {int(it.get("slot", i)) for i, it in enumerate(self.item_bench)}
            added_any = False
            for ik in norm_keys:
                free_s = next((s for s in range(10) if s not in used_slots), None)
                if free_s is not None:
                    used_slots.add(free_s)
                    self.item_bench.append({
                        "slot": free_s,
                        "key": ik,
                        "is_component": ik in BASE_COMPONENTS_VI,
                        "stacked": False,
                    })
                    added_any = True
                actual_on_units = sum(
                    1
                    for u in list(self.board.values()) + list(self.bench.values())
                    for it in u.items
                    if normalize_item_key(it) == ik
                )
                cur_cnt = int(self.equipped_counts.get(ik, 0))
                if cur_cnt > actual_on_units:
                    new_cnt = max(actual_on_units, cur_cnt - 1)
                    if new_cnt > 0:
                        self.equipped_counts[ik] = new_cnt
                    else:
                        self.equipped_counts.pop(ik, None)
            if added_any:
                self._touch_domain("item_bench")

    def reconcile_vision_board(self, visible_hexes: List[Tuple[int, int]], capture_ts: Optional[float] = None) -> None:
        """During planning phase, clear tracked board units absent for consecutive vision ticks (3 ticks if empty)."""
        with self._lock:
            if self.in_combat or self._is_stale("board", capture_ts):
                return
            vis = set(visible_hexes)
            # Require 3 missing ticks when vision suddenly reports 0 units (guards post-combat return animation!)
            req_ticks = 3 if (not vis and len(self.board) >= 2) else 2
            to_remove = []
            for rc, unit in self.board.items():
                if rc in vis:
                    unit.missing_ticks = 0
                else:
                    unit.missing_ticks += 1
                    if unit.missing_ticks >= req_ticks:
                        to_remove.append(rc)
            for rc in to_remove:
                del self.board[rc]
            if to_remove:
                self._recount_equipped()

    def sync_live_board_and_bench(
        self,
        occupied_hexes: List[Tuple[int, int]],
        eog_units: List[Dict[str, Any]],
        occupied_bench_slots: List[int],
        champ_roles: Optional[Dict[str, str]] = None,
        capture_ts: Optional[float] = None,
        eog_version: Optional[float] = None,
    ) -> None:
        """Reconcile live vision HP-bar hexes/bench slots with TFTEoGStats.json boardPieces so FSM Planner sees real units."""
        with self._lock:
            if self.in_combat:
                return
            roles = champ_roles or {}
            eog_advanced = (eog_version is None) or (float(eog_version) != self._last_eog_version)
            if eog_version is not None and float(eog_version) != self._last_eog_version:
                self._last_eog_version = float(eog_version)
                self._item_mutated_units.clear()

            # 1) Sync Bench slots from bench_scan_rect green HP bars (preserve identities across merges/slot shifts!)
            if not self._is_stale("bench", capture_ts):
                vis_bench = set(occupied_bench_slots)
                # Guard combat-exit transition where UE 5.7 temporarily hides bench HP bars (occ_bench=[])
                req_bench_ticks = 4 if (not vis_bench and len(self.bench) >= 1) else 2
                missing_known: List[Tuple[int, TrackedUnit]] = []
                to_drop: List[int] = []
                for idx in list(self.bench.keys()):
                    if idx in vis_bench:
                        self.bench[idx].missing_ticks = 0
                    else:
                        self.bench[idx].missing_ticks += 1
                        if self.bench[idx].missing_ticks >= req_bench_ticks:
                            u_m = self.bench[idx]
                            if u_m.key and u_m.key != "unknown":
                                missing_known.append((idx, u_m))
                            to_drop.append(idx)
                for idx in to_drop:
                    del self.bench[idx]
                # Re-map displaced known units (e.g. after buy-index offset or 2★ merge) onto new OR 'unknown' bench slots!
                remap_slots = [
                    idx for idx in occupied_bench_slots
                    if idx not in self.bench or self.bench[idx].key == "unknown"
                ]
                for old_idx, u_m in missing_known:
                    if not remap_slots:
                        break
                    best_new = min(remap_slots, key=lambda ni: abs(ni - old_idx))
                    remap_slots.remove(best_new)
                    u_m.missing_ticks = 0
                    self.bench[best_new] = u_m
                for idx in occupied_bench_slots:
                    if idx not in self.bench:
                        self.bench[idx] = TrackedUnit(key="unknown", star=1, items=[])
                self._touch_domain("bench", ts=capture_ts)

            # 2) Sync Board hexes from board_scan_rect green HP bars + TFTEoGStats.json units (guarded by board freshness)
            if not self._is_stale("board", capture_ts):
                # ALWAYS reconcile board even when occupied_hexes is empty so ghost units clear!
                self.reconcile_vision_board(occupied_hexes, capture_ts=capture_ts)

                if occupied_hexes:
                    unmapped_hexes = [rc for rc in occupied_hexes if rc not in self.board]
                    # Normalize all incoming EoG unit records
                    eog_by_key: Dict[str, List[Dict[str, Any]]] = {}
                    for eu in eog_units:
                        ek = normalize_champ_key(eu.get("key", ""))
                        if not ek:
                            continue
                        norm_items = [normalize_item_key(x) for x in (eu.get("items") or []) if normalize_item_key(x)]
                        eog_by_key.setdefault(ek, []).append({
                            "key": ek,
                            "star": max(1, int(eu.get("tier") or eu.get("star") or 1)),
                            "items": norm_items[:3],
                        })
                    for ek_list in eog_by_key.values():
                        ek_list.sort(key=lambda d: (d["star"], len(d["items"])), reverse=True)

                    # Refresh star & normalized items of already-tracked board units
                    tracked_by_key: Dict[str, List[Tuple[int, int]]] = {}
                    for rc, u in self.board.items():
                        if u.key and u.key != "unknown":
                            tracked_by_key.setdefault(u.key, []).append(rc)
                    for uk, rcs in tracked_by_key.items():
                        rcs.sort(key=lambda r_c: (self.board[r_c].star, len(self.board[r_c].items)), reverse=True)
                        eog_list = eog_by_key.get(uk)
                        if eog_list:
                            for rc in rcs:
                                if not eog_list:
                                    break
                                matched_eu = eog_list.pop(0)
                                self.board[rc].star = matched_eu["star"]
                                # Never clobber mid-round removed/equipped items with stale same-round TFTEoGStats.json!
                                if eog_advanced or rc not in self._item_mutated_units:
                                    self.board[rc].items = list(matched_eu["items"])

                    rem_eog: List[Dict[str, Any]] = []
                    for ek_list in eog_by_key.values():
                        rem_eog.extend(ek_list)

                    # Refresh any 'unknown' hexes if we have real EoG units
                    for rc, u in list(self.board.items()):
                        if u.key == "unknown" and rem_eog:
                            pick_i = 0
                            for idx_e, eu in enumerate(rem_eog):
                                is_front = roles.get(eu["key"], "ad") in ("tank", "bruiser")
                                if (rc[0] <= 1 and is_front) or (rc[0] >= 2 and not is_front):
                                    pick_i = idx_e
                                    break
                            eu = rem_eog.pop(pick_i)
                            self.board[rc] = TrackedUnit(key=eu["key"], star=eu["star"], items=eu["items"])

                    for rc in unmapped_hexes:
                        if rem_eog:
                            pick_i = 0
                            for idx_e, eu in enumerate(rem_eog):
                                is_front = roles.get(eu["key"], "ad") in ("tank", "bruiser")
                                if (rc[0] <= 1 and is_front) or (rc[0] >= 2 and not is_front):
                                    pick_i = idx_e
                                    break
                            eu = rem_eog.pop(pick_i)
                            self.board[rc] = TrackedUnit(key=eu["key"], star=eu["star"], items=eu["items"])
                        else:
                            self.board[rc] = TrackedUnit(key="unknown", star=1, items=[])
                self._recount_equipped()
                self._touch_domain("board", ts=capture_ts)

    def _recount_equipped(self) -> None:
        counts: Dict[str, int] = {}
        for u in list(self.board.values()) + list(self.bench.values()):
            norm_u = [normalize_item_key(x) for x in u.items if normalize_item_key(x)]
            # Thief's Gloves rolls 2 temporary items each round — only count the Gloves itself in permanent equipped_counts!
            tg = next((k for k in norm_u if k in ("thiefsgloves", "thiefsglovesradiant")), None)
            if tg is not None:
                counts[tg] = counts.get(tg, 0) + 1
                continue
            for it in norm_u:
                counts[it] = counts.get(it, 0) + 1
        self.equipped_counts = counts

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ts": round(time.time(), 2),
                "stage": self.stage,
                "hp": self.hp,
                "gold": self.gold,
                "level": self.level,
                "xp": f"{self.cur_xp}/{self.max_xp}",
                "streak": self.streak,
                "in_combat": self.in_combat,
                "target_comp": self.target_comp_title,
                "target_champs": list(self.target_champs),
                "shop": list(self.shop),
                "board": {f"{r},{c}": asdict(u) for (r, c), u in self.board.items()},
                "bench": {str(i): asdict(u) for i, u in self.bench.items()},
                "item_bench": list(self.item_bench),
                "augments": list(self.augments_picked),
                "opening_encounter": self.opening_encounter,
                "unlocked_champs": list(self.unlocked_champs),
            }

    def build_vietnamese_round_prompt(self) -> str:
        """Format current state as a Vietnamese Round Plan prompt compatible with Qwen3-0.6B / LLM_TFT."""
        with self._lock:
            board_str = ", ".join(
                f"{u.key}({u.star}★{':' + '+'.join(u.items) if u.items else ''})@({r},{c})"
                for (r, c), u in sorted(self.board.items())
            ) or "trống"
            bench_str = ", ".join(
                f"{u.key}({u.star}★)#{i}" for i, u in sorted(self.bench.items())
            ) or "trống"
            shop_str = ", ".join(s or "_" for s in self.shop)
            items_str = ", ".join(
                ITEM_VI_NAMES.get(it.get("key", ""), it.get("key", ""))
                for it in self.item_bench
            ) or "trống"
            augs_str = ", ".join(self.augments_picked) or "chưa có"
            enc_part = f" | Sự kiện: {self.opening_encounter}" if self.opening_encounter else ""
            return (
                f"Vòng {self.stage} | HP {self.hp} | Vàng {self.gold} | Cấp {self.level} "
                f"(XP {self.cur_xp}/{self.max_xp}, ra sân tối đa {self.level}) | Chuỗi {self.streak}{enc_part}\n"
                f"Đội meta: {self.target_comp_title or 'chưa rõ'} ({', '.join(self.target_champs)})\n"
                f"Shop: [{shop_str}]\n"
                f"Trên sàn: {board_str}\n"
                f"Hàng chờ: {bench_str}\n"
                f"Đồ chờ: {items_str}\n"
                f"Lõi đã chọn: {augs_str}\n"
                'Kế hoạch vòng chuẩn bị: tiết kiệm/lên cấp/roll, mua tướng nào trong shop, bán tướng nào ở hàng chờ, '
                'tướng nào vào sân (in), tướng nào ra hàng chờ (out), ai là carry, ghép đồ gì cho ai (items), '
                'mirror_side (true/false). Trả duy nhất JSON hợp lệ.'
            )

    def write_snapshot_atomic(self, path: Optional[Path] = None) -> Path:
        ensure_dirs()
        target = path or (DATASET_DIR / "live_state.json")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def append_jsonl_record(self, action_obj: Dict[str, Any], path: Optional[Path] = None) -> None:
        ensure_dirs()
        target = path or (DATASET_DIR / "tft_round_dataset.jsonl")
        rec = {
            "state": self.to_dict(),
            "prompt": self.build_vietnamese_round_prompt(),
            "action": action_obj,
        }
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
