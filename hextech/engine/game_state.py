"""Thread-safe TFTGameStateTracker: tracks full match state, 3x star merges, JSON snapshots & JSONL dataset."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ..config import DATASET_DIR, ensure_dirs
from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CRAFT_RECIPES,
    ITEM_VI_NAMES,
    RANGE_EXTENDER_ITEMS,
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


def _max_weight_bipartite_match(
    n_rows: int,
    n_cols: int,
    weight_fn: Callable[[int, int], float],
) -> List[Tuple[int, int]]:
    """Exact O(min(R,C)^2 * max(R,C)) Hungarian maximum-weight bipartite matching (<0.05ms for N<=10)."""
    if n_rows <= 0 or n_cols <= 0:
        return []
    transposed = n_rows > n_cols
    r_cnt, c_cnt = (n_cols, n_rows) if transposed else (n_rows, n_cols)
    u = [0.0] * (r_cnt + 1)
    v = [0.0] * (c_cnt + 1)
    p = [0] * (c_cnt + 1)
    way = [0] * (c_cnt + 1)
    for i in range(1, r_cnt + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (c_cnt + 1)
        used = [False] * (c_cnt + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, c_cnt + 1):
                if not used[j]:
                    w = weight_fn(j - 1, i0 - 1) if transposed else weight_fn(i0 - 1, j - 1)
                    cur = (-w) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(c_cnt + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    matches: List[Tuple[int, int]] = []
    for j in range(1, c_cnt + 1):
        if p[j] != 0:
            if transposed:
                matches.append((j - 1, p[j] - 1))
            else:
                matches.append((p[j] - 1, j - 1))
    matches.sort()
    return matches


@dataclass
class TrackedUnit:
    key: str
    star: int = 1
    items: List[str] = field(default_factory=list)
    missing_ticks: int = 0
    identity_verified: bool = True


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
        self.stage2_rerolls: int = 0
        self.equipped_counts: Dict[str, int] = {}
        # Per-domain mutation timestamps so stale passive vision frames never clobber fresher executor state
        self._domain_ts: Dict[str, float] = {
            "shop": 0.0,
            "gold": 0.0,
            "xp": 0.0,
            "item_bench": 0.0,
            "board": 0.0,
            "bench": 0.0,
        }
        # Pending multi-frame confirmations for passive OCR spikes & self-recovery [H3]
        self._pending_level: Optional[Tuple[int, int]] = None
        self._pending_stage: Optional[Tuple[str, int]] = None
        self._pending_stage_down: Optional[Tuple[str, int]] = None
        self._last_stage_ts: float = 0.0
        self._pending_gold_drop: Optional[Tuple[int, int]] = None
        self._gold_initialized: bool = False
        self._pending_gold_spike: Optional[int] = None
        self._pending_gold_spike_streak: int = 0
        self._pending_xp_drop: Optional[Tuple[int, int]] = None
        # Bench unknown creation 4-frame debounce & reclamation timestamps
        self._pending_bench_unknowns: Dict[int, int] = {}
        self._unknown_bench_created_ts: Dict[int, float] = {}
        # Stale TFTEoGStats.json item/star overwrite guards (timestamped per board hex)
        self._last_eog_version: float = -1.0
        self._unit_item_mutated_ts: Dict[Tuple[int, int], float] = {}
        self._unit_star_mutated_ts: Dict[Tuple[int, int], float] = {}
        self._local_star_floor_by_key: Dict[str, Tuple[int, float]] = {}
        self._recently_dropped_bench: Dict[int, Tuple[TrackedUnit, float]] = {}
        self.dummy_hexes: Set[Tuple[int, int]] = set()
        self._local_deployed_hexes: Set[Tuple[int, int]] = set()
        self._last_local_board_mutation_ts: float = 0.0
        self.visible_board_bar_count: int = 0
        # Last verified board hex per champion key with ~45s retention window across HP-bar flicker/combat
        self._last_known_hex_by_key: Dict[str, Tuple[int, int]] = {}
        self._last_known_hex_ts_by_key: Dict[str, float] = {}
        self._last_known_star_by_key: Dict[str, int] = {}

    def _record_local_star_floor(self, ck: str, new_star: int, ts: Optional[float] = None) -> None:
        st_i = int(new_star or 1)
        if not ck or ck == "unknown" or st_i < 2:
            return
        stamp = time.time() if ts is None else float(ts)
        prev = self._local_star_floor_by_key.get(ck)
        if prev is None or st_i >= prev[0]:
            self._local_star_floor_by_key[ck] = (st_i, stamp)
        for d_idx in [
            idx_d
            for idx_d, (u_d, _ts_d) in self._recently_dropped_bench.items()
            if u_d.key == ck and u_d.star < st_i
        ]:
            self._recently_dropped_bench.pop(d_idx, None)

    def _prune_star_floor_if_gone(self, ck: str) -> None:
        if not ck or ck not in self._local_star_floor_by_key:
            return
        fl_star, _fl_ts = self._local_star_floor_by_key[ck]
        still_present = any(
            u.key == ck and u.star >= fl_star
            for u in list(self.board.values()) + list(self.bench.values())
        )
        if not still_present:
            self._local_star_floor_by_key.pop(ck, None)

    def _set_last_known_hex(self, ck: str, rc: Tuple[int, int], star: int = 1, ts: Optional[float] = None) -> None:
        if ck and ck != "unknown":
            self._last_known_hex_by_key[ck] = rc
            self._last_known_hex_ts_by_key[ck] = time.time() if ts is None else float(ts)
            self._last_known_star_by_key[ck] = max(1, int(star or 1))

    def _clear_last_known_hex(self, ck: str, only_if_rc: Optional[Tuple[int, int]] = None) -> None:
        if not ck:
            return
        if only_if_rc is None or self._last_known_hex_by_key.get(ck) == only_if_rc:
            self._last_known_hex_by_key.pop(ck, None)
            self._last_known_hex_ts_by_key.pop(ck, None)
            self._last_known_star_by_key.pop(ck, None)

    @property
    def _item_mutated_units(self) -> set[Tuple[int, int]]:
        """Backward-compatible set view of board hexes with pending local item mutations."""
        return set(self._unit_item_mutated_ts.keys())

    def _touch_domain(self, *domains: str, ts: Optional[float] = None, local: bool = True) -> None:
        stamp = time.time() if ts is None else float(ts)
        for d in domains:
            if stamp > self._domain_ts.get(d, 0.0):
                self._domain_ts[d] = stamp
            if local and d == "board" and stamp > self._last_local_board_mutation_ts:
                self._last_local_board_mutation_ts = stamp

    def _is_stale(self, domain: str, capture_ts: Optional[float]) -> bool:
        if capture_ts is None:
            return False
        return float(capture_ts) < self._domain_ts.get(domain, 0.0)

    def stage_tuple(self) -> Tuple[int, int]:
        """Return parsed (stage_num, round_num) tuple, defaulting to (2, 1) if unparseable."""
        with self._lock:
            return _parse_stage_tuple(self.stage) or (2, 1)

    def record_stage2_reroll(self) -> int:
        """Thread-safely increment stage2_rerolls when rolling before Stage 2-4 Carousel (e.g. Seraphine unlock)."""
        with self._lock:
            if self.stage_tuple() < (2, 4):
                self.stage2_rerolls += 1
            return self.stage2_rerolls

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
            self.stage2_rerolls = 0
            self.equipped_counts.clear()
            for k in self._domain_ts:
                self._domain_ts[k] = 0.0
            self._pending_level = None
            self._pending_stage = None
            self._pending_stage_down = None
            self._last_stage_ts = 0.0
            self._pending_gold_drop = None
            self._gold_initialized = False
            self._pending_gold_spike = None
            self._pending_gold_spike_streak = 0
            self._pending_xp_drop = None
            self._pending_bench_unknowns.clear()
            self._unknown_bench_created_ts.clear()
            self._last_eog_version = -1.0
            self._unit_item_mutated_ts.clear()
            self._unit_star_mutated_ts.clear()
            self._local_star_floor_by_key.clear()
            self._recently_dropped_bench.clear()
            self.dummy_hexes.clear()
            self._local_deployed_hexes.clear()
            self._last_local_board_mutation_ts = 0.0
            self.visible_board_bar_count = 0
            self._last_known_hex_by_key.clear()
            self._last_known_hex_ts_by_key.clear()
            self._last_known_star_by_key.clear()

    def invalidate_board_identities(self, reason: str = "") -> None:
        """Mark all board units unverified; preserve last-known hex anchors on 'human_drag' so unmoved units re-verify cleanly."""
        with self._lock:
            for u in self.board.values():
                u.identity_verified = False
            if str(reason or "").strip().lower() != "human_drag":
                self._last_known_hex_by_key.clear()
                self._last_known_hex_ts_by_key.clear()
                self._last_known_star_by_key.clear()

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
                now_stage_ts = float(capture_ts) if capture_ts is not None else time.time()
                if allow_stage_decrease or cur_st is None or new_st is None:
                    self.stage = stage
                    self._pending_stage = None
                    self._pending_stage_down = None
                    self._last_stage_ts = now_stage_ts
                elif new_st >= cur_st:
                    old_s, old_r = cur_st
                    new_s, new_r = new_st
                    if capture_ts is not None and new_s > old_s + 1:
                        # Never accept impossible passive OCR stage jump (e.g. 1-1 -> 3-1) unless stuck on 1-1 > 120s
                        can_escape_11 = (
                            self.stage == "1-1"
                            and self._last_stage_ts > 0.0
                            and (float(capture_ts) - self._last_stage_ts) > 120.0
                        )
                        if not can_escape_11:
                            if self.stage == "1-1" and self._last_stage_ts == 0.0:
                                self._last_stage_ts = float(capture_ts)
                            self._pending_stage = None
                        else:
                            if self._pending_stage is not None and self._pending_stage[0] == stage:
                                cnt = self._pending_stage[1] + 1
                                if cnt >= 2:
                                    self.stage = stage
                                    self._pending_stage = None
                                    self._pending_stage_down = None
                                    self._last_stage_ts = float(capture_ts)
                                else:
                                    self._pending_stage = (stage, cnt)
                            else:
                                self._pending_stage = (stage, 1)
                    else:
                        # Passive OCR multi-round jump within same stage: require 2 consecutive identical readings [H3 / P2-3]
                        is_stage_jump = (new_s > old_s + 1) or (new_s == old_s and new_r > old_r + 1)
                        if capture_ts is not None and is_stage_jump:
                            if self._pending_stage is not None and self._pending_stage[0] == stage:
                                cnt = self._pending_stage[1] + 1
                                if cnt >= 2:
                                    self.stage = stage
                                    self._pending_stage = None
                                    self._pending_stage_down = None
                                    self._last_stage_ts = float(capture_ts)
                                else:
                                    self._pending_stage = (stage, cnt)
                            else:
                                self._pending_stage = (stage, 1)
                        else:
                            self.stage = stage
                            self._pending_stage = None
                            self._pending_stage_down = None
                            self._last_stage_ts = now_stage_ts
                else:
                    # Lower-stage passive OCR self-recovery (guards against a stuck higher stage)
                    self._pending_stage = None
                    if capture_ts is not None:
                        new_s, new_r = new_st
                        if 1 <= new_s <= 9 and 1 <= new_r <= 7 and not (new_s == 1 and new_r > 4):
                            if self._pending_stage_down is not None:
                                prev_s_str, prev_cnt = self._pending_stage_down
                                prev_st = _parse_stage_tuple(prev_s_str)
                                if prev_s_str == stage:
                                    cnt_down = prev_cnt + 1
                                elif prev_st is not None and (
                                    (new_s == prev_st[0] and new_r == prev_st[1] + 1)
                                    or (new_s == prev_st[0] + 1 and new_r == 1)
                                ):
                                    # Sequential +1 round at lower stage (e.g. 2-1 -> 2-2) counts as +2
                                    cnt_down = prev_cnt + 2
                                else:
                                    cnt_down = 1
                            else:
                                cnt_down = 1
                            if cnt_down >= 4:
                                self.stage = stage
                                self._pending_stage_down = None
                                self._last_stage_ts = float(capture_ts)
                            else:
                                self._pending_stage_down = (stage, cnt_down)
            if hp is not None:
                self.hp = hp
            if gold is not None and not self._is_stale("gold", capture_ts):
                g_int = max(0, int(gold))
                delta_g = g_int - self.gold
                if self.gold == 0 or not self._gold_initialized:
                    is_upward_spike = g_int > 300
                else:
                    is_upward_spike = (delta_g > 45) or (g_int > 250 and delta_g > 25)

                if is_upward_spike:
                    # Symmetric 2-frame confirmation guard for anomalous upward OCR gold spikes (e.g. 61->1060)
                    # while accepting real cashouts (Golden Egg / Heartsteel) within +/-5g on frame 2.
                    self._pending_gold_drop = None
                    if (
                        self._pending_gold_spike is not None
                        and abs(g_int - self._pending_gold_spike) <= 5
                    ):
                        self._pending_gold_spike_streak += 1
                    else:
                        self._pending_gold_spike = g_int
                        self._pending_gold_spike_streak = 1
                    if self._pending_gold_spike_streak >= 2:
                        self.gold = g_int
                        self._gold_initialized = True
                        self._pending_gold_spike = None
                        self._pending_gold_spike_streak = 0
                        self._touch_domain("gold", ts=capture_ts)
                elif capture_ts is None:
                    self.gold = g_int
                    self._gold_initialized = True
                    self._pending_gold_drop = None
                    self._pending_gold_spike = None
                    self._pending_gold_spike_streak = 0
                    self._touch_domain("gold", ts=None)
                elif self.gold >= 20 and g_int < 10:
                    # Guard passive OCR dropping ones digit (e.g. 71->7, 63->6, 54->6): require >=3 consecutive low readings
                    self._pending_gold_spike = None
                    self._pending_gold_spike_streak = 0
                    cnt_g = (self._pending_gold_drop[1] + 1) if self._pending_gold_drop is not None else 1
                    if cnt_g >= 3:
                        self.gold = g_int
                        self._gold_initialized = True
                        self._pending_gold_drop = None
                        self._touch_domain("gold", ts=capture_ts)
                    else:
                        self._pending_gold_drop = (g_int, cnt_g)
                else:
                    self.gold = g_int
                    self._gold_initialized = True
                    self._pending_gold_drop = None
                    self._pending_gold_spike = None
                    self._pending_gold_spike_streak = 0
                    self._touch_domain("gold", ts=capture_ts)
            if (level is not None or cur_xp is not None or max_xp is not None) and not self._is_stale("xp", capture_ts):
                prev_level = self.level
                prev_max_xp = self.max_xp
                level_held = False
                level_rejected = False
                xp_updated = False
                if level is not None:
                    lvl_int = int(level)
                    if allow_level_decrease:
                        self.level = lvl_int
                        self._pending_level = None
                        xp_updated = True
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
                                    xp_updated = True
                                else:
                                    self._pending_level = (lvl_int, cnt)
                                    level_held = True
                            else:
                                self._pending_level = (lvl_int, 1)
                                level_held = True
                        else:
                            self.level = lvl_int
                            self._pending_level = None
                            xp_updated = True
                    else:
                        self._pending_level = None
                        if capture_ts is not None:
                            level_rejected = True
                if not level_held and not level_rejected:
                    if max_xp is not None:
                        self.max_xp = int(max_xp)
                        xp_updated = True
                    if cur_xp is not None:
                        cxp_int = max(0, int(cur_xp))
                        level_or_max_changed = (self.level != prev_level) or (self.max_xp != prev_max_xp)
                        if capture_ts is None or level_or_max_changed or cxp_int >= self.cur_xp:
                            self.cur_xp = cxp_int
                            self._pending_xp_drop = None
                            xp_updated = True
                        else:
                            # Prevent passive OCR cur_xp backward drop (e.g. 10/20 -> 1/20) when level & max_xp unchanged
                            if self._pending_xp_drop is not None and self._pending_xp_drop[0] == cxp_int:
                                cnt_xp = self._pending_xp_drop[1] + 1
                                if cnt_xp >= 2:
                                    self.cur_xp = cxp_int
                                    self._pending_xp_drop = None
                                    xp_updated = True
                                else:
                                    self._pending_xp_drop = (cxp_int, cnt_xp)
                            else:
                                self._pending_xp_drop = (cxp_int, 1)
                if xp_updated:
                    self._touch_domain("xp", ts=capture_ts)
            if streak is not None:
                self.streak = streak
            if in_combat is not None:
                was_in_combat = bool(self.in_combat)
                self.in_combat = bool(in_combat)
                if was_in_combat and not self.in_combat:
                    self._reconcile_deferred_star_merges()
            if shop is not None and not self._is_stale("shop", capture_ts):
                self.shop = list(shop[:5]) + [None] * max(0, 5 - len(shop))
                self._touch_domain("shop", ts=capture_ts)
            if item_bench is not None and not self._is_stale("item_bench", capture_ts):
                self.item_bench = list(item_bench)
                self._touch_domain("item_bench", ts=capture_ts)

    def set_in_combat(self, in_combat: bool) -> None:
        """Thread-safely update combat flag and reconcile deferred board+bench star merges on combat -> planning exit."""
        with self._lock:
            was_in_combat = bool(self.in_combat)
            self.in_combat = bool(in_combat)
            if was_in_combat and not self.in_combat:
                self._reconcile_deferred_star_merges()

    def update_phase(self, phase: str) -> None:
        """Update combat state from normalized phase string ('combat' | 'planning' | 'carousel' | 'augment') with deferred star-merge reconciliation."""
        p = str(phase or "").strip().lower()
        if p == "combat":
            self.set_in_combat(True)
        elif p in ("planning", "carousel", "augment"):
            self.set_in_combat(False)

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
            now_ts = time.time()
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
                keep_rc = board_locs[0]
                keeper = self.board[keep_rc]
                if keeper.star < st_val:
                    keeper.star = st_val
                # Collapse up to 2 lower-star duplicates across BOTH extra board copies (board_locs[1:]) & bench_locs
                merged_items: List[str] = list(keeper.items)
                candidates: List[Tuple[str, Any, int]] = []
                for b_rc in board_locs[1:]:
                    if self.board[b_rc].star < st_val:
                        candidates.append(("board", b_rc, self.board[b_rc].star))
                for bi in bench_locs:
                    if self.bench[bi].star < st_val:
                        candidates.append(("bench", bi, self.bench[bi].star))
                candidates.sort(key=lambda t: (t[2], 1 if t[0] == "board" else 0), reverse=True)
                for z_loc, loc_id, _st in candidates[:2]:
                    if z_loc == "board":
                        u_cons = self.board[loc_id]
                        merged_items.extend(u_cons.items)
                        del self.board[loc_id]
                        self._unit_star_mutated_ts.pop(loc_id, None)
                        self._unit_item_mutated_ts.pop(loc_id, None)
                        self._local_deployed_hexes.discard(loc_id)
                        if u_cons.key:
                            self._clear_last_known_hex(u_cons.key, only_if_rc=loc_id)
                    else:
                        merged_items.extend(self.bench[loc_id].items)
                        del self.bench[loc_id]
                        self._unknown_bench_created_ts.pop(loc_id, None)
                        self._pending_bench_unknowns.pop(loc_id, None)
                        self._recently_dropped_bench.pop(loc_id, None)
                keeper.items = merged_items[:3]
                if keeper.identity_verified:
                    self._set_last_known_hex(ck, keep_rc, keeper.star, ts=now_ts)
                self._unit_star_mutated_ts[keep_rc] = now_ts
                self._unit_item_mutated_ts[keep_rc] = now_ts
                self._record_local_star_floor(ck, keeper.star, ts=now_ts)
                self._recount_equipped()
                self._touch_domain("board", "bench")
            elif bench_locs:
                keep_b = bench_locs[0]
                keeper = self.bench[keep_b]
                if keeper.star < st_val:
                    keeper.star = st_val
                merged_items = list(keeper.items)
                for bi in [i for i in bench_locs[1:] if self.bench[i].star < st_val][:2]:
                    merged_items.extend(self.bench[bi].items)
                    del self.bench[bi]
                    self._unknown_bench_created_ts.pop(bi, None)
                    self._pending_bench_unknowns.pop(bi, None)
                    self._recently_dropped_bench.pop(bi, None)
                keeper.items = merged_items[:3]
                self._unknown_bench_created_ts.pop(keep_b, None)
                self._pending_bench_unknowns.pop(keep_b, None)
                self._recently_dropped_bench.pop(keep_b, None)
                self._record_local_star_floor(ck, keeper.star, ts=now_ts)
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
                    self._unknown_bench_created_ts.pop(dst_b, None)
                    self._pending_bench_unknowns.pop(dst_b, None)
                    self._recently_dropped_bench.pop(dst_b, None)
                    self._record_local_star_floor(ck, st_val, ts=now_ts)
                    self._touch_domain("bench")

    def remove_bench_unit(self, slot: int) -> Optional[TrackedUnit]:
        """Thread-safely remove a sold/displaced bench unit and recount equipped items."""
        with self._lock:
            s_idx = int(slot)
            u = self.bench.pop(s_idx, None)
            self._unknown_bench_created_ts.pop(s_idx, None)
            self._pending_bench_unknowns.pop(s_idx, None)
            self._recently_dropped_bench.pop(s_idx, None)
            if u is not None:
                if u.key:
                    self._prune_star_floor_if_gone(u.key)
                self._recount_equipped()
            self._touch_domain("bench")
            return u

    def remove_board_unit(self, rc: Tuple[int, int]) -> Optional[TrackedUnit]:
        """Thread-safely remove a sold/displaced board unit and recount equipped items."""
        with self._lock:
            key = (int(rc[0]), int(rc[1]))
            u = self.board.pop(key, None)
            self._unit_item_mutated_ts.pop(key, None)
            self._unit_star_mutated_ts.pop(key, None)
            self._local_deployed_hexes.discard(key)
            if u is not None:
                if u.key:
                    self._clear_last_known_hex(u.key, only_if_rc=key)
                    self._prune_star_floor_if_gone(u.key)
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
                            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                                self._unit_item_mutated_ts[(int(loc[0]), int(loc[1]))] = time.time()
                            self._recount_equipped()
                            self._touch_domain("board" if zone == "board" else "bench")
                            return True

            if len(target.items) >= 3:
                return False
            target.items.append(ik)
            if zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
                self._unit_item_mutated_ts[(int(loc[0]), int(loc[1]))] = time.time()
            self._recount_equipped()
            self._touch_domain("board" if zone == "board" else "bench")
            return True

    def mirror_board_state(
        self,
        pairs: Optional[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
    ) -> None:
        """Flip tracked board unit coordinates horizontally, or swap only exact completed (src, dst) pairs."""
        with self._lock:
            if pairs is None:
                self.board = {(r, 6 - c): u for (r, c), u in self.board.items()}
                self._last_known_hex_by_key = {
                    k: (r, 6 - c) for k, (r, c) in self._last_known_hex_by_key.items()
                }
                self._unit_item_mutated_ts = {
                    (r, 6 - c): ts for (r, c), ts in self._unit_item_mutated_ts.items()
                }
                self._unit_star_mutated_ts = {
                    (r, 6 - c): ts for (r, c), ts in self._unit_star_mutated_ts.items()
                }
                self.dummy_hexes = {(r, 6 - c) for (r, c) in self.dummy_hexes}
                self._local_deployed_hexes = {(r, 6 - c) for (r, c) in self._local_deployed_hexes}
                self._touch_domain("board")
                return
            if not pairs:
                return
            changed = False
            for src_raw, dst_raw in pairs:
                src = (int(src_raw[0]), int(src_raw[1]))
                dst = (int(dst_raw[0]), int(dst_raw[1]))
                if src == dst:
                    continue
                u_src = self.board.pop(src, None)
                u_dst = self.board.pop(dst, None)
                src_dep = src in self._local_deployed_hexes
                dst_dep = dst in self._local_deployed_hexes
                self._local_deployed_hexes.discard(src)
                self._local_deployed_hexes.discard(dst)
                src_item_ts = self._unit_item_mutated_ts.pop(src, None)
                dst_item_ts = self._unit_item_mutated_ts.pop(dst, None)
                src_star_ts = self._unit_star_mutated_ts.pop(src, None)
                dst_star_ts = self._unit_star_mutated_ts.pop(dst, None)
                if u_src is not None:
                    if u_src.key:
                        self._clear_last_known_hex(u_src.key, only_if_rc=src)
                    self.board[dst] = u_src
                    self.dummy_hexes.discard(dst)
                    if src_dep:
                        self._local_deployed_hexes.add(dst)
                    if u_src.key and u_src.key != "unknown" and u_src.identity_verified is True:
                        self._set_last_known_hex(u_src.key, dst, u_src.star)
                    changed = True
                if u_dst is not None:
                    if u_dst.key:
                        self._clear_last_known_hex(u_dst.key, only_if_rc=dst)
                    self.board[src] = u_dst
                    self.dummy_hexes.discard(src)
                    if dst_dep:
                        self._local_deployed_hexes.add(src)
                    if u_dst.key and u_dst.key != "unknown" and u_dst.identity_verified is True:
                        self._set_last_known_hex(u_dst.key, src, u_dst.star)
                    changed = True
                if src_item_ts is not None:
                    self._unit_item_mutated_ts[dst] = src_item_ts
                if dst_item_ts is not None:
                    self._unit_item_mutated_ts[src] = dst_item_ts
                if src_star_ts is not None:
                    self._unit_star_mutated_ts[dst] = src_star_ts
                if dst_star_ts is not None:
                    self._unit_star_mutated_ts[src] = dst_star_ts
            if changed:
                self._touch_domain("board")

    def _check_star_merge_detail(self, ck: str, *, bench_only: bool = False) -> Tuple[bool, bool]:
        """Automatically merge 3 identical-star units (1★->2★->3★) prioritizing board (or bench-only during combat); returns (merged_any, merged_board)."""
        merged_any = False
        merged_board = False
        for star in (1, 2):
            board_locs = [] if bench_only else [rc for rc, u in self.board.items() if u.key == ck and u.star == star]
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
                    self._unknown_bench_created_ts.pop(bi, None)
                    self._pending_bench_unknowns.pop(bi, None)
                    self._recently_dropped_bench.pop(bi, None)
                    removed += 1
                while removed < 3 and board_locs:
                    rc = board_locs.pop(0)
                    u_rem_m = self.board[rc]
                    all_items.extend(u_rem_m.items)
                    del self.board[rc]
                    self._unit_star_mutated_ts.pop(rc, None)
                    self._unit_item_mutated_ts.pop(rc, None)
                    self._local_deployed_hexes.discard(rc)
                    if u_rem_m.key:
                        self._clear_last_known_hex(u_rem_m.key, only_if_rc=rc)
                    merged_board = True
                    removed += 1

                now_ts = time.time()
                if keeper_loc[0] == "board":
                    keep_rc = keeper_loc[1]
                    u = self.board[keep_rc]
                    self._unit_star_mutated_ts[keep_rc] = now_ts
                    self._unit_item_mutated_ts[keep_rc] = now_ts
                    merged_board = True
                else:
                    keep_bi = keeper_loc[1]
                    u = self.bench[keep_bi]
                    self._recently_dropped_bench.pop(keep_bi, None)
                u.star = star + 1
                u.items = all_items[:3]
                self._record_local_star_floor(ck, u.star, ts=now_ts)
                if keeper_loc[0] == "board" and u.identity_verified:
                    self._set_last_known_hex(ck, keeper_loc[1], u.star, ts=now_ts)
                merged_any = True
                board_locs = [] if bench_only else [rc for rc, unit in self.board.items() if unit.key == ck and unit.star == star]
                bench_locs = sorted(
                    (idx for idx, unit in self.bench.items() if unit.key == ck and unit.star == star),
                    key=lambda idx: (1 if idx < 0 else 0, idx),
                )
                total = len(board_locs) + len(bench_locs)
        return merged_any, merged_board

    def _reconcile_deferred_star_merges(self) -> Tuple[bool, bool]:
        """Sweep all champion keys on bench and apply full board+bench star merges deferred during combat."""
        merged_any_all = False
        merged_board_all = False
        bench_keys = list(
            dict.fromkeys(
                u.key for u in self.bench.values()
                if u.key and u.key != "unknown"
            )
        )
        for ck in bench_keys:
            m_any, m_board = self._check_star_merge_detail(ck, bench_only=False)
            if m_any:
                merged_any_all = True
            if m_board:
                merged_board_all = True
        if merged_any_all:
            self._recount_equipped()
            if merged_board_all:
                self._touch_domain("bench", "board")
            else:
                self._touch_domain("bench")
        return merged_any_all, merged_board_all

    def _check_star_merge(self, ck: str, *, bench_only: bool = False) -> bool:
        """Automatically merge 3 identical-star units (1★->2★->3★) prioritizing units on board (or bench-only during combat)."""
        merged_any, _ = self._check_star_merge_detail(ck, bench_only=bench_only)
        return merged_any

    def record_buy(self, champ_key: str) -> Optional[int]:
        """Record a champion purchase into the first empty bench slot (reclaiming 'unknown' ONLY when 9/9 full, or sentinel merging) and run star-merge."""
        ck = normalize_champ_key(champ_key)
        if not ck:
            return None
        with self._lock:
            bench_only = bool(self.in_combat)
            first_empty = next((i for i in range(9) if i not in self.bench), None)
            if first_empty is not None:
                slot: Optional[int] = first_empty
            else:
                # Only reclaim an 'unknown' bench slot when all 9 slots (0..8) are occupied (first_empty is None)!
                slot = next(
                    (
                        i for i in range(9)
                        if i in self.bench
                        and self.bench[i].key == "unknown"
                    ),
                    None,
                )
            if slot is not None:
                self.bench[slot] = TrackedUnit(key=ck, star=1)
                self._unknown_bench_created_ts.pop(slot, None)
                self._pending_bench_unknowns.pop(slot, None)
                self._recently_dropped_bench.pop(slot, None)
                _, merged_board = self._check_star_merge_detail(ck, bench_only=bench_only)
                self._recount_equipped()
                if merged_board:
                    self._touch_domain("bench", "board")
                else:
                    self._touch_domain("bench")
                return slot
            # Bench 9/9 full: allow legal 3-copy merge via temporary sentinel slot (-1) (bench-only during combat!)
            c1_board = 0 if bench_only else sum(1 for u in self.board.values() if u.key == ck and u.star == 1)
            c1_bench = sum(1 for u in self.bench.values() if u.key == ck and u.star == 1)
            if c1_board + c1_bench >= 2:
                self.bench[-1] = TrackedUnit(key=ck, star=1)
                merged, merged_board = self._check_star_merge_detail(ck, bench_only=bench_only)
                if -1 in self.bench:
                    sentinel_u = self.bench.pop(-1)
                    if merged:
                        free = next((i for i in range(9) if i not in self.bench), None)
                        if free is not None:
                            self.bench[free] = sentinel_u
                            self._recently_dropped_bench.pop(free, None)
                self._recount_equipped()
                if merged_board:
                    self._touch_domain("bench", "board")
                else:
                    self._touch_domain("bench")
                return -1 if merged else None
            return None

    def set_board_unit(self, row: int, col: int, champ_key: str, star: int = 1, items: Optional[List[str]] = None) -> None:
        ck = normalize_champ_key(champ_key)
        with self._lock:
            rc_key = (int(row), int(col))
            prev_u = self.board.get(rc_key)
            if prev_u is not None and prev_u.key:
                self._clear_last_known_hex(prev_u.key, only_if_rc=rc_key)
            norm_items = [normalize_item_key(x) for x in (items or []) if normalize_item_key(x)]
            verified = bool(ck and ck != "unknown")
            self.dummy_hexes.discard(rc_key)
            self._local_deployed_hexes.add(rc_key)
            self.board[rc_key] = TrackedUnit(
                key=ck,
                star=star,
                items=norm_items,
                identity_verified=verified,
            )
            self._unit_item_mutated_ts.pop(rc_key, None)
            self._unit_star_mutated_ts.pop(rc_key, None)
            if verified:
                self._set_last_known_hex(ck, rc_key, star)
            self._recount_equipped()
            self._touch_domain("board")

    def set_bench_unit(
        self,
        slot: Optional[int] = None,
        champ_key: str = "",
        star: int = 1,
        items: Optional[List[str]] = None,
        *,
        slot_idx: Optional[int] = None,
    ) -> None:
        ck = normalize_champ_key(champ_key)
        raw_slot = slot_idx if slot is None else slot
        if raw_slot is None:
            return
        s_idx = int(raw_slot)
        with self._lock:
            if 0 <= s_idx < 9:
                prev_b = self.bench.get(s_idx)
                if items is None and prev_b is not None and prev_b.key in ("unknown", ck) and prev_b.items:
                    norm_items = [normalize_item_key(x) for x in prev_b.items if normalize_item_key(x)]
                else:
                    norm_items = [normalize_item_key(x) for x in (items or []) if normalize_item_key(x)]
                verified = bool(ck and ck != "unknown")
                self.bench[s_idx] = TrackedUnit(
                    key=ck,
                    star=max(1, int(star or 1)),
                    items=norm_items,
                    missing_ticks=0,
                    identity_verified=verified,
                )
                self._pending_bench_unknowns.pop(s_idx, None)
                self._recently_dropped_bench.pop(s_idx, None)
                if ck == "unknown":
                    self._unknown_bench_created_ts[s_idx] = time.time()
                else:
                    self._unknown_bench_created_ts.pop(s_idx, None)
                self._recount_equipped()
                self._touch_domain("bench")

    def move_unit(self, src: Tuple[str, Any], dst: Tuple[str, Any]) -> None:
        """Record drag/swap between ('bench', idx) and ('board', (r, c))."""
        with self._lock:
            now_ts = time.time()
            src_rc_key: Optional[Tuple[int, int]] = (
                (int(src[1][0]), int(src[1][1]))
                if src[0] == "board" and isinstance(src[1], (list, tuple)) and len(src[1]) == 2
                else None
            )
            dst_rc_key: Optional[Tuple[int, int]] = (
                (int(dst[1][0]), int(dst[1][1]))
                if dst[0] == "board" and isinstance(dst[1], (list, tuple)) and len(dst[1]) == 2
                else None
            )
            src_item_ts = self._unit_item_mutated_ts.pop(src_rc_key, 0.0) if src_rc_key is not None else 0.0
            src_star_ts = self._unit_star_mutated_ts.pop(src_rc_key, 0.0) if src_rc_key is not None else 0.0
            dst_item_ts = self._unit_item_mutated_ts.pop(dst_rc_key, 0.0) if dst_rc_key is not None else 0.0
            dst_star_ts = self._unit_star_mutated_ts.pop(dst_rc_key, 0.0) if dst_rc_key is not None else 0.0
            src_was_dep = (src_rc_key in self._local_deployed_hexes) if src_rc_key is not None else False
            dst_was_dep = (dst_rc_key in self._local_deployed_hexes) if dst_rc_key is not None else False
            if src_rc_key is not None:
                self._local_deployed_hexes.discard(src_rc_key)
            if dst_rc_key is not None:
                self._local_deployed_hexes.discard(dst_rc_key)
            if src[0] == "bench":
                s_bi = int(src[1])
                self._unknown_bench_created_ts.pop(s_bi, None)
                self._pending_bench_unknowns.pop(s_bi, None)
                self._recently_dropped_bench.pop(s_bi, None)
            if dst[0] == "bench":
                d_bi = int(dst[1])
                self._unknown_bench_created_ts.pop(d_bi, None)
                self._pending_bench_unknowns.pop(d_bi, None)
                self._recently_dropped_bench.pop(d_bi, None)

            src_map = self.bench if src[0] == "bench" else self.board
            dst_map = self.bench if dst[0] == "bench" else self.board
            u_src = src_map.pop(src[1], None)
            u_dst = dst_map.pop(dst[1], None)
            # Clean up old board hex anchors before recording new verified destinations
            if u_src is not None and src[0] == "board" and src_rc_key is not None:
                if u_src.key:
                    self._clear_last_known_hex(u_src.key, only_if_rc=src_rc_key)
            if u_dst is not None and dst[0] == "board" and dst_rc_key is not None:
                if u_dst.key:
                    self._clear_last_known_hex(u_dst.key, only_if_rc=dst_rc_key)

            # NEVER launder identity_verified=False into True on board<->board swaps or bench->board deploys!
            if u_src is not None:
                if dst[0] == "board" and dst_rc_key is not None:
                    self.dummy_hexes.discard(dst_rc_key)
                    if src[0] == "bench" or src_was_dep:
                        self._local_deployed_hexes.add(dst_rc_key)
                    if u_src.key and u_src.key != "unknown" and u_src.identity_verified is True:
                        self._set_last_known_hex(u_src.key, dst_rc_key, u_src.star, ts=now_ts)
                    if src[0] == "board":
                        if src_item_ts > 0.0:
                            self._unit_item_mutated_ts[dst_rc_key] = src_item_ts
                        if src_star_ts > 0.0:
                            self._unit_star_mutated_ts[dst_rc_key] = src_star_ts
                    else:
                        if u_src.items:
                            self._unit_item_mutated_ts[dst_rc_key] = now_ts
                        if u_src.star >= 2:
                            self._unit_star_mutated_ts[dst_rc_key] = now_ts
                dst_map[dst[1]] = u_src
            if u_dst is not None:
                if src[0] == "board" and src_rc_key is not None:
                    self.dummy_hexes.discard(src_rc_key)
                    if dst[0] == "bench" or dst_was_dep:
                        self._local_deployed_hexes.add(src_rc_key)
                    if u_dst.key and u_dst.key != "unknown" and u_dst.identity_verified is True:
                        self._set_last_known_hex(u_dst.key, src_rc_key, u_dst.star, ts=now_ts)
                    if dst[0] == "board":
                        if dst_item_ts > 0.0:
                            self._unit_item_mutated_ts[src_rc_key] = dst_item_ts
                        if dst_star_ts > 0.0:
                            self._unit_star_mutated_ts[src_rc_key] = dst_star_ts
                    else:
                        if u_dst.items:
                            self._unit_item_mutated_ts[src_rc_key] = now_ts
                        if u_dst.star >= 2:
                            self._unit_star_mutated_ts[src_rc_key] = now_ts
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
                self._unit_item_mutated_ts[(int(loc[0]), int(loc[1]))] = time.time()
            self._recount_equipped()
            self._touch_domain("board" if zone == "board" else "bench")
            return removed_items

    def return_items_to_bench(self, item_keys: List[str]) -> None:
        """Append stripped/sold item keys into free physical item_bench slots (0..9) preferring right/bottom append and decrement equipped_counts cleanly."""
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
                free_s: Optional[int] = None
                if used_slots:
                    cand_append = max(used_slots) + 1
                    if 0 <= cand_append < 10 and cand_append not in used_slots:
                        free_s = cand_append
                if free_s is None:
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
        """During planning phase, clear tracked board units absent for consecutive vision ticks (3 ticks if count drops/empty)."""
        with self._lock:
            if self.in_combat or self._is_stale("board", capture_ts):
                return
            vis = {(int(r), int(c)) for r, c in visible_hexes}
            # Require 3 missing ticks when vision reports fewer units than tracked (guards 1-2 tick HP-bar overlap / post-drag)
            # or when vision suddenly reports 0 units (guards post-combat return animation!)
            req_ticks = 3 if ((not vis and len(self.board) >= 2) or len(vis) < len(self.board)) else 2
            to_remove = []
            for rc, unit in self.board.items():
                if rc in vis:
                    unit.missing_ticks = 0
                else:
                    unit.missing_ticks += 1
                    if unit.missing_ticks >= req_ticks:
                        to_remove.append(rc)
            for rc in to_remove:
                self.board.pop(rc, None)
                self._unit_item_mutated_ts.pop(rc, None)
                self._unit_star_mutated_ts.pop(rc, None)
                self._local_deployed_hexes.discard(rc)
                # Keep _last_known_hex_by_key across brief 3-frame HP-bar flicker (~45s retention window)
                # so post-combat / star-up animations re-verify cleanly on the very next frame!
            if to_remove:
                self._recount_equipped()

    def reconcile_vision_bench(self, occupied_bench_slots: List[int], capture_ts: Optional[float] = None) -> None:
        """Sync bench slots from green HP bars while protecting known bench units against temporary occlusion (8/4 ticks + 6.0s recovery)."""
        with self._lock:
            if self.in_combat or self._is_stale("bench", capture_ts):
                return
            now_bench = time.time()
            # Prune expired _recently_dropped_bench entries (> 6.0s)
            for d_idx in [
                idx_d for idx_d, (_u_d, ts_d) in self._recently_dropped_bench.items()
                if (now_bench - ts_d) > 6.0
            ]:
                self._recently_dropped_bench.pop(d_idx, None)

            norm_slots = [int(i) for i in occupied_bench_slots if 0 <= int(i) < 9]
            vis_bench = set(norm_slots)
            prev_bench_keys = set(self.bench.keys())
            # Reset pending unknown counters for slots no longer visible or already tracked
            for k_p in list(self._pending_bench_unknowns.keys()):
                if k_p not in vis_bench or k_p in self.bench:
                    del self._pending_bench_unknowns[k_p]

            # Detect pure 1-for-1 slot shift onto a brand-new untracked slot vs partial/total bench occlusion!
            new_shift_slots = [
                idx for idx in norm_slots
                if idx not in prev_bench_keys and idx not in self._recently_dropped_bench
            ]
            is_pure_shift = bool(vis_bench and len(vis_bench) >= len(self.bench) and new_shift_slots)
            if not vis_bench and len(self.bench) >= 1:
                req_bench_ticks = 8
            elif is_pure_shift:
                req_bench_ticks = 2
            else:
                req_bench_ticks = 4

            missing_known: List[Tuple[int, TrackedUnit]] = []
            to_drop: List[int] = []
            for idx in list(self.bench.keys()):
                u_cur = self.bench[idx]
                if idx in vis_bench:
                    u_cur.missing_ticks = 0
                else:
                    u_cur.missing_ticks += 1
                    req_for_u = 1 if u_cur.key == "unknown" else req_bench_ticks
                    if u_cur.missing_ticks >= req_for_u:
                        if u_cur.key and u_cur.key != "unknown":
                            missing_known.append((idx, u_cur))
                        to_drop.append(idx)
            for idx in to_drop:
                del self.bench[idx]
                self._unknown_bench_created_ts.pop(idx, None)
                self._pending_bench_unknowns.pop(idx, None)
            if to_drop:
                self._recount_equipped()

            # Re-map displaced known units ONLY onto brand-new non-recovered slots; cache unmapped occlusion drops for 6.0s!
            remap_slots = list(dict.fromkeys(
                idx for idx in norm_slots
                if idx not in prev_bench_keys and idx not in self._recently_dropped_bench
            ))
            remapped_any = False
            for old_idx, u_m in missing_known:
                if remap_slots:
                    best_new = min(remap_slots, key=lambda ni: abs(ni - old_idx))
                    remap_slots.remove(best_new)
                    u_m.missing_ticks = 0
                    self.bench[best_new] = u_m
                    self._pending_bench_unknowns.pop(best_new, None)
                    self._unknown_bench_created_ts.pop(best_new, None)
                    self._recently_dropped_bench.pop(best_new, None)
                    self._recently_dropped_bench.pop(old_idx, None)
                    remapped_any = True
                else:
                    # Dropped solely due to missing_ticks occlusion -> cache for 6.0s same-slot restoration!
                    self._recently_dropped_bench[old_idx] = (u_m, now_bench)
            if remapped_any:
                self._recount_equipped()

            # Prune stale orphan 'unknown' bench units (>10.0s old) whenever tracked bench exceeds visible bars
            pruned_unknown_slots: set[int] = set()
            if len(self.bench) > len(vis_bench):
                excess_b = len(self.bench) - len(vis_bench)
                stale_unknowns = sorted(
                    (
                        (self._unknown_bench_created_ts.get(idx, 0.0), idx)
                        for idx, u_b in self.bench.items()
                        if u_b.key == "unknown"
                        and (now_bench - self._unknown_bench_created_ts.get(idx, 0.0)) > 10.0
                    ),
                    key=lambda t: t[0],
                )
                for _ts_u, idx_u in stale_unknowns[:excess_b]:
                    del self.bench[idx_u]
                    self._unknown_bench_created_ts.pop(idx_u, None)
                    self._pending_bench_unknowns.pop(idx_u, None)
                    pruned_unknown_slots.add(idx_u)
                if pruned_unknown_slots:
                    self._recount_equipped()

            # Restore recently-dropped known bench units reappearing at the exact same idx within 6.0s;
            # otherwise require 4 consecutive frames before creating a new 'unknown' bench unit on passive ticks.
            restored_any = False
            has_missing_tracked = any(u.missing_ticks > 0 for u in self.bench.values())
            for idx in norm_slots:
                if idx not in self.bench and idx not in pruned_unknown_slots:
                    rec_drop = self._recently_dropped_bench.get(idx)
                    if rec_drop is not None and (now_bench - rec_drop[1]) <= 6.0:
                        self._recently_dropped_bench.pop(idx, None)
                        u_rest = rec_drop[0]
                        u_rest.missing_ticks = 0
                        self.bench[idx] = u_rest
                        self._pending_bench_unknowns.pop(idx, None)
                        self._unknown_bench_created_ts.pop(idx, None)
                        restored_any = True
                        continue
                    if capture_ts is None and not has_missing_tracked:
                        self.bench[idx] = TrackedUnit(key="unknown", star=1, items=[], identity_verified=False)
                        self._unknown_bench_created_ts[idx] = now_bench
                        self._pending_bench_unknowns.pop(idx, None)
                    else:
                        cnt_u = self._pending_bench_unknowns.get(idx, 0) + 1
                        if cnt_u >= 4:
                            self.bench[idx] = TrackedUnit(key="unknown", star=1, items=[], identity_verified=False)
                            self._unknown_bench_created_ts[idx] = now_bench
                            self._pending_bench_unknowns.pop(idx, None)
                        else:
                            self._pending_bench_unknowns[idx] = cnt_u
                else:
                    self._pending_bench_unknowns.pop(idx, None)
            if restored_any:
                self._recount_equipped()
            self._touch_domain("bench", ts=capture_ts)

    def sync_live_board_and_bench(
        self,
        occupied_hexes: List[Tuple[int, int]],
        eog_units: List[Dict[str, Any]],
        occupied_bench_slots: List[int],
        champ_roles: Optional[Dict[str, str]] = None,
        capture_ts: Optional[float] = None,
        eog_version: Optional[float] = None,
        hex_item_counts: Optional[Dict[Tuple[int, int], int]] = None,
        frontline_keys: Optional[set[str]] = None,
        eog_mtime: Optional[float] = None,
        raw_green_bar_count: Optional[int] = None,
    ) -> None:
        """Reconcile live vision HP-bar hexes/bench slots with TFTEoGStats.json boardPieces so FSM Planner sees real units."""
        with self._lock:
            if self.in_combat:
                return
            roles = champ_roles or {}
            norm_frontline: Optional[set[str]] = None
            if frontline_keys is not None:
                norm_frontline = set(frontline_keys) | {normalize_champ_key(k) for k in frontline_keys}

            # 1) Sync Bench slots from bench_scan_rect green HP bars (preserve identities across occlusion & shifts!)
            if not self._is_stale("bench", capture_ts):
                self.reconcile_vision_bench(occupied_bench_slots, capture_ts=capture_ts)

            # 2) Sync Board hexes from board_scan_rect green HP bars + TFTEoGStats.json units (guarded by board freshness)
            if not self._is_stale("board", capture_ts):
                vis_occ_set: Set[Tuple[int, int]] = {(int(r), int(c)) for r, c in occupied_hexes}
                eog_advanced = (eog_version is None) or (float(eog_version) != self._last_eog_version)
                if eog_version is not None and float(eog_version) != self._last_eog_version:
                    self._last_eog_version = float(eog_version)
                    if eog_mtime is None:
                        self._unit_item_mutated_ts.clear()

                # Prune stale _last_known_hex_by_key anchors older than 45s (retains recent anchors across combat/flicker)
                now_anchor_ts = time.time()
                for k_anc in list(self._last_known_hex_by_key.keys()):
                    anc_ts = self._last_known_hex_ts_by_key.get(k_anc, 0.0)
                    if anc_ts > 0.0 and (now_anchor_ts - anc_ts) > 45.0:
                        self._clear_last_known_hex(k_anc)

                # Record last known hex for existing verified board units before vision reconciliation
                for rc, u in self.board.items():
                    if u.key and u.key != "unknown" and u.identity_verified:
                        self._set_last_known_hex(u.key, rc, u.star, ts=now_anchor_ts)

                # Skip dropping tracked units when raw green bars + EoG confirm full board despite hex bar collision
                skip_board_drop = bool(
                    raw_green_bar_count is not None
                    and len(self.board) > 0
                    and int(raw_green_bar_count) >= len(self.board)
                    and len(eog_units) >= len(self.board)
                    and len(vis_occ_set) < int(raw_green_bar_count)
                )
                if skip_board_drop:
                    for rc_b, u_b in self.board.items():
                        if rc_b in vis_occ_set:
                            u_b.missing_ticks = 0
                else:
                    # ALWAYS reconcile board even when occupied_hexes is empty so ghost units clear!
                    self.reconcile_vision_board(list(vis_occ_set), capture_ts=capture_ts)
                    if vis_occ_set:
                        self.dummy_hexes = {rc_d for rc_d in self.dummy_hexes if rc_d in vis_occ_set}

                for rc, u in self.board.items():
                    if u.key and u.key != "unknown" and u.identity_verified:
                        self._set_last_known_hex(u.key, rc, u.star, ts=now_anchor_ts)

                if vis_occ_set:
                    seen_occ: set[Tuple[int, int]] = set()
                    unmapped_hexes: List[Tuple[int, int]] = []
                    for raw_rc in occupied_hexes:
                        rc_t = (int(raw_rc[0]), int(raw_rc[1]))
                        if rc_t not in self.board and rc_t not in seen_occ:
                            seen_occ.add(rc_t)
                            unmapped_hexes.append(rc_t)

                    eog_ts = (
                        float(eog_mtime)
                        if eog_mtime is not None
                        else (float(capture_ts) if (eog_advanced and capture_ts is not None) else 0.0)
                    )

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

                    # Enforce _local_star_floor_by_key when TFTEoGStats.json is older than mid-planning star merge (eog_ts <= merge_ts + 2.5);
                    # prune expired floors once a post-combat EoG update (eog_ts > merge_ts + 2.5) arrives!
                    for fl_k in list(self._local_star_floor_by_key.keys()):
                        fl_star, merge_ts = self._local_star_floor_by_key[fl_k]
                        if eog_ts > merge_ts + 2.5:
                            self._local_star_floor_by_key.pop(fl_k, None)
                            continue
                        ek_list_fl = eog_by_key.get(fl_k)
                        if not ek_list_fl:
                            continue
                        on_board_ge = any(u.key == fl_k and u.star >= fl_star for u in self.board.values())
                        on_bench_ge = any(u.key == fl_k and u.star >= fl_star for u in self.bench.values())
                        if on_board_ge or not on_bench_ge:
                            orig_top_star = int(ek_list_fl[0]["star"])
                            if orig_top_star < fl_star:
                                ek_list_fl[0]["star"] = fl_star
                                # Collapse up to 2 stale lower-star EoG entries absorbed by the mid-planning star merge
                                actual_board_cnt = sum(1 for u in self.board.values() if u.key == fl_k)
                                target_keep_cnt = max(1, actual_board_cnt)
                                removed_abs = 0
                                idx_rem = len(ek_list_fl) - 1
                                while len(ek_list_fl) > target_keep_cnt and removed_abs < 2 and idx_rem >= 1:
                                    if int(ek_list_fl[idx_rem]["star"]) < fl_star:
                                        ek_list_fl.pop(idx_rem)
                                        removed_abs += 1
                                    idx_rem -= 1

                    eog_total_by_key: Dict[str, int] = {ek: len(lst) for ek, lst in eog_by_key.items()}
                    eog_total_count: int = sum(eog_total_by_key.values())

                    # Refresh star & normalized items of ALREADY-VERIFIED tracked board units ONLY
                    tracked_by_key: Dict[str, List[Tuple[int, int]]] = {}
                    for rc, u in self.board.items():
                        if u.key and u.key != "unknown" and u.identity_verified is True:
                            tracked_by_key.setdefault(u.key, []).append(rc)

                    has_fresh_eog = bool(eog_units) and (eog_ts > self._last_local_board_mutation_ts + 0.5) and (
                        eog_advanced or eog_mtime is not None
                    )
                    if has_fresh_eog:
                        self._local_deployed_hexes.clear()

                    assigned_by_key: Dict[str, int] = {}
                    verified_matched_hexes: set[Tuple[int, int]] = set()
                    for uk, rcs in tracked_by_key.items():
                        rcs.sort(key=lambda r_c: (self.board[r_c].star, len(self.board[r_c].items)), reverse=True)
                        eog_list = eog_by_key.get(uk)
                        fl_entry = self._local_star_floor_by_key.get(uk)
                        active_fl_star = (
                            fl_entry[0]
                            if (fl_entry is not None and eog_ts <= fl_entry[1] + 2.5)
                            else 0
                        )
                        for idx_rc, rc in enumerate(rcs):
                            if eog_list:
                                matched_eu = eog_list.pop(0)
                                assigned_by_key[uk] = assigned_by_key.get(uk, 0) + 1
                                verified_matched_hexes.add(rc)
                                self.dummy_hexes.discard(rc)
                                eu_star = int(matched_eu["star"])
                                if idx_rc == 0 and active_fl_star >= 2:
                                    on_board_ge_u = any(u.key == uk and u.star >= active_fl_star for u in self.board.values())
                                    on_bench_ge_u = any(u.key == uk and u.star >= active_fl_star for u in self.bench.values())
                                    if on_board_ge_u or not on_bench_ge_u:
                                        eu_star = max(eu_star, active_fl_star)
                                star_mut_ts = self._unit_star_mutated_ts.get(rc, 0.0)
                                if eu_star >= self.board[rc].star or eog_ts > star_mut_ts + 2.5:
                                    self.board[rc].star = eu_star
                                    if eog_ts > star_mut_ts + 2.5:
                                        self._unit_star_mutated_ts.pop(rc, None)
                                # Never clobber mid-round removed/equipped items with stale TFTEoGStats.json!
                                item_mut_ts = self._unit_item_mutated_ts.get(rc, 0.0)
                                if (eog_mtime is not None and eog_ts > item_mut_ts) or (
                                    eog_mtime is None and (eog_advanced or rc not in self._unit_item_mutated_ts)
                                ):
                                    self.board[rc].items = list(matched_eu["items"])
                                    if eog_mtime is not None and eog_ts > item_mut_ts:
                                        self._unit_item_mutated_ts.pop(rc, None)
                                self._set_last_known_hex(uk, rc, self.board[rc].star, ts=now_anchor_ts)
                            elif has_fresh_eog:
                                # Fresh EoG has ZERO remaining copies of uk -> demote so its hex re-solves cleanly
                                # (retain _last_known_hex_by_key for ~45s so temporary single-tick EoG mismatch recovers!)
                                self.board[rc].identity_verified = False

                    rem_eog: List[Dict[str, Any]] = []
                    for ek_list in eog_by_key.values():
                        rem_eog.extend(ek_list)

                    def _is_front(ek: str, eu_items: Optional[List[str]] = None) -> bool:
                        role_val = str(roles.get(ek, "") or "").lower()
                        if eu_items and role_val != "tank":
                            for raw_it in eu_items:
                                nk_it = normalize_item_key(str(raw_it))
                                base_it = nk_it[:-7] if (nk_it.endswith("radiant") and len(nk_it) > 7) else nk_it
                                if nk_it in RANGE_EXTENDER_ITEMS or base_it in RANGE_EXTENDER_ITEMS:
                                    return False
                        if norm_frontline is not None:
                            return ek in norm_frontline
                        return (role_val or "ad") in ("tank", "bruiser")

                    def _score_pair(rc: Tuple[int, int], eu: Dict[str, Any]) -> float:
                        score = 0.0
                        ek = eu["key"]
                        row = rc[0]
                        is_f = _is_front(ek, eu.get("items"))
                        is_row_match = (row <= 1 and is_f) or (row >= 2 and not is_f)
                        is_hard_illegal = (row == 0 and not is_f) or (row == 3 and is_f)
                        # Row-role STRICTLY DOMINATES visual item + star count (115-150 swing vs capped 84 swing)
                        if is_row_match:
                            score += 60.0
                        elif is_hard_illegal:
                            score -= 90.0
                        else:
                            score -= 55.0

                        if is_row_match and self._last_known_hex_by_key.get(ek) == rc:
                            score += 35.0

                        # Star-level match bonus strictly restricted to identity_verified=True units (#4A: zero U->V self-laundering!)
                        prev_u_sc = self.board.get(rc)
                        if (
                            prev_u_sc is not None
                            and prev_u_sc.identity_verified is True
                            and prev_u_sc.key
                            and prev_u_sc.key != "unknown"
                        ):
                            eu_st = int(eu["star"])
                            if prev_u_sc.star == eu_st and prev_u_sc.star >= 2:
                                score += 22.0
                            elif prev_u_sc.star >= 2 and eu_st == 1:
                                score -= 18.0

                        if hex_item_counts is not None and rc in hex_item_counts:
                            vis_cnt = int(hex_item_counts[rc])
                            eog_cnt = len(eu["items"])
                            # Thief's Gloves shows 3 icons under HP bar when equipped (tg + 2 temp items)
                            eog_cnt_eff = min(3, eog_cnt)
                            skip_item_pen = (
                                rc in self._unit_item_mutated_ts
                                and eog_ts <= self._unit_item_mutated_ts[rc]
                            )
                            if vis_cnt == eog_cnt_eff:
                                score += 24.0 if eog_cnt_eff >= 1 else 14.0
                            elif not skip_item_pen:
                                if (vis_cnt == 0 and eog_cnt_eff >= 1) or (vis_cnt >= 1 and eog_cnt_eff == 0):
                                    score -= 20.0
                                else:
                                    score -= 6.0 * abs(vis_cnt - eog_cnt_eff)
                        return score

                    # Unified global matching across VISIBLE unverified/unknown + unmapped board hexes (#4B: absent ghosts excluded!)
                    unverified_hexes = [
                        rc for rc, u in self.board.items()
                        if (u.key == "unknown" or not u.identity_verified) and rc in vis_occ_set
                    ]
                    need_hexes_initial: List[Tuple[int, int]] = list(unverified_hexes) + list(unmapped_hexes)
                    rem_eog_initial: List[Dict[str, Any]] = list(rem_eog)
                    unmapped_hex_set: set[Tuple[int, int]] = set(unmapped_hexes)

                    # Precompute singleton (band, star) & key multiplicities for safe post-combat disambiguation
                    eog_rem_key_counts: Dict[str, int] = {}
                    eog_rem_band_star_counts: Dict[Tuple[str, int], int] = {}
                    for eu_c in rem_eog_initial:
                        ek_c = eu_c["key"]
                        eog_rem_key_counts[ek_c] = eog_rem_key_counts.get(ek_c, 0) + 1
                        b_c = "front" if _is_front(ek_c, eu_c.get("items")) else "back"
                        st_c = int(eu_c["star"])
                        eog_rem_band_star_counts[(b_c, st_c)] = eog_rem_band_star_counts.get((b_c, st_c), 0) + 1

                    need_band_star_counts: Dict[Tuple[str, int], int] = {}
                    for rc_c in need_hexes_initial:
                        pu_c = self.board.get(rc_c)
                        if (
                            pu_c is not None
                            and pu_c.identity_verified is True
                            and pu_c.key
                            and pu_c.key != "unknown"
                        ):
                            b_rc = "front" if rc_c[0] <= 1 else "back"
                            need_band_star_counts[(b_rc, pu_c.star)] = need_band_star_counts.get((b_rc, pu_c.star), 0) + 1

                    score_matrix: Dict[Tuple[Tuple[int, int], int], float] = {}
                    for rc in need_hexes_initial:
                        for j, eu in enumerate(rem_eog_initial):
                            score_matrix[(rc, j)] = _score_pair(rc, eu)

                    # Exact maximum-weight bipartite assignment (prevents greedy early picks forcing front<->back inversion)
                    matched_pairs = _max_weight_bipartite_match(
                        len(need_hexes_initial),
                        len(rem_eog_initial),
                        lambda hi, ej: score_matrix[(need_hexes_initial[hi], ej)],
                    )

                    matched_hexes: set[Tuple[int, int]] = set()
                    assigned_in_hungarian_keys: set[str] = set()
                    is_one_to_one = (len(need_hexes_initial) == 1 and len(rem_eog_initial) == 1)

                    for hi, best_j in matched_pairs:
                        best_rc = need_hexes_initial[hi]
                        matched_hexes.add(best_rc)
                        self.dummy_hexes.discard(best_rc)
                        eu = rem_eog_initial[best_j]
                        best_sc = score_matrix[(best_rc, best_j)]
                        is_f_eu = _is_front(eu["key"], eu.get("items"))
                        is_row_match = (best_rc[0] <= 1 and is_f_eu) or (best_rc[0] >= 2 and not is_f_eu)

                        other_eu_scores = [
                            score_matrix[(best_rc, j2)]
                            for j2 in range(len(rem_eog_initial))
                            if j2 != best_j
                        ]
                        other_rc_scores = [
                            score_matrix[(rc2, best_j)]
                            for rc2 in need_hexes_initial
                            if rc2 != best_rc
                        ]
                        beats_second_eu = bool(other_eu_scores) and ((best_sc - max(other_eu_scores)) >= 18.0)
                        beats_second_rc = bool(other_rc_scores) and ((best_sc - max(other_rc_scores)) >= 18.0)
                        has_distinct_margin = (
                            (beats_second_eu and beats_second_rc)
                            or (beats_second_eu and not other_rc_scores and best_sc >= 20.0)
                            or (beats_second_rc and not other_eu_scores and best_sc >= 20.0)
                        )
                        prev_u = self.board.get(best_rc)
                        band_eu = "front" if is_f_eu else "back"
                        eu_star_int = int(eu["star"])
                        is_singleton_band_star = bool(
                            eu_star_int >= 2
                            and eog_rem_band_star_counts.get((band_eu, eu_star_int), 0) == 1
                            and prev_u is not None
                            and prev_u.identity_verified is True
                            and prev_u.key
                            and prev_u.key != "unknown"
                            and prev_u.star == eu_star_int
                            and need_band_star_counts.get((band_eu, eu_star_int), 0) == 1
                        )
                        is_singleton_key_precombat = bool(
                            eog_rem_key_counts.get(eu["key"], 0) == 1
                            and prev_u is not None
                            and prev_u.identity_verified is True
                            and prev_u.key == eu["key"]
                            and prev_u.star == eu_star_int
                            and self._last_known_hex_by_key.get(eu["key"]) == best_rc
                        )
                        # Hard Verification Gate: a cross-row mismatch MUST NEVER receive identity_verified=True!
                        verified = bool(
                            is_row_match
                            and (
                                (is_one_to_one and best_sc >= 20.0)
                                or (self._last_known_hex_by_key.get(eu["key"]) == best_rc and best_sc >= 20.0)
                                or (has_distinct_margin and best_sc >= 20.0)
                                or (is_singleton_band_star and best_sc >= 20.0)
                                or (is_singleton_key_precombat and best_sc >= 20.0)
                            )
                        )
                        item_mut_ts = self._unit_item_mutated_ts.get(best_rc, 0.0)
                        keep_local_items = (
                            prev_u is not None
                            and prev_u.key == eu["key"]
                            and best_rc in self._unit_item_mutated_ts
                            and not (
                                (eog_mtime is not None and eog_ts > item_mut_ts)
                                or (eog_mtime is None and eog_advanced)
                            )
                        )
                        new_items = list(prev_u.items) if keep_local_items else list(eu["items"])
                        self.board[best_rc] = TrackedUnit(
                            key=eu["key"],
                            star=eu_star_int,
                            items=new_items,
                            missing_ticks=0 if best_rc in vis_occ_set else (prev_u.missing_ticks if prev_u is not None else 1),
                            identity_verified=verified,
                        )
                        assigned_by_key[eu["key"]] = assigned_by_key.get(eu["key"], 0) + 1
                        assigned_in_hungarian_keys.add(eu["key"])
                        if verified:
                            # Clear any stale anchor of a DIFFERENT champion previously pointing to this verified hex
                            for other_k in [
                                k_o for k_o, rc_o in self._last_known_hex_by_key.items()
                                if rc_o == best_rc and k_o != eu["key"]
                            ]:
                                self._clear_last_known_hex(other_k, only_if_rc=best_rc)
                            self._set_last_known_hex(eu["key"], best_rc, eu_star_int, ts=now_anchor_ts)

                    unmatched_unknown_hexes: List[Tuple[int, int]] = []
                    for rc in need_hexes_initial:
                        if rc in matched_hexes:
                            continue
                        if rc not in self.board:
                            self.board[rc] = TrackedUnit(key="unknown", star=1, items=[], identity_verified=False)
                            unmatched_unknown_hexes.append(rc)
                        else:
                            old_k = self.board[rc].key
                            exceeds_eog = bool(
                                old_k
                                and old_k != "unknown"
                                and eog_total_count > 0
                                and (has_fresh_eog or assigned_by_key.get(old_k, 0) > 0)
                                and assigned_by_key.get(old_k, 0) >= eog_total_by_key.get(old_k, 0)
                            )
                            if exceeds_eog:
                                # Stop duplicate clones (including units matched in tracked_by_key -> taric 2★ × 2!)
                                self.board[rc] = TrackedUnit(
                                    key="unknown",
                                    star=1,
                                    items=[],
                                    missing_ticks=0 if rc in vis_occ_set else self.board[rc].missing_ticks,
                                    identity_verified=False,
                                )
                                self._unit_item_mutated_ts.pop(rc, None)
                                self._unit_star_mutated_ts.pop(rc, None)
                                unmatched_unknown_hexes.append(rc)
                            else:
                                self.board[rc].identity_verified = False
                                if old_k == "unknown":
                                    unmatched_unknown_hexes.append(rc)

                    # Also demote duplicate keys on absent unverified hexes (preserving missing_ticks so they expire in <=3 ticks!)
                    for rc_abs, u_abs in list(self.board.items()):
                        if rc_abs in vis_occ_set or rc_abs in verified_matched_hexes or rc_abs in matched_hexes:
                            continue
                        if not u_abs.identity_verified and u_abs.key and u_abs.key != "unknown":
                            if (
                                eog_total_count > 0
                                and (has_fresh_eog or assigned_by_key.get(u_abs.key, 0) > 0)
                                and assigned_by_key.get(u_abs.key, 0) >= eog_total_by_key.get(u_abs.key, 0)
                            ):
                                self.board[rc_abs] = TrackedUnit(
                                    key="unknown",
                                    star=1,
                                    items=[],
                                    missing_ticks=u_abs.missing_ticks,
                                    identity_verified=False,
                                )
                                self._unit_item_mutated_ts.pop(rc_abs, None)
                                self._unit_star_mutated_ts.pop(rc_abs, None)

                    # Fix #4D Step 1: Prune excess 'unknown' hexes even when has_fresh_eog == False!
                    # Immediately drop any absent 'unknown' hex (rc not in vis_occ_set) when len(self.board) > board_cap.
                    board_cap = max(eog_total_count, self.level)
                    if len(self.board) > board_cap:
                        absent_unknowns = sorted(
                            (
                                rc_a for rc_a, u_a in self.board.items()
                                if u_a.key == "unknown" and rc_a not in vis_occ_set
                            ),
                            key=lambda rc_a: -self.board[rc_a].missing_ticks,
                        )
                        for rc_a in absent_unknowns:
                            if len(self.board) <= board_cap:
                                break
                            self.board.pop(rc_a, None)
                            self._unit_item_mutated_ts.pop(rc_a, None)
                            self._unit_star_mutated_ts.pop(rc_a, None)
                            self._local_deployed_hexes.discard(rc_a)

                    # Step 2: When eog_total_count > 0 and all eog_units are accounted for on self.board,
                    # route any remaining unmatched visible 'unknown' hex(es) (excluding local post-EoG deploys!)
                    # to self.dummy_hexes (Solo Plate / Wandering Trainer Training Dummy) and remove from self.board!
                    total_assigned_eog = sum(assigned_by_key.values())
                    if eog_total_count > 0 and total_assigned_eog >= eog_total_count:
                        for rc_d, u_d in list(self.board.items()):
                            if u_d.key == "unknown" and rc_d not in self._local_deployed_hexes:
                                if rc_d in vis_occ_set:
                                    self.dummy_hexes.add(rc_d)
                                self.board.pop(rc_d, None)
                                self._unit_item_mutated_ts.pop(rc_d, None)
                                self._unit_star_mutated_ts.pop(rc_d, None)
                    elif len(self.board) > board_cap:
                        # Fallback excess summon blob pruning when len(self.board) still exceeds board_cap
                        excess_board = len(self.board) - board_cap
                        prune_cands = [
                            rc for rc in unmatched_unknown_hexes
                            if rc in self.board and self.board[rc].key == "unknown" and rc not in self._local_deployed_hexes
                        ]
                        if len(prune_cands) < excess_board:
                            seen_p = set(prune_cands)
                            for rc_u, u_u in self.board.items():
                                if (
                                    rc_u not in seen_p
                                    and rc_u not in matched_hexes
                                    and rc_u not in verified_matched_hexes
                                    and u_u.key == "unknown"
                                    and rc_u not in self._local_deployed_hexes
                                ):
                                    prune_cands.append(rc_u)
                                    seen_p.add(rc_u)
                        prune_cands.sort(
                            key=lambda rc_p: (
                                0 if rc_p not in vis_occ_set else 1,
                                0 if rc_p in unmapped_hex_set else 1,
                                0 if rc_p[0] <= 1 else 1,
                                -self.board[rc_p].missing_ticks,
                            )
                        )
                        for rc_p in prune_cands[:excess_board]:
                            self.board.pop(rc_p, None)
                            self._unit_item_mutated_ts.pop(rc_p, None)
                            self._unit_star_mutated_ts.pop(rc_p, None)
                if raw_green_bar_count is not None:
                    self.visible_board_bar_count = max(0, int(raw_green_bar_count) - len(self.dummy_hexes))
                self._recount_equipped()
                self._touch_domain("board", ts=capture_ts, local=False)

    def get_equipped_counts_copy(self) -> Dict[str, int]:
        """Return a thread-safe shallow copy of equipped_counts."""
        with self._lock:
            return dict(self.equipped_counts)

    def get_augments_copy(self) -> List[str]:
        """Return a thread-safe shallow copy of augments_picked."""
        with self._lock:
            return list(self.augments_picked)

    def get_board_keys_copy(self) -> List[str]:
        """Return a thread-safe list of known champion keys currently on the board."""
        with self._lock:
            return [u.key for u in self.board.values() if u.key and u.key != "unknown"]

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
                "dummy_hexes": [f"{r},{c}" for r, c in sorted(self.dummy_hexes)],
                "bench": {str(i): asdict(u) for i, u in self.bench.items()},
                "item_bench": list(self.item_bench),
                "augments": list(self.augments_picked),
                "opening_encounter": self.opening_encounter,
                "unlocked_champs": list(self.unlocked_champs),
                "stage2_rerolls": self.stage2_rerolls,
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
        with self._lock:
            rec = {
                "state": self.to_dict(),
                "prompt": self.build_vietnamese_round_prompt(),
                "action": action_obj,
            }
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
