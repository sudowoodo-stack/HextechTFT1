"""Executable 4-Stage Build Path Engine: stage-aware boards, unlock missions, dynamic 3★ pivots & Ghost Board positioning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..data.game_constants import normalize_champ_key, normalize_item_key
from ..data.metatft_sync import MetaComp, MetaTFTDatabase, assign_unique_board_slots

try:
    from ..data.tier_s_plans import get_tier_s_blueprint as _get_tier_s_blueprint
except Exception:  # pragma: no cover - safe fallback when tier_s_plans is absent
    _get_tier_s_blueprint = None  # type: ignore[assignment]


_RE_STAGE = re.compile(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$")

_DEFAULT_LEVEL_TIMINGS: Dict[str, Dict[int, Tuple[int, int]]] = {
    "lvl 5": {4: (2, 1), 5: (3, 1), 6: (4, 1), 7: (5, 1), 8: (5, 5), 9: (6, 2)},
    "lvl 6": {4: (2, 1), 5: (3, 1), 6: (3, 2), 7: (4, 5), 8: (5, 5), 9: (6, 3)},
    "lvl 7": {4: (2, 1), 5: (2, 5), 6: (3, 2), 7: (4, 1), 8: (5, 1), 9: (6, 1)},
    "Fast 8": {4: (2, 1), 5: (2, 5), 6: (3, 2), 7: (3, 5), 8: (4, 2), 9: (5, 5)},
    "Fast 9": {4: (2, 1), 5: (2, 5), 6: (3, 2), 7: (3, 5), 8: (4, 2), 9: (5, 1)},
}

# Fallback Renata flex boards when 431005 misses Seraphine's pre-2-4 4-roll unlock window
_RENATA_ESCAPE_BOARDS: Dict[int, List[str]] = {
    4: ["jax", "nasus", "lillia", "renataglasc"],
    5: ["jax", "nasus", "lillia", "renataglasc", "syndra"],
    6: ["jax", "nasus", "ksante", "lillia", "renataglasc", "syndra"],
    7: ["jax", "nasus", "leona", "ksante", "lillia", "kennen", "renataglasc"],
    8: ["jax", "nasus", "leona", "ksante", "lillia", "kennen", "vi", "renataglasc"],
    9: ["jax", "nasus", "leona", "ksante", "lillia", "kennen", "vi", "garen", "renataglasc"],
    10: ["jax", "nasus", "leona", "ksante", "lillia", "kennen", "vi", "garen", "zeri", "renataglasc"],
}


def _parse_stage_tuple(raw: Any) -> Tuple[int, int]:
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        try:
            return max(1, int(raw[0])), max(1, int(raw[1]))
        except (TypeError, ValueError):
            return (2, 1)
    m = _RE_STAGE.match(str(raw or ""))
    if not m:
        return (2, 1)
    return int(m.group(1)), int(m.group(2))


def _fmt_stage_tuple(st: Any) -> str:
    if isinstance(st, (tuple, list)) and len(st) >= 2:
        return f"{int(st[0])}-{int(st[1])}"
    s = str(st or "").strip()
    return s


def _dedup_keys(items: Iterable[Any], normalize_fn=normalize_champ_key) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for raw in items or ():
        k = normalize_fn(str(raw or ""))
        if k and k != "unknown" and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _unit_copy_equiv(star: int) -> int:
    s = max(1, int(star or 1))
    if s >= 3:
        return 9
    if s == 2:
        return 3
    return 1


@dataclass
class UnlockMission:
    """Live-evaluated Set 19 champion unlock requirement tracked by StageGuidePlanner."""

    mission_id: str
    champ_key: str
    mission_type: str  # "stage2_rerolls" | "equip_trait_items" | "equip_unit_star_items" | "field_bridge_units" | "field_trait_count" | "hold_gold"
    desc_vi: str
    completed: bool = False
    progress_text: str = ""
    bridge_champs: List[str] = field(default_factory=list)
    target_trait_champs: List[str] = field(default_factory=list)
    target_unit: str = ""
    min_star: int = 1
    min_items: int = 0
    required_rolls: int = 0
    min_gold: int = 0
    urgent: bool = False
    max_stage: Optional[Tuple[int, int]] = None
    bridge_deficit: int = 0

    def to_ui_dict(self) -> Dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "champ_key": self.champ_key,
            "mission_type": self.mission_type,
            "desc_vi": self.desc_vi,
            "completed": bool(self.completed),
            "progress_text": self.progress_text,
            "bridge_champs": list(self.bridge_champs),
            "target_trait_champs": list(self.target_trait_champs),
            "target_unit": self.target_unit,
            "min_star": int(self.min_star),
            "min_items": int(self.min_items),
            "required_rolls": int(self.required_rolls),
            "min_gold": int(self.min_gold),
            "urgent": bool(self.urgent),
            "max_stage": list(self.max_stage) if self.max_stage is not None else None,
            "bridge_deficit": int(self.bridge_deficit),
        }


@dataclass
class ActiveStepGuide:
    """Executable live stage-by-stage coaching & autoplay guide for the active comp."""

    comp_id: str
    comp_title: str
    is_tier_s: bool
    tier_s_rank: int
    phase: str  # "S2_OPENER" | "S3_BRIDGE" | "S4_ROLLDOWN" | "S5_CAPOUT"
    phase_label_vi: str
    current_level: int
    target_level: int
    target_level_timing: str
    active_board_targets: List[str] = field(default_factory=list)
    bench_hold_targets: List[str] = field(default_factory=list)
    unlock_bridge_champs: List[str] = field(default_factory=list)
    cap_targets: List[str] = field(default_factory=list)
    retire_units: List[str] = field(default_factory=list)
    next_level_adds: List[str] = field(default_factory=list)
    item_holder_map: Dict[str, List[str]] = field(default_factory=dict)
    avoid_items: Dict[str, List[str]] = field(default_factory=dict)
    built_in_anti_heal_champs: List[str] = field(default_factory=list)
    mandatory_3stars: List[str] = field(default_factory=list)
    optional_3stars: List[str] = field(default_factory=list)
    min_3star_count: int = 0
    dual_roll_levels: List[int] = field(default_factory=list)
    pending_unlock_rolls: int = 0
    suppress_stage2_xp: bool = False
    hold_gold_target: int = 0
    active_unlock_missions: List[UnlockMission] = field(default_factory=list)
    step_positioning: Dict[Tuple[int, int], str] = field(default_factory=dict)
    carry_replacements: Dict[str, str] = field(default_factory=dict)
    summary_vi: str = ""

    def to_ui_dict(self) -> Dict[str, Any]:
        """Serialize guide cleanly for Qt step_guide_signal -> MainWindow / FloatingOverlay / PoolWinOverlay."""
        return {
            "comp_id": self.comp_id,
            "comp_title": self.comp_title,
            "is_tier_s": bool(self.is_tier_s),
            "tier_s_rank": int(self.tier_s_rank),
            "phase": self.phase,
            "phase_label_vi": self.phase_label_vi,
            "current_level": int(self.current_level),
            "target_level": int(self.target_level),
            "target_level_timing": self.target_level_timing,
            "active_board_targets": list(self.active_board_targets),
            "bench_hold_targets": list(self.bench_hold_targets),
            "unlock_bridge_champs": list(self.unlock_bridge_champs),
            "cap_targets": list(self.cap_targets),
            "retire_units": list(self.retire_units),
            "next_level_adds": list(self.next_level_adds),
            "item_holder_map": {k: list(v) for k, v in self.item_holder_map.items()},
            "avoid_items": {k: list(v) for k, v in self.avoid_items.items()},
            "built_in_anti_heal_champs": list(self.built_in_anti_heal_champs),
            "mandatory_3stars": list(self.mandatory_3stars),
            "optional_3stars": list(self.optional_3stars),
            "min_3star_count": int(self.min_3star_count),
            "dual_roll_levels": list(self.dual_roll_levels),
            "pending_unlock_rolls": int(self.pending_unlock_rolls),
            "suppress_stage2_xp": bool(self.suppress_stage2_xp),
            "hold_gold_target": int(self.hold_gold_target),
            "active_unlock_missions": [m.to_ui_dict() for m in self.active_unlock_missions],
            "step_positioning": {f"{r},{c}": ck for (r, c), ck in self.step_positioning.items()},
            "carry_replacements": dict(self.carry_replacements),
            "summary_vi": self.summary_vi,
        }


class StageGuidePlanner:
    """Computes live stage-by-stage build paths for Tier S blueprints and all 68 MetaTFT comps."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self._locked_opener_by_comp: Dict[str, List[str]] = {}

    def reset(self) -> None:
        """Clear per-match locked Stage 2 openers when starting a new game."""
        self._locked_opener_by_comp.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _champ_cost(self, ck: str) -> int:
        ch = self.db.champions.get(ck) if (self.db is not None and getattr(self.db, "champions", None)) else None
        return int(ch.cost) if ch is not None else 2

    def _champ_name(self, ck: str) -> str:
        ch = self.db.champions.get(ck) if (self.db is not None and getattr(self.db, "champions", None)) else None
        if ch is not None and ch.name:
            return ch.name
        return ck.title()

    def _is_melee_or_tank(self, ck: str) -> bool:
        ch = self.db.champions.get(ck) if (self.db is not None and getattr(self.db, "champions", None)) else None
        if ch is None:
            return False
        return int(ch.attack_range) <= 2 or ch.role in ("tank", "bruiser")

    def _is_row_legal_for_champ(self, ck: str, row: int) -> bool:
        if self._is_melee_or_tank(ck):
            return 0 <= row <= 2
        return 1 <= row <= 3

    def _fetch_blueprint(self, comp: MetaComp) -> Optional[Dict[str, Any]]:
        if _get_tier_s_blueprint is None:
            return None
        try:
            bp = _get_tier_s_blueprint(comp)
            return bp if isinstance(bp, dict) else None
        except Exception:
            return None

    def _extract_state_inventory(
        self, state_dict: Dict[str, Any]
    ) -> Tuple[
        Dict[str, int],  # copies_total (board + bench copy equivalents)
        Dict[str, int],  # max_star_total (board + bench)
        Dict[str, int],  # board_max_star
        Dict[str, int],  # board_item_counts (total items per champ on board)
        Dict[str, int],  # board_max_unit_items (max items on single board unit)
        Set[str],        # board_keys
        Set[str],        # bench_keys
        Set[str],        # shop_keys
        Set[str],        # unlocked_keys
    ]:
        copies_total: Dict[str, int] = {}
        max_star_total: Dict[str, int] = {}
        board_max_star: Dict[str, int] = {}
        board_item_counts: Dict[str, int] = {}
        board_max_unit_items: Dict[str, int] = {}
        board_keys: Set[str] = set()
        bench_keys: Set[str] = set()

        def _ingest_unit(u: Any, is_board: bool) -> None:
            if isinstance(u, dict):
                uk = normalize_champ_key(u.get("key", ""))
                star = max(1, int(u.get("star") or u.get("tier") or 1))
                raw_items = u.get("items") or ()
            elif isinstance(u, str):
                uk = normalize_champ_key(u)
                star = 1
                raw_items = ()
            else:
                uk = normalize_champ_key(getattr(u, "key", ""))
                star = max(1, int(getattr(u, "star", 1) or 1))
                raw_items = getattr(u, "items", ()) or ()
            if not uk or uk == "unknown":
                return
            copies_total[uk] = copies_total.get(uk, 0) + _unit_copy_equiv(star)
            max_star_total[uk] = max(max_star_total.get(uk, 0), star)
            if is_board:
                board_keys.add(uk)
                board_max_star[uk] = max(board_max_star.get(uk, 0), star)
                n_items = sum(1 for x in raw_items if normalize_item_key(str(x)))
                board_item_counts[uk] = board_item_counts.get(uk, 0) + n_items
                board_max_unit_items[uk] = max(board_max_unit_items.get(uk, 0), n_items)
            else:
                bench_keys.add(uk)

        raw_board = state_dict.get("board") or {}
        if isinstance(raw_board, dict):
            for u in raw_board.values():
                _ingest_unit(u, is_board=True)
        elif isinstance(raw_board, list):
            for u in raw_board:
                _ingest_unit(u, is_board=True)

        raw_bench = state_dict.get("bench") or {}
        if isinstance(raw_bench, dict):
            for u in raw_bench.values():
                _ingest_unit(u, is_board=False)
        elif isinstance(raw_bench, list):
            for u in raw_bench:
                _ingest_unit(u, is_board=False)

        shop_keys = {
            normalize_champ_key(s)
            for s in (state_dict.get("shop") or ())
            if normalize_champ_key(str(s or ""))
        }
        unlocked_keys = {
            normalize_champ_key(u)
            for u in (state_dict.get("unlocked_champs") or ())
            if normalize_champ_key(str(u or ""))
        }
        return (
            copies_total,
            max_star_total,
            board_max_star,
            board_item_counts,
            board_max_unit_items,
            board_keys,
            bench_keys,
            shop_keys,
            unlocked_keys,
        )

    def _infer_generic_play_style(self, comp: MetaComp, target_champs: Optional[List[str]] = None) -> str:
        ps = str(getattr(comp, "play_style", "") or "").strip()
        if ps.lower() in ("lvl 5", "lvl 6", "lvl 7", "fast 8", "fast 9"):
            return "Fast 8" if ps.lower() == "fast 8" else ("Fast 9" if ps.lower() == "fast 9" else ps.lower())
        champs = _dedup_keys(target_champs or comp.champs)
        costs = [self._champ_cost(c) for c in champs]
        stars = _dedup_keys(comp.stars)
        star_costs = [self._champ_cost(c) for c in stars[:3]]
        if any(c == 1 for c in star_costs[:2]):
            return "lvl 5"
        if any(c == 2 for c in star_costs[:2]):
            return "lvl 6"
        if any(c == 3 for c in star_costs[:2]) and sum(1 for c in costs if c >= 4) <= 2:
            return "lvl 7"
        if sum(1 for c in costs if c >= 5) >= 3:
            return "Fast 9"
        return "Fast 8"

    def _compute_dual_roll_levels(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        play_style: str,
    ) -> List[int]:
        if bp is not None and bp.get("roll_levels"):
            return [int(x) for x in bp["roll_levels"] if int(x) >= 1]
        reroll_curve: Dict[int, float] = getattr(comp, "reroll_curve", None) or {}
        if reroll_curve:
            low_lvls = {int(k): float(v) for k, v in reroll_curve.items() if 5 <= int(k) <= 7 and float(v) > 0}
            if low_lvls:
                peak_l = max(low_lvls, key=lambda l: low_lvls[l])
                peak_v = low_lvls[peak_l]
                if peak_v >= 18.0:
                    lvls = [peak_l]
                    nxt = peak_l + 1
                    if nxt <= 7 and low_lvls.get(nxt, 0.0) >= 15.0 and low_lvls.get(nxt, 0.0) >= 0.45 * peak_v:
                        lvls.append(nxt)
                    return lvls
        ps_low = play_style.lower()
        if "5" in ps_low:
            return [5]
        if "6" in ps_low:
            return [6]
        if "7" in ps_low:
            return [7]
        if "9" in ps_low:
            return [9]
        return [8]

    def _resolve_level_timings(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        play_style: str,
    ) -> Dict[int, Tuple[int, int]]:
        timings: Dict[int, Tuple[int, int]] = dict(
            _DEFAULT_LEVEL_TIMINGS.get(play_style, _DEFAULT_LEVEL_TIMINGS["Fast 8"])
        )
        comp_t = getattr(comp, "level_timings", None) or {}
        for k, v in comp_t.items():
            try:
                timings[int(k)] = _parse_stage_tuple(v)
            except (TypeError, ValueError):
                continue
        if bp is not None and isinstance(bp.get("level_timings"), dict):
            for k, v in bp["level_timings"].items():
                try:
                    timings[int(k)] = _parse_stage_tuple(v)
                except (TypeError, ValueError):
                    continue
        return timings

    def _resolve_star_targets(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        dual_roll_levels: List[int],
        copies_total: Dict[str, int],
        missed_seraphine: bool,
        cur_lvl: int = 6,
    ) -> Tuple[List[str], List[str], int]:
        if bp is not None:
            mandatory = _dedup_keys(bp.get("mandatory_3stars") or [])
            optional = _dedup_keys(bp.get("optional_3stars") or [])
            min_cnt = int(bp.get("min_3star_count") or len(mandatory))

            # Dynamic 4th 3★ pivot (e.g. 431005 Bodyguard Jax: lillia vs kennen, preferring lillia on tie!)
            flex_4th = _dedup_keys(bp.get("flex_fourth_3star") or [])
            if len(flex_4th) >= 2:
                # Preserve blueprint order on tie (lillia index 0 beats kennen index 1!)
                chosen_4th = max(
                    range(len(flex_4th)),
                    key=lambda i: (copies_total.get(flex_4th[i], 0), -i),
                )
                winner = flex_4th[chosen_4th]
                if winner not in mandatory:
                    mandatory.append(winner)
                optional = [c for c in optional if c != winner]
                for other in flex_4th:
                    if other != winner and other not in optional and other not in mandatory:
                        optional.append(other)

            if missed_seraphine:
                mandatory = [c for c in mandatory if c != "seraphine"]
                # Game 6 Finding #5: during 431005 Renata Escape at natural Lv7+, if 1-cost lillia lags
                # (< 6 copies) while another 3★ candidate (kennen / ksante / any 3rd 3★) hits 3★ or leads strongly,
                # flex mandatory_3stars to ['jax', 'nasus'] + min_3star_count = 3 so any 3rd 3★ stabilizes!
                lillia_copies = copies_total.get("lillia", 0)
                kennen_copies = copies_total.get("kennen", 0)
                ksante_copies = copies_total.get("ksante", 0)
                other_3star_hit = any(
                    cnt >= 9 for ck_c, cnt in copies_total.items() if ck_c not in ("jax", "nasus")
                )
                alt_leads_strongly = (
                    other_3star_hit
                    or max(kennen_copies, ksante_copies) >= 6
                    or max(kennen_copies, ksante_copies) >= lillia_copies + 2
                )
                if cur_lvl >= 7 and lillia_copies < 6 and alt_leads_strongly:
                    for flex_c in ("lillia", "kennen", "ksante"):
                        if flex_c not in ("jax", "nasus") and flex_c not in optional:
                            optional.append(flex_c)
                    mandatory = [c for c in mandatory if c in ("jax", "nasus")] or ["jax", "nasus"]
                    min_cnt = 3
                else:
                    min_cnt = min(min_cnt, len(mandatory)) if mandatory else 0
            else:
                min_cnt = max(min_cnt, len(mandatory)) if bp.get("require_superstar_4x3star") else min_cnt
            return mandatory, optional, min_cnt

        # Generic 68 MetaTFT comps
        primary_roll = dual_roll_levels[0] if dual_roll_levels else 8
        if primary_roll > 7:
            return [], [], 0

        unit_stats: Dict[str, Dict[str, float]] = getattr(comp, "unit_stats", None) or {}
        mandatory = []
        optional = []
        if unit_stats:
            scored = [
                (ck, float(st.get("star3_rate") or 0.0))
                for ck, st in unit_stats.items()
                if self._champ_cost(ck) <= 3 and ck in set(_dedup_keys(comp.champs))
            ]
            scored.sort(key=lambda x: (-x[1], x[0]))
            for ck, rate in scored:
                if rate >= 0.55 and len(mandatory) < 3:
                    mandatory.append(ck)
                elif rate >= 0.25 and ck not in mandatory and len(optional) < 3:
                    optional.append(ck)

        if not mandatory:
            star_cands = [ck for ck in _dedup_keys(comp.stars) if self._champ_cost(ck) <= 3]
            mandatory = star_cands[:3]
            optional = [ck for ck in star_cands[3:] if ck not in mandatory]

        if not mandatory:
            roll_cost = 1 if primary_roll == 5 else (2 if primary_roll == 6 else 3)
            cands = [ck for ck in _dedup_keys(comp.champs) if self._champ_cost(ck) == roll_cost]
            mandatory = cands[:2]
        return mandatory, optional, len(mandatory)

    def _pick_and_lock_opener(
        self,
        comp_id: str,
        candidates: List[Tuple[List[str], float]],
        board_keys: Set[str],
        bench_keys: Set[str],
        shop_keys: Set[str],
        stage_tuple: Tuple[int, int],
        cur_lvl: int,
    ) -> List[str]:
        """Select best Stage 2 opener line by overlap with natural hits and lock coherently per comp."""
        clean_cands: List[Tuple[List[str], float]] = []
        for line, avg in candidates:
            ded = _dedup_keys(line)
            if ded:
                clean_cands.append((ded, float(avg)))
        if not clean_cands:
            return []

        locked = self._locked_opener_by_comp.get(comp_id)
        if locked:
            # If locked opener matches target size or is a subset of a candidate at cur_lvl, keep it coherent!
            if len(locked) >= cur_lvl:
                return list(locked[:cur_lvl])
            # Expand locked Lv4 opener to Lv5+ using highest-overlap candidate that preserves locked units
            best_ext: Optional[List[str]] = None
            best_sc = -1e9
            locked_set = set(locked)
            owned = board_keys | bench_keys
            for line, avg in clean_cands:
                if len(line) < cur_lvl:
                    continue
                lset = set(line)
                sc = (
                    len(lset & locked_set) * 6.0
                    + len(lset & owned) * 2.5
                    + len(lset & shop_keys) * 1.0
                    - (avg - 4.0) * 0.4
                )
                if sc > best_sc:
                    best_sc = sc
                    best_ext = line
            if best_ext is not None:
                merged = list(locked)
                for ck in best_ext:
                    if ck not in merged:
                        merged.append(ck)
                return merged[:cur_lvl]
            return list(locked)

        owned = board_keys | bench_keys
        best_line = clean_cands[0][0]
        best_score = -1e9
        for idx, (line, avg) in enumerate(clean_cands):
            lset = set(line)
            score = (
                len(lset & owned) * 3.5
                + len(lset & shop_keys) * 1.5
                - (avg - 4.0) * 0.5
                - idx * 0.05
            )
            if score > best_score:
                best_score = score
                best_line = line

        # Lock once we've seen natural board/bench/shop units or entered Stage 2
        if owned or shop_keys or stage_tuple[0] >= 2:
            self._locked_opener_by_comp[comp_id] = list(best_line)
        return list(best_line[:cur_lvl])

    def _line_for_level(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        comp_id: str,
        level: int,
        stage_tuple: Tuple[int, int],
        board_keys: Set[str],
        bench_keys: Set[str],
        shop_keys: Set[str],
        unlocked_or_owned: Set[str],
        missed_seraphine: bool,
        target_champs: Optional[List[str]] = None,
        allow_lock: bool = True,
    ) -> List[str]:
        """Return exact level-appropriate champion list (size <= level, NEVER flat final Lv8 at Stage 2!)."""
        lvl = max(1, min(10, int(level)))
        owned = board_keys | bench_keys

        # 1) Special case: 431005 Seraphine missed-unlock escape -> Renata + Syndra flex
        if missed_seraphine:
            # Prefer MetaTFT pro_variations Renata board if available at exact level
            pro_vars: List[Dict[str, Any]] = getattr(comp, "pro_variations", None) or []
            for v in pro_vars:
                v_title = str(v.get("title") or "").lower()
                if "renata" in v_title and int(v.get("level") or 0) == lvl:
                    up = v.get("unit_positions") or {}
                    v_champs = _dedup_keys(up.values())
                    if v_champs:
                        return v_champs[:lvl]
            ref_lvl = min(10, max(4, lvl))
            line = list(_RENATA_ESCAPE_BOARDS.get(ref_lvl, _RENATA_ESCAPE_BOARDS[6]))
            return line[:lvl]

        # 2) Curated Tier S Blueprint path
        if bp is not None:
            stage_boards: Dict[int, List[str]] = bp.get("stage_boards") or {}
            pre_boards: Dict[int, List[str]] = bp.get("stage_boards_pre_unlock") or {}

            # Detect if the primary Stage-2 unlockable carry is still locked in Stage 1-2
            primary_unlock_champ = ""
            for m in bp.get("unlock_missions") or []:
                m_type = str(m.get("type") or "")
                m_max = m.get("max_stage")
                if m_type in ("stage2_rerolls", "equip_trait_items") or (
                    m_type == "field_trait_count" and m_max is not None and _parse_stage_tuple(m_max) <= (3, 1)
                ):
                    primary_unlock_champ = normalize_champ_key(str(m.get("champ") or ""))
                    break

            is_pre_unlock = bool(
                primary_unlock_champ
                and primary_unlock_champ not in unlocked_or_owned
                and stage_tuple[0] <= 2
            )

            if lvl <= 4:
                if is_pre_unlock and 4 in pre_boards:
                    base4 = _dedup_keys(pre_boards[4])
                    return base4[:lvl]
                if 4 in stage_boards:
                    # Combine blueprint Lv4 line with MetaTFT early_options['4'] for natural-hit opener lock
                    cands: List[Tuple[List[str], float]] = [(_dedup_keys(stage_boards[4]), 3.80)]
                    for eo in (comp.early_options or {}).get("4") or []:
                        eo_c = _dedup_keys(eo.get("champs") or [])
                        if eo_c and (not primary_unlock_champ or primary_unlock_champ in unlocked_or_owned or primary_unlock_champ not in eo_c):
                            cands.append((eo_c, float(eo.get("avg") or 4.3)))
                    if allow_lock and stage_tuple[0] <= 2:
                        return self._pick_and_lock_opener(
                            comp_id, cands, board_keys, bench_keys, shop_keys, stage_tuple, lvl
                        )
                    return cands[0][0][:lvl]

            if lvl in stage_boards:
                line = _dedup_keys(stage_boards[lvl])
                # In Stage 2 Lv5 before primary unlock, substitute locked carry with pre-unlock bridge if available
                if lvl == 5 and is_pre_unlock and primary_unlock_champ in line:
                    pre4 = _dedup_keys(pre_boards.get(4) or [])
                    sub = next((c for c in pre4 if c not in line), "")
                    if not sub:
                        holders = (bp.get("item_holders") or {}).get(primary_unlock_champ) or []
                        sub = next((normalize_champ_key(h) for h in holders if normalize_champ_key(h) not in line), "")
                    if sub:
                        line = [sub if c == primary_unlock_champ else c for c in line]
                # At Lv7+, if primary cap unit isn't owned/unlocked yet while an alt cap unit IS owned, promote owned alt
                if lvl >= 7:
                    cap_alts = _dedup_keys((bp.get("cap_additions") or {}).get(lvl) or [])
                    if len(cap_alts) >= 2:
                        primary_cap = cap_alts[0]
                        if primary_cap in line and primary_cap not in owned:
                            owned_alt = next(
                                (c for c in cap_alts[1:] if c in owned and c not in line),
                                None,
                            )
                            if owned_alt is not None:
                                line = [owned_alt if c == primary_cap else c for c in line]
                return line[:lvl]

        # 3) Generic 68 MetaTFT comps path (pro_variations -> early_options -> cap_options -> comp.champs)
        pro_vars = getattr(comp, "pro_variations", None) or []
        early_opts: Dict[str, List[Dict[str, Any]]] = getattr(comp, "early_options", None) or {}
        cap_opts: Dict[int, List[Dict[str, Any]]] = getattr(comp, "cap_options", None) or {}

        # Stage 1-2 / Lv <= 5: early_options with coherent opener lock
        if lvl <= 5:
            eo_key = str(max(4, lvl))
            eo_list = early_opts.get(eo_key) or early_opts.get("4") or []
            if eo_list:
                cands = [
                    (_dedup_keys(o.get("champs") or []), float(o.get("avg") or 4.5))
                    for o in eo_list
                    if o.get("champs")
                ]
                if cands:
                    if allow_lock and stage_tuple[0] <= 2:
                        return self._pick_and_lock_opener(
                            comp_id, cands, board_keys, bench_keys, shop_keys, stage_tuple, lvl
                        )
                    return cands[0][0][:lvl]

        # Exact-level pro_variation match (Lv6..10)
        matching_vars = [
            v for v in pro_vars
            if int(v.get("level") or 0) == lvl and isinstance(v.get("unit_positions"), dict) and v["unit_positions"]
        ]
        if matching_vars:
            best_v = max(
                matching_vars,
                key=lambda v: len(set(_dedup_keys(v["unit_positions"].values())) & owned),
            )
            return _dedup_keys(best_v["unit_positions"].values())[:lvl]

        # Lv6-7 early_options
        if str(lvl) in early_opts and early_opts[str(lvl)]:
            best_eo = max(
                early_opts[str(lvl)],
                key=lambda o: (
                    len(set(_dedup_keys(o.get("champs") or [])) & owned) * 2.0
                    - (float(o.get("avg") or 4.5) - 4.0),
                ),
            )
            eo_c = _dedup_keys(best_eo.get("champs") or [])
            if eo_c:
                return eo_c[:lvl]

        # Lv7-10 cap_options
        cap_list = cap_opts.get(lvl) or cap_opts.get(str(lvl)) or []  # type: ignore[arg-type]
        if cap_list:
            best_cap = max(
                cap_list,
                key=lambda o: (
                    len(set(_dedup_keys(o.get("champs") or [])) & owned) * 1.5
                    - (float(o.get("avg") or 4.5) - 4.0),
                ),
            )
            cap_c = _dedup_keys(best_cap.get("champs") or [])
            if cap_c:
                return cap_c[:lvl]

        # Fallback: cost-progressive slice of comp.champs / target_champs (low-cost first in early stages!)
        pool = _dedup_keys(target_champs or comp.champs)
        if not pool:
            return []
        if lvl < len(pool):
            # Prioritize owned units & lower-cost units at Lv <= 6 so Lv4-6 never demands 5-costs!
            max_legal_cost = 2 if lvl <= 4 else (3 if lvl == 5 else (4 if lvl <= 7 else 5))
            ranked = sorted(
                pool,
                key=lambda ck: (
                    1 if self._champ_cost(ck) <= max_legal_cost else 0,
                    1 if ck in owned else 0,
                    -self._champ_cost(ck) if lvl <= 6 else self._champ_cost(ck),
                ),
                reverse=True,
            )
            return ranked[:lvl]
        return pool[:lvl]

    def _evaluate_unlock_missions(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        stage_tuple: Tuple[int, int],
        cur_lvl: int,
        hp: int,
        gold: int,
        stage2_rerolls: int,
        board_keys: Set[str],
        bench_keys: Set[str],
        unlocked_keys: Set[str],
        board_max_star: Dict[str, int],
        board_item_counts: Dict[str, int],
        board_max_unit_items: Dict[str, int],
        max_star_total: Dict[str, int],
        phase: str,
    ) -> Tuple[List[UnlockMission], int, int, List[str]]:
        """Evaluate every unlock mission against live state.

        Returns:
            (missions, pending_unlock_rolls, hold_gold_target, unlock_bridge_champs)
        """
        unlocked_or_owned = unlocked_keys | board_keys | bench_keys
        missions: List[UnlockMission] = []
        pending_unlock_rolls = 0
        hold_gold_target = 0
        bridge_champs_active: List[str] = []

        raw_missions: List[Dict[str, Any]] = list(bp.get("unlock_missions") or []) if bp is not None else []
        comp_core_set = set(_dedup_keys((bp.get("stage_boards") or {}).get(6) or comp.champs)) if bp else set(_dedup_keys(comp.champs))

        for idx, m_raw in enumerate(raw_missions):
            m_id = str(m_raw.get("id") or m_raw.get("mission_id") or f"mission_{idx}")
            ck = normalize_champ_key(str(m_raw.get("champ") or m_raw.get("champ_key") or ""))
            if not ck:
                continue
            m_type = str(m_raw.get("type") or m_raw.get("mission_type") or "field_bridge_units")
            desc_vi = str(m_raw.get("desc_vi") or f"Mở khóa {self._champ_name(ck)}")

            raw_bridges = _dedup_keys(m_raw.get("bridge_champs") or [])
            raw_trait_champs = _dedup_keys(m_raw.get("trait_champs") or m_raw.get("pool_champs") or m_raw.get("target_trait_champs") or [])
            target_unit = normalize_champ_key(str(m_raw.get("unit") or m_raw.get("target_unit") or ""))
            min_star = max(1, int(m_raw.get("min_star") or 1))
            min_items = max(0, int(m_raw.get("min_items") or 0))
            required_rolls = max(0, int(m_raw.get("required_rolls") or 0))
            min_gold = max(0, int(m_raw.get("min_gold") or 0))
            min_stage = _parse_stage_tuple(m_raw["min_stage"]) if m_raw.get("min_stage") is not None else None
            max_stage = _parse_stage_tuple(m_raw["max_stage"]) if m_raw.get("max_stage") is not None else None
            min_level = int(m_raw.get("min_level") or 1)
            min_hp = int(m_raw.get("min_hp") or 0)

            # Derive temporary bridge champs if not explicitly listed on trait/pool missions
            inferred_bridges = list(raw_bridges)
            if not inferred_bridges and raw_trait_champs:
                for tc in raw_trait_champs:
                    if tc != ck and tc not in comp_core_set and tc not in inferred_bridges:
                        inferred_bridges.append(tc)

            # Immediate completion whenever champ is ALREADY unlocked, on board, or on bench!
            if ck in unlocked_or_owned:
                missions.append(
                    UnlockMission(
                        mission_id=m_id,
                        champ_key=ck,
                        mission_type=m_type,
                        desc_vi=desc_vi,
                        completed=True,
                        progress_text="Đã mở khóa ✓",
                        bridge_champs=inferred_bridges,
                        target_trait_champs=raw_trait_champs,
                        target_unit=target_unit,
                        min_star=min_star,
                        min_items=min_items,
                        required_rolls=required_rolls,
                        min_gold=min_gold,
                        urgent=False,
                        max_stage=max_stage,
                        bridge_deficit=0,
                    )
                )
                continue

            urgent = False
            progress_text = ""
            mission_bridges: List[str] = list(inferred_bridges)
            bridge_deficit = 0
            in_min_window = (min_stage is None or stage_tuple >= min_stage or cur_lvl >= max(min_level, 7))
            past_max_window = (max_stage is not None and stage_tuple > max_stage)

            if m_type == "stage2_rerolls":
                req = required_rolls or 4
                rem = max(0, req - stage2_rerolls)
                if stage_tuple < (2, 4):
                    pending_unlock_rolls = max(pending_unlock_rolls, rem)
                    if rem == 0:
                        progress_text = f"{stage2_rerolls}/{req} roll ✓ (chờ mở khóa)"
                    else:
                        progress_text = f"{stage2_rerolls}/{req} roll (còn {rem} trước 2-4)"
                        urgent = True
                else:
                    if stage2_rerolls >= req:
                        progress_text = f"{stage2_rerolls}/{req} roll ✓"
                    else:
                        progress_text = f"Lỡ hạn 2-4 ({stage2_rerolls}/{req} roll)"
                        urgent = False

            elif m_type == "equip_trait_items":
                req_it = max(1, min_items or 2)
                cur_it = max((board_max_unit_items.get(tc, 0) for tc in raw_trait_champs), default=0)
                progress_text = f"{cur_it}/{req_it} đồ trên tộc"
                urgent = (cur_it < req_it) and (not past_max_window)
                if not past_max_window or stage_tuple <= (3, 3):
                    for bc in inferred_bridges:
                        if bc not in bridge_champs_active:
                            bridge_champs_active.append(bc)
                else:
                    mission_bridges = []

            elif m_type == "equip_unit_star_items":
                req_st = max(1, min_star)
                req_it = max(1, min_items or 1)
                cur_st = board_max_star.get(target_unit, max_star_total.get(target_unit, 0))
                cur_it = board_max_unit_items.get(target_unit, 0)
                progress_text = f"{self._champ_name(target_unit)} {cur_st}★/{req_st}★, {cur_it}/{req_it} đồ"
                urgent = (not past_max_window) and (cur_st < req_st or cur_it < req_it)
                if not past_max_window and target_unit and target_unit not in comp_core_set and target_unit not in bridge_champs_active:
                    bridge_champs_active.append(target_unit)

            elif m_type == "field_bridge_units":
                req_cnt = max(1, int(m_raw.get("min_count") or 2))
                pool_set = set(inferred_bridges or raw_trait_champs)
                owned_in_group = (board_keys | bench_keys) & pool_set
                fielded = len(board_keys & pool_set)
                deficit = max(0, req_cnt - len(owned_in_group))
                bridge_deficit = deficit
                progress_text = f"Đang kẹp {fielded}/{req_cnt} tướng cầu nối"
                urgent = (not past_max_window) and (fielded < req_cnt)
                if not past_max_window or stage_tuple <= (3, 5):
                    owned_core_in_group = {c for c in owned_in_group if c in comp_core_set}
                    needed_bridge_slots = max(0, req_cnt - len(owned_core_in_group))
                    owned_bridges = [
                        bc
                        for bc in inferred_bridges
                        if bc not in comp_core_set and bc in owned_in_group
                    ]
                    owned_bridges.sort(
                        key=lambda bc: (
                            0 if bc in board_keys else 1,
                            -max_star_total.get(bc, 1),
                            self._champ_cost(bc),
                            inferred_bridges.index(bc),
                        )
                    )
                    if deficit > 0:
                        missing_bridges = [
                            bc
                            for bc in inferred_bridges
                            if bc not in comp_core_set and bc not in owned_in_group
                        ]
                        missing_bridges.sort(key=lambda bc: (self._champ_cost(bc), inferred_bridges.index(bc)))
                        mission_bridges = owned_bridges + missing_bridges
                    else:
                        # Cap to minimal needed bridge units once deficit == 0 so surplus extra bridges on bench can be sold!
                        mission_bridges = owned_bridges[:needed_bridge_slots]
                    for bc in mission_bridges:
                        if bc not in bridge_champs_active:
                            bridge_champs_active.append(bc)
                else:
                    mission_bridges = []

            elif m_type == "field_trait_count":
                req_u = max(2, int(m_raw.get("min_unique") or m_raw.get("min_count") or 5))
                pool_set = set(raw_trait_champs or inferred_bridges)
                owned_pool = (board_keys | bench_keys) & pool_set
                cur_u = len(board_keys & pool_set)
                deficit = max(0, req_u - len(owned_pool))
                bridge_deficit = deficit
                progress_text = f"{cur_u}/{req_u} tướng kích mốc"
                if in_min_window and not past_max_window:
                    owned_core_in_pool = {c for c in owned_pool if c in comp_core_set}
                    needed_bridge_slots = max(0, req_u - len(owned_core_in_pool))
                    is_single_bridge_cap = (phase in ("S3_BRIDGE", "S4_ROLLDOWN")) or (cur_lvl <= 6)
                    if is_single_bridge_cap:
                        needed_bridge_slots = min(needed_bridge_slots, 1)
                    can_export_bridges = (
                        not is_single_bridge_cap
                        or ((len(owned_core_in_pool) + 1 >= req_u) and (cur_lvl >= req_u))
                    )
                    urgent = (cur_u < req_u) and can_export_bridges
                    if can_export_bridges and needed_bridge_slots > 0:
                        owned_bridges = [
                            bc
                            for bc in inferred_bridges
                            if bc not in comp_core_set and bc in owned_pool
                        ]
                        owned_bridges.sort(
                            key=lambda bc: (
                                0 if bc in board_keys else 1,
                                -max_star_total.get(bc, 1),
                                self._champ_cost(bc),
                                inferred_bridges.index(bc),
                            )
                        )
                        if len(owned_bridges) < needed_bridge_slots and deficit > 0:
                            missing_bridges = [
                                bc
                                for bc in inferred_bridges
                                if bc not in comp_core_set and bc not in owned_pool
                            ]
                            missing_bridges.sort(key=lambda bc: (self._champ_cost(bc), inferred_bridges.index(bc)))
                            mission_bridges = owned_bridges + missing_bridges
                        else:
                            # M13 + Single-Bridge Cap: Once deficit == 0 or we already own needed_bridge_slots,
                            # protect ONLY needed_bridge_slots (at most 1 during slow-roll / Lv<=6) so surplus bridges are freed!
                            mission_bridges = owned_bridges[:needed_bridge_slots]
                        for bc in mission_bridges:
                            if bc not in bridge_champs_active:
                                bridge_champs_active.append(bc)
                    else:
                        mission_bridges = []
                        bridge_deficit = 0
                else:
                    mission_bridges = []
                    if not in_min_window:
                        progress_text = f"Chờ {_fmt_stage_tuple(min_stage)} ({cur_u}/{req_u})"

            elif m_type == "hold_gold":
                req_g = max(1, min_gold or 85)
                req_lvl = max(1, min_level or 8)
                safe_hp = max(35, min_hp)
                in_late_window = cur_lvl >= req_lvl
                is_safe = hp >= safe_hp
                if in_late_window and is_safe:
                    hold_gold_target = max(hold_gold_target, req_g)
                    progress_text = f"{gold}/{req_g}g (giữ vàng mở {self._champ_name(ck)})"
                    urgent = gold < req_g
                elif not in_late_window:
                    progress_text = f"Chờ Lv{req_lvl}+ (giữ {req_g}g)"
                    urgent = False
                else:
                    progress_text = f"HP thấp ({hp}<{safe_hp}) → ưu tiên giữ máu"
                    urgent = False
            else:
                progress_text = "Chưa mở khóa"

            missions.append(
                UnlockMission(
                    mission_id=m_id,
                    champ_key=ck,
                    mission_type=m_type,
                    desc_vi=desc_vi,
                    completed=False,
                    progress_text=progress_text,
                    bridge_champs=mission_bridges,
                    target_trait_champs=raw_trait_champs,
                    target_unit=target_unit,
                    min_star=min_star,
                    min_items=min_items,
                    required_rolls=required_rolls,
                    min_gold=min_gold,
                    urgent=urgent,
                    max_stage=max_stage,
                    bridge_deficit=bridge_deficit,
                )
            )

        # For non-Tier-S MetaTFT comps, surface lightweight unlock reminders from ChampionInfo.unlock_rule
        if bp is None and self.db is not None and getattr(self.db, "champions", None):
            for ck in _dedup_keys(comp.champs):
                ch = self.db.champions.get(ck)
                rule = str(getattr(ch, "unlock_rule", "") or "").strip() if ch is not None else ""
                if not rule:
                    continue
                is_done = ck in unlocked_or_owned
                missions.append(
                    UnlockMission(
                        mission_id=f"auto_unlock_{ck}",
                        champ_key=ck,
                        mission_type="field_bridge_units",
                        desc_vi=f"Mở khóa {self._champ_name(ck)}: {rule}",
                        completed=is_done,
                        progress_text="Đã mở khóa ✓" if is_done else "Chưa mở khóa",
                        urgent=False,
                    )
                )

        return missions, pending_unlock_rolls, hold_gold_target, bridge_champs_active

    def _build_step_positioning(
        self,
        comp: MetaComp,
        bp: Optional[Dict[str, Any]],
        active_board_targets: List[str],
        cur_lvl: int,
        missed_seraphine: bool,
    ) -> Dict[Tuple[int, int], str]:
        """Build collision-free, role-legal step_positioning strictly filtered to active_board_targets."""
        if not active_board_targets:
            return {}
        allowed = set(active_board_targets)
        pos_candidates: Dict[str, List[Tuple[int, int]]] = {ck: [] for ck in active_board_targets}

        def _add_rc(ck: str, rc: Tuple[int, int]) -> None:
            if ck not in allowed:
                return
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r <= 3 and 0 <= c <= 6):
                return
            if not self._is_row_legal_for_champ(ck, r):
                return
            if (r, c) not in pos_candidates[ck]:
                pos_candidates[ck].append((r, c))

        # 1) Curated Tier S pro_hex_hints (highest priority!)
        if bp is not None and isinstance(bp.get("pro_hex_hints"), dict):
            for rc, raw_ck in bp["pro_hex_hints"].items():
                if isinstance(rc, (tuple, list)) and len(rc) == 2:
                    ck = normalize_champ_key(str(raw_ck))
                    _add_rc(ck, (int(rc[0]), int(rc[1])))

        # 2) Best-matching pro_variation for current level (and Renata variant if missed_seraphine!)
        pro_vars: List[Dict[str, Any]] = getattr(comp, "pro_variations", None) or []
        if pro_vars:
            ranked_vars = sorted(
                [v for v in pro_vars if isinstance(v.get("unit_positions"), dict) and v["unit_positions"]],
                key=lambda v: (
                    1 if (missed_seraphine == ("renata" in str(v.get("title") or "").lower())) else 0,
                    -abs(int(v.get("level") or len(v["unit_positions"])) - cur_lvl),
                    len(set(_dedup_keys(v["unit_positions"].values())) & allowed),
                ),
                reverse=True,
            )
            for v in ranked_vars[:2]:
                for rc, raw_ck in (v.get("unit_positions") or {}).items():
                    if isinstance(rc, (tuple, list)) and len(rc) == 2:
                        _add_rc(normalize_champ_key(str(raw_ck)), (int(rc[0]), int(rc[1])))

        # 3) comp.pro_positioning
        for rc, raw_ck in (getattr(comp, "pro_positioning", None) or {}).items():
            if isinstance(rc, (tuple, list)) and len(rc) == 2:
                _add_rc(normalize_champ_key(str(raw_ck)), (int(rc[0]), int(rc[1])))

        # 4) comp.positioning heatmap ranked list
        for raw_ck, rc_list in (getattr(comp, "positioning", None) or {}).items():
            ck = normalize_champ_key(str(raw_ck))
            if ck not in allowed:
                continue
            for rc in rc_list or ():
                if isinstance(rc, (tuple, list)) and len(rc) == 2:
                    _add_rc(ck, (int(rc[0]), int(rc[1])))

        assigned = assign_unique_board_slots(pos_candidates, active_board_targets, db=self.db)
        return {rc: ck for rc, ck in assigned.items() if ck in allowed}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_step_guide(
        self,
        comp: Optional[MetaComp],
        state_dict: Dict[str, Any],
        target_champs: Optional[List[str]] = None,
        live_players: Optional[List[Any]] = None,
    ) -> Optional[ActiveStepGuide]:
        """Compute live executable ActiveStepGuide for the active comp and match state."""
        _ = live_players  # Reserved for future contest-aware adjustments
        if comp is None:
            return None

        st = state_dict or {}
        stage_tuple = _parse_stage_tuple(st.get("stage", "2-1"))
        s_num, r_num = stage_tuple
        cur_lvl = max(1, min(10, int(st.get("level") or 4)))
        hp = int(st.get("hp") if st.get("hp") is not None else 100)
        gold = int(st.get("gold") or 0)
        stage2_rerolls = max(0, int(st.get("stage2_rerolls") or 0))

        (
            copies_total,
            max_star_total,
            board_max_star,
            board_item_counts,
            board_max_unit_items,
            board_keys,
            bench_keys,
            shop_keys,
            unlocked_keys,
        ) = self._extract_state_inventory(st)
        unlocked_or_owned = unlocked_keys | board_keys | bench_keys
        # Idle / lobby preview (stage 1-1, level 1, empty board & bench): show full Lv4 Stage 2 opener preview
        if stage_tuple <= (1, 1) and cur_lvl <= 1 and not board_keys and not bench_keys:
            cur_lvl = 4

        bp = self._fetch_blueprint(comp)
        is_tier_s = bp is not None
        tier_s_rank = int(bp.get("tier_s_rank") or 0) if bp is not None else int(getattr(comp, "tier_s_rank", 0) or 0)
        comp_id = (
            str(bp.get("cluster_key") or comp.cluster_key or comp.title)
            if bp is not None
            else str(comp.cluster_key or normalize_champ_key(comp.title) or "custom")
        )
        comp_title = str((bp.get("title_vi") if bp else "") or comp.title or comp_id)
        play_style = str(bp.get("play_style") or "") if bp is not None else self._infer_generic_play_style(comp, target_champs)
        if not play_style:
            play_style = self._infer_generic_play_style(comp, target_champs)

        # Seraphine missed-unlock escape for 431005 (Bodyguard Jax)
        missed_seraphine = bool(
            comp_id == "431005"
            and stage_tuple >= (2, 5)
            and "seraphine" not in unlocked_or_owned
        )

        dual_roll_levels = self._compute_dual_roll_levels(comp, bp, play_style)
        primary_roll_lvl = dual_roll_levels[0] if dual_roll_levels else 8
        secondary_roll_lvl = dual_roll_levels[1] if len(dual_roll_levels) >= 2 else primary_roll_lvl
        is_reroll_comp = primary_roll_lvl <= 7
        is_dual_roll = len(dual_roll_levels) >= 2

        level_timings = self._resolve_level_timings(comp, bp, play_style)
        mandatory_3stars, optional_3stars, min_3star_count = self._resolve_star_targets(
            comp, bp, dual_roll_levels, copies_total, missed_seraphine, cur_lvl=cur_lvl
        )

        # Evaluate 3★ / stabilization progress (synchronized 1:1 with planners.is_board_stabilized — M10)
        total_3stars = sum(1 for st_v in max_star_total.values() if st_v >= 3)
        all_mandatory_hit = bool(mandatory_3stars) and all(
            max_star_total.get(ck, 0) >= 3 for ck in mandatory_3stars
        )
        required_3star_cnt = max(len(mandatory_3stars), min_3star_count) if mandatory_3stars else 0
        if is_reroll_comp:
            roll_core_stabilized = bool(
                all_mandatory_hit and total_3stars >= required_3star_cnt
            )
            # Stage 5 low-HP (hp <= 28) escape valves matching is_board_stabilized() for 431005 & 431000
            if (
                (comp_id == "431005" or (bp is not None and bool(bp.get("require_superstar_4x3star", False))))
                and not roll_core_stabilized
                and hp <= 28
                and s_num >= 5
                and total_3stars >= 3
            ):
                roll_core_stabilized = True
            if (
                comp_id == "431000"
                and not roll_core_stabilized
                and hp <= 28
                and s_num >= 5
                and total_3stars >= 2
            ):
                roll_core_stabilized = True
            if (
                comp_id == "431000"
                and not roll_core_stabilized
                and max_star_total.get("ashe", 0) >= 3
                and max_star_total.get("annie", 0) >= 3
                and (
                    stage_tuple >= (5, 1)
                    or (stage_tuple >= (4, 5) and "lulu" not in unlocked_or_owned)
                )
            ):
                roll_core_stabilized = True
            if is_dual_roll and bp is not None and bp.get("lvl6_3stars"):
                lvl6_stars = _dedup_keys(bp["lvl6_3stars"])
                # Match 431010 is_board_stabilized(): Lv6->7 at >= 4-5 when primary carry (qiyana) is 3★ even if gragas is 2★
                tier1_3stars_done = bool(lvl6_stars) and (
                    all(max_star_total.get(c, 0) >= 3 for c in lvl6_stars)
                    or (max_star_total.get(lvl6_stars[0], 0) >= 3 and stage_tuple >= (4, 5))
                )
            else:
                tier1_3stars_done = roll_core_stabilized
            if is_dual_roll and cur_lvl >= secondary_roll_lvl and not roll_core_stabilized:
                if stage_tuple >= (5, 5) or hp <= 30:
                    roll_core_stabilized = True
                elif bp is not None and bp.get("lvl7_3stars"):
                    lvl7_stars = _dedup_keys(bp["lvl7_3stars"])
                    if lvl7_stars:
                        lv7_main = lvl7_stars[0]
                        lv7_opt = lvl7_stars[1] if len(lvl7_stars) > 1 else ""
                        if max_star_total.get(lv7_main, 0) >= 3 and not (
                            lv7_opt and copies_total.get(lv7_opt, 0) >= 6 and max_star_total.get(lv7_opt, 0) < 3
                        ):
                            roll_core_stabilized = True
        else:
            # Fast 8 / Fast 9 stabilization aligned with is_board_stabilized(): carries_2star + board_2star_ratio + hp >= 42
            raw_b_stab = st.get("board") or {}
            b_vals_stab = (
                list(raw_b_stab.values())
                if isinstance(raw_b_stab, dict)
                else (list(raw_b_stab) if isinstance(raw_b_stab, list) else [])
            )
            if b_vals_stab:
                b_2s_cnt = 0
                for u_b in b_vals_stab:
                    st_b = int(
                        (u_b.get("star") or u_b.get("tier") or 1)
                        if isinstance(u_b, dict)
                        else (getattr(u_b, "star", 1) or 1)
                    )
                    if st_b >= 2:
                        b_2s_cnt += 1
                board_2star_ratio = b_2s_cnt / float(len(b_vals_stab))
            else:
                board_2star_ratio = 0.0

            comp_champs_src = _dedup_keys(target_champs or comp.champs)
            ps_low = (play_style or "Fast 8").lower()
            item_carry_keys = _dedup_keys((comp.items or {}).keys())
            if cur_lvl == 8 and "9" not in ps_low:
                item_carry_keys.sort(
                    key=lambda ck: (1 if self._champ_cost(ck) <= 4 else 0, self._champ_cost(ck)),
                    reverse=True,
                )
            else:
                item_carry_keys.sort(key=self._champ_cost, reverse=True)
            core_carries = item_carry_keys[:2]
            if len(core_carries) < 2:
                cand_le4 = [ck for ck in comp_champs_src if ck not in core_carries and self._champ_cost(ck) <= 4]
                cand_le4.sort(key=self._champ_cost, reverse=True)
                for ck in cand_le4:
                    core_carries.append(ck)
                    if len(core_carries) >= 2:
                        break
            if not core_carries:
                core_carries = sorted(comp_champs_src, key=self._champ_cost, reverse=True)[:2]

            carries_2star = sum(1 for ck in core_carries if board_max_star.get(ck, 0) >= 2)
            target_set_stab = set(comp_champs_src)
            on_board_targets = len(board_keys & target_set_stab)
            target_cov = on_board_targets / float(max(1, min(len(target_set_stab), cur_lvl)))
            hp_ok = hp >= 42
            power_ok = (
                (carries_2star >= 2 and board_2star_ratio >= 0.625)
                or (carries_2star >= 1 and board_2star_ratio >= 0.625 and target_cov >= 0.70)
            )
            roll_core_stabilized = bool(cur_lvl >= primary_roll_lvl and hp_ok and power_ok)
            tier1_3stars_done = roll_core_stabilized

        # Determine exact 4-Stage Phase & Vietnamese label
        if s_num <= 2:
            phase = "S2_OPENER"
            phase_label_vi = "S2 Mở Bài (Lv4-5)" if cur_lvl <= 5 else f"S2 Mở Bài (Lv{cur_lvl})"
        elif (
            (is_reroll_comp and cur_lvl >= 8)
            or (s_num >= 5 and cur_lvl >= 8)
            or (s_num >= 5 and cur_lvl >= 7 and roll_core_stabilized)
            or (not is_reroll_comp and cur_lvl >= 9)
        ):
            phase = "S5_CAPOUT"
            phase_label_vi = "S5 Cap-Out (Lv8-10)"
        elif s_num == 3:
            if is_reroll_comp and cur_lvl >= primary_roll_lvl and not is_dual_roll:
                phase = "S3_BRIDGE"
                phase_label_vi = f"S3 Slow-Roll Lv{primary_roll_lvl}"
            elif is_reroll_comp and cur_lvl >= primary_roll_lvl and is_dual_roll:
                phase = "S3_BRIDGE"
                phase_label_vi = f"S3 Slow-Roll Lv{primary_roll_lvl}"
            elif is_reroll_comp:
                phase = "S3_BRIDGE"
                phase_label_vi = f"S3 Cầu Nối → Lv{primary_roll_lvl}"
            else:
                phase = "S3_BRIDGE"
                phase_label_vi = f"S3 Cầu Nối (Lv{cur_lvl}→{primary_roll_lvl})"
        else:
            # Stage 4, or Stage 5+ while still rolling below cap-out
            phase = "S4_ROLLDOWN"
            if is_dual_roll and (cur_lvl >= secondary_roll_lvl or tier1_3stars_done):
                phase_label_vi = f"S4 Roll Tầng 2 (Lv{secondary_roll_lvl})"
            elif is_reroll_comp:
                phase_label_vi = f"S4 Slow-Roll Lv{cur_lvl if cur_lvl in dual_roll_levels else primary_roll_lvl}"
            else:
                phase_label_vi = f"S4 Roll-Down Lv{primary_roll_lvl}"

        # Evaluate unlock missions against live state
        (
            active_unlock_missions,
            pending_unlock_rolls,
            hold_gold_target,
            unlock_bridge_champs,
        ) = self._evaluate_unlock_missions(
            comp=comp,
            bp=bp,
            stage_tuple=stage_tuple,
            cur_lvl=cur_lvl,
            hp=hp,
            gold=gold,
            stage2_rerolls=stage2_rerolls,
            board_keys=board_keys,
            bench_keys=bench_keys,
            unlocked_keys=unlocked_keys,
            board_max_star=board_max_star,
            board_item_counts=board_item_counts,
            board_max_unit_items=board_max_unit_items,
            max_star_total=max_star_total,
            phase=phase,
        )

        # Stage 2 XP suppression (curated Tier S Lv6 reroll & Seraphine 4-roll window)
        suppress_stage2_xp = bool(
            s_num <= 2
            and (
                pending_unlock_rolls > 0
                or (bp is not None and bool(bp.get("suppress_stage2_xp", False)))
                or (is_reroll_comp and primary_roll_lvl <= 6)
            )
        )

        # Target level & timing string (e.g. "Lv6 @ 3-2", "Lv7 @ 4-5", "Lv8 @ 5-6")
        if cur_lvl < primary_roll_lvl:
            if is_reroll_comp:
                target_level = primary_roll_lvl
            else:
                target_level = min(primary_roll_lvl, max(cur_lvl + 1, 6 if s_num == 3 else (5 if s_num <= 2 else primary_roll_lvl)))
            t_st = level_timings.get(target_level)
            target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
        elif cur_lvl == primary_roll_lvl:
            if is_dual_roll:
                if tier1_3stars_done:
                    target_level = secondary_roll_lvl
                    t_st = level_timings.get(secondary_roll_lvl)
                    target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
                else:
                    target_level = primary_roll_lvl
                    t_st = level_timings.get(primary_roll_lvl)
                    target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
            elif roll_core_stabilized:
                target_level = min(10, cur_lvl + 1)
                t_st = level_timings.get(target_level)
                target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
            else:
                target_level = primary_roll_lvl
                t_st = level_timings.get(primary_roll_lvl)
                target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
        elif is_dual_roll and cur_lvl == secondary_roll_lvl and not roll_core_stabilized:
            target_level = secondary_roll_lvl
            t_st = level_timings.get(secondary_roll_lvl)
            target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level}"
        else:
            target_level = min(10, cur_lvl + 1)
            t_st = level_timings.get(target_level)
            target_level_timing = f"Lv{target_level} @ {_fmt_stage_tuple(t_st)}" if t_st else f"Lv{target_level} Cap-Out"

        # Exact active_board_targets for current level & next_level_adds for cur_lvl + 1
        active_board_targets = self._line_for_level(
            comp=comp,
            bp=bp,
            comp_id=comp_id,
            level=cur_lvl,
            stage_tuple=stage_tuple,
            board_keys=board_keys,
            bench_keys=bench_keys,
            shop_keys=shop_keys,
            unlocked_or_owned=unlocked_or_owned,
            missed_seraphine=missed_seraphine,
            target_champs=target_champs,
            allow_lock=True,
        )
        next_level_adds: List[str] = []
        if cur_lvl < 10:
            next_line = self._line_for_level(
                comp=comp,
                bp=bp,
                comp_id=comp_id,
                level=cur_lvl + 1,
                stage_tuple=stage_tuple,
                board_keys=board_keys,
                bench_keys=bench_keys,
                shop_keys=shop_keys,
                unlocked_or_owned=unlocked_or_owned,
                missed_seraphine=missed_seraphine,
                target_champs=target_champs,
                allow_lock=False,
            )
            active_set = set(active_board_targets)
            next_level_adds = [ck for ck in next_line if ck not in active_set]

        # Cap targets (Lv7–10 additions)
        cap_targets: List[str] = []
        if bp is not None and isinstance(bp.get("cap_additions"), dict):
            for c_lvl in (7, 8, 9, 10):
                for ck in _dedup_keys(bp["cap_additions"].get(c_lvl) or []):
                    if ck not in cap_targets:
                        cap_targets.append(ck)
        else:
            lv6_base = set(
                self._line_for_level(
                    comp=comp,
                    bp=None,
                    comp_id=comp_id,
                    level=6,
                    stage_tuple=(3, 2),
                    board_keys=board_keys,
                    bench_keys=bench_keys,
                    shop_keys=shop_keys,
                    unlocked_or_owned=unlocked_or_owned,
                    missed_seraphine=False,
                    target_champs=target_champs,
                    allow_lock=False,
                )
            )
            cap_opts: Dict[int, List[Dict[str, Any]]] = getattr(comp, "cap_options", None) or {}
            for c_lvl in (7, 8, 9, 10):
                for opt in (cap_opts.get(c_lvl) or cap_opts.get(str(c_lvl)) or [])[:2]:  # type: ignore[arg-type]
                    for ck in _dedup_keys(opt.get("champs") or []):
                        if ck not in lv6_base and ck not in cap_targets:
                            cap_targets.append(ck)
            for ck in _dedup_keys(comp.champs):
                if self._champ_cost(ck) >= 4 and ck not in lv6_base and ck not in cap_targets:
                    cap_targets.append(ck)

        # Item holder map, avoid items & built-in anti-heal
        item_holder_map: Dict[str, List[str]] = {}
        avoid_items: Dict[str, List[str]] = {}
        built_in_anti_heal_champs: List[str] = []
        if bp is not None:
            for carry_raw, holders_raw in (bp.get("item_holders") or {}).items():
                ck = normalize_champ_key(str(carry_raw))
                hs = _dedup_keys(holders_raw or [])
                if ck and hs:
                    item_holder_map[ck] = hs
            for ch_raw, av_raw in (bp.get("avoid_items") or {}).items():
                ck = normalize_champ_key(str(ch_raw))
                avs = _dedup_keys(av_raw or [], normalize_fn=normalize_item_key)
                if ck and avs:
                    avoid_items[ck] = avs
            built_in_anti_heal_champs = _dedup_keys(bp.get("built_in_anti_heal_champs") or [])

        # Carry replacements (e.g. 431005 Renata Escape transfers Seraphine's AP BIS directly to Renata Glasc)
        carry_replacements: Dict[str, str] = {"seraphine": "renataglasc"} if missed_seraphine else {}

        # Retire units: opener / bridge / item-holder units no longer needed
        active_set = set(active_board_targets)
        keep_set = active_set | set(unlock_bridge_champs) | set(cap_targets) | set(mandatory_3stars) | set(next_level_adds)
        retire_candidates: List[str] = []
        if bp is not None:
            for pre_list in (bp.get("stage_boards_pre_unlock") or {}).values():
                retire_candidates.extend(_dedup_keys(pre_list or []))
            for holders in item_holder_map.values():
                retire_candidates.extend(holders)
        for m in active_unlock_missions:
            if m.completed:
                retire_candidates.extend(m.bridge_champs)
        if missed_seraphine:
            retire_candidates.append("seraphine")
            if cur_lvl >= 7:
                retire_candidates.append("syndra")
            renata_owned = ("renataglasc" in (board_keys | bench_keys)) or ("renata" in (board_keys | bench_keys))
            retire_seraphine_holders = renata_owned or phase in ("S4_ROLLDOWN", "S5_CAPOUT")
            ser_holders = item_holder_map.pop("seraphine", [])
            if retire_seraphine_holders:
                for h_ck in ("ziggs", "ahri"):
                    if h_ck not in retire_candidates:
                        retire_candidates.append(h_ck)
                for k_hm in list(item_holder_map.keys()):
                    cleaned_h = [h for h in item_holder_map[k_hm] if h not in ("ziggs", "ahri")]
                    if cleaned_h:
                        item_holder_map[k_hm] = cleaned_h
                    else:
                        item_holder_map.pop(k_hm, None)
            elif ser_holders:
                remapped_h = [h for h in ser_holders if h != "seraphine"]
                if remapped_h:
                    item_holder_map["renataglasc"] = remapped_h
        retire_units: List[str] = []
        for rc_ck in _dedup_keys(retire_candidates):
            if rc_ck not in keep_set and rc_ck not in retire_units:
                retire_units.append(rc_ck)

        # Bench hold targets: unfinished mandatory 3★, core 2★ upgrades, next_level_adds, ahead optional 3★
        bench_hold_targets: List[str] = []

        def _add_bench_hold(ck: str) -> None:
            if ck and ck not in bench_hold_targets and max_star_total.get(ck, 0) < 3:
                bench_hold_targets.append(ck)

        for ck in mandatory_3stars:
            _add_bench_hold(ck)
        for ck in active_board_targets:
            if max_star_total.get(ck, 0) < 2:
                _add_bench_hold(ck)
        for ck in next_level_adds:
            if max_star_total.get(ck, 0) < 2:
                _add_bench_hold(ck)
        for ck in optional_3stars:
            if copies_total.get(ck, 0) >= 2 or phase in ("S3_BRIDGE", "S4_ROLLDOWN"):
                _add_bench_hold(ck)

        # Stage-appropriate Ghost Board positioning strictly filtered to active_board_targets
        step_positioning = self._build_step_positioning(
            comp=comp,
            bp=bp,
            active_board_targets=active_board_targets,
            cur_lvl=cur_lvl,
            missed_seraphine=missed_seraphine,
        )

        # Crisp 1-line live coaching directive (Vietnamese)
        pending_3stars = [ck for ck in mandatory_3stars if max_star_total.get(ck, 0) < 3]
        urgent_mission = next((m for m in active_unlock_missions if not m.completed and m.urgent), None)

        if missed_seraphine:
            summary_vi = (
                f"⚠ Lỡ mở khóa Seraphine trước 2-4 → chuyển Renata + Syndra flex cùng Jax/Nasus | {target_level_timing}"
            )
        elif pending_unlock_rolls > 0:
            summary_vi = (
                f"🎯 Roll thêm {pending_unlock_rolls} lần trước 2-4 để mở khóa Seraphine (KHÔNG mua XP) | {phase_label_vi}"
            )
        elif hold_gold_target > 0:
            add_txt = ", ".join(self._champ_name(c) for c in (next_level_adds or cap_targets)[:2])
            summary_vi = (
                f"💰 Giữ {gold}/{hold_gold_target}g mở khóa Pyke | {phase_label_vi}"
                + (f" → +{add_txt}" if add_txt else "")
            )
        elif urgent_mission is not None:
            summary_vi = f"🔓 {urgent_mission.desc_vi} ({urgent_mission.progress_text}) | {target_level_timing}"
        elif phase in ("S3_BRIDGE", "S4_ROLLDOWN") and pending_3stars:
            stars_txt = ", ".join(self._champ_name(c) for c in pending_3stars[:4])
            summary_vi = f"{phase_label_vi}: slow-roll 3★ {stars_txt} | Mốc {target_level_timing}"
        elif phase == "S5_CAPOUT":
            add_txt = ", ".join(self._champ_name(c) for c in (next_level_adds or cap_targets)[:2])
            summary_vi = (
                f"{phase_label_vi}: đẩy {target_level_timing}"
                + (f", kẹp thêm {add_txt}" if add_txt else "")
            )
        else:
            core_txt = ", ".join(self._champ_name(c) for c in active_board_targets[:4])
            summary_vi = f"{phase_label_vi}: giữ khung {core_txt} | Mốc {target_level_timing}"

        return ActiveStepGuide(
            comp_id=comp_id,
            comp_title=comp_title,
            is_tier_s=is_tier_s,
            tier_s_rank=tier_s_rank,
            phase=phase,
            phase_label_vi=phase_label_vi,
            current_level=cur_lvl,
            target_level=target_level,
            target_level_timing=target_level_timing,
            active_board_targets=active_board_targets,
            bench_hold_targets=bench_hold_targets,
            unlock_bridge_champs=unlock_bridge_champs,
            cap_targets=cap_targets,
            retire_units=retire_units,
            next_level_adds=next_level_adds,
            item_holder_map=item_holder_map,
            avoid_items=avoid_items,
            built_in_anti_heal_champs=built_in_anti_heal_champs,
            mandatory_3stars=mandatory_3stars,
            optional_3stars=optional_3stars,
            min_3star_count=min_3star_count,
            dual_roll_levels=dual_roll_levels,
            pending_unlock_rolls=pending_unlock_rolls,
            suppress_stage2_xp=suppress_stage2_xp,
            hold_gold_target=hold_gold_target,
            active_unlock_missions=active_unlock_missions,
            step_positioning=step_positioning,
            carry_replacements=carry_replacements,
            summary_vi=summary_vi,
        )
