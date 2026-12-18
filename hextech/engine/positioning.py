"""Challenger Set 19 Positioning Engine: odd-r hex geometry, lobby threats, 20 positioning augments, item auras, 2-opt solver & cycle-optimal swap planner."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    RANGE_EXTENDER_ITEMS,
    classify_champion_role,
    classify_positioning_archetype,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from ..data.metatft_sync import MetaComp, MetaTFTDatabase

BOARD_ROWS = 4
BOARD_COLS = 7
ALL_BOARD_HEXES: Tuple[Tuple[int, int], ...] = tuple(
    (r, c) for r in range(BOARD_ROWS) for c in range(BOARD_COLS)
)

# ---------------------------------------------------------------------------
# 1. Exact Odd-R Hex Geometry (verified against vision/auto_roi.py:359-372)
#    Even rows (0, 2) are shifted LEFT; odd rows (1, 3) are shifted RIGHT +0.5.
# ---------------------------------------------------------------------------
def hex_to_cube(rc: Tuple[int, int]) -> Tuple[int, int, int]:
    """Convert odd-r board coordinate (row, col) to axial/cube (q, r, s)."""
    r, c = int(rc[0]), int(rc[1])
    q = c - (r - (r & 1)) // 2
    s = -q - r
    return (q, r, s)


def _compute_hex_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    qa, ra, sa = hex_to_cube(a)
    qb, rb, sb = hex_to_cube(b)
    return max(abs(qa - qb), abs(ra - rb), abs(sa - sb))


def _compute_hex_neighbors(rc: Tuple[int, int]) -> Tuple[Tuple[int, int], ...]:
    r, c = int(rc[0]), int(rc[1])
    if (r & 1) == 0:
        deltas = ((0, -1), (0, 1), (-1, -1), (-1, 0), (1, -1), (1, 0))
    else:
        deltas = ((0, -1), (0, 1), (-1, 0), (-1, 1), (1, 0), (1, 1))
    out: List[Tuple[int, int]] = []
    for dr, dc in deltas:
        nr, nc = r + dr, c + dc
        if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLS:
            out.append((nr, nc))
    return tuple(out)


_DIST_MATRIX: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {
    (a, b): _compute_hex_distance(a, b)
    for a in ALL_BOARD_HEXES
    for b in ALL_BOARD_HEXES
}
_NEIGHBORS_MAP: Dict[Tuple[int, int], Tuple[Tuple[int, int], ...]] = {
    rc: _compute_hex_neighbors(rc) for rc in ALL_BOARD_HEXES
}
_HEX_ROW: Tuple[int, ...] = tuple(r for r, _ in ALL_BOARD_HEXES)
_HEX_COL: Tuple[int, ...] = tuple(c for _, c in ALL_BOARD_HEXES)
_DIST_28: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(_compute_hex_distance(a, b) for b in ALL_BOARD_HEXES)
    for a in ALL_BOARD_HEXES
)


def hex_distance(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Return exact odd-r hex distance between two board cells (row, col)."""
    d = _DIST_MATRIX.get((a, b))
    if d is not None:
        return d
    return _compute_hex_distance(a, b)


def hex_neighbors(rc: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Return all in-bounds odd-r adjacent hexes (distance == 1) on the 4x7 TFT board."""
    cached = _NEIGHBORS_MAP.get(rc)
    if cached is not None:
        return list(cached)
    return list(_compute_hex_neighbors(rc))


# ---------------------------------------------------------------------------
# 2. Set 19 Tactical Constants
# ---------------------------------------------------------------------------
SET19_ASSASSIN_DIVERS: Set[str] = {
    "evelynn",
    "briar",
    "locke",
    "akali",
    "pyke",
    "rakan",
    "kayn",
}
SET19_CORNER_SNIPERS: Set[str] = {
    "thresh",
    "zoe",
    "elise",
    "galio",
    "syndra",
    "janna",
}
SET19_AOE_THREATS: Set[str] = {
    "ahri",
    "karthus",
    "mel",
    "taliyah",
    "teemo",
    "missfortune",
    "sona",
    "baronnashor",
    "ziggs",
    "alune",
    "lux",
    "jinx",
    "syndra",
    "seraphine",
    "aurora",
}

_IONIC_ITEMS: Set[str] = {"ionicspark", "ionicsparkradiant"}
_EVENSHROUD_ITEMS: Set[str] = {"spectralgauntlet", "evenshroudradiant", "spectralgauntletradiant"}
_GARGOYLE_ITEMS: Set[str] = {"gargoylestoneplate", "gargoylestoneplateradiant"}
_CENTER_TANK_ITEMS: Set[str] = {
    "gargoylestoneplate",
    "gargoylestoneplateradiant",
    "sunfirecape",
    "sunfirecaperadiant",
    "bramblevest",
    "bramblevestradiant",
    "aegisofdawn",
    "aegisofdusk",
    "crownguard",
    "crownguardradiant",
    "warmogsarmor",
    "warmogsarmorradiant",
    "dragonsclaw",
    "dragonsclawradiant",
    "steadfastheart",
    "protectorsvow",
    "spiritvisage",
}
_ROW_AURA_ITEMS: Set[str] = {
    "zekesherald",
    "chaliceofpower",
    "bansheesveil",
    "bansheesclaw",
    "locketoftheironsolari",
}
_CLUMP_AURA_ITEMS: Set[str] = {"randuinsomen"}
_ISOLATION_ITEMS: Set[str] = {"hullcrusher"}
_SNIPER_ITEMS: Set[str] = {"snipersfocus"}

# Verified Strange Duet disjoint odd-r pair pools (internal hex_distance == 1)
_DUET_FRONT_PAIRS: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((0, 3), (0, 4)),
    ((0, 0), (0, 1)),
    ((0, 6), (1, 6)),
    ((0, 5), (0, 6)),
    ((1, 0), (1, 1)),
    ((1, 3), (1, 4)),
    ((1, 5), (1, 6)),
)
_DUET_BACK_PAIRS_RIGHT: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((3, 5), (3, 6)),
    ((3, 2), (3, 3)),
    ((2, 0), (3, 0)),
    ((3, 0), (3, 1)),
    ((3, 3), (3, 4)),
    ((3, 6), (2, 6)),
)
_DUET_BACK_PAIRS_LEFT: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((3, 0), (3, 1)),
    ((3, 3), (3, 4)),
    ((3, 6), (2, 6)),
    ((3, 5), (3, 6)),
    ((3, 2), (3, 3)),
    ((2, 0), (3, 0)),
)
_DUET_MIXED_PAIRS: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((1, 0), (2, 0)),
    ((1, 6), (2, 6)),
    ((1, 2), (2, 2)),
    ((1, 4), (2, 4)),
)
_DUET_OVERFLOW_FRONT_PAIRS: Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...] = (
    ((2, 0), (2, 1)),
    ((2, 3), (2, 4)),
    ((2, 5), (2, 6)),
)

HARD_ILLEGAL_PENALTY: float = -1_000_000.0


# ---------------------------------------------------------------------------
# 3. Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class BoardUnitSpec:
    """Normalized board unit metadata consumed by PositioningEngine."""

    unit_id: str
    key: str
    star: int = 1
    cost: int = 1
    role: str = "ad"
    archetype: str = "backline_carry"
    attack_range: int = 4
    items: Tuple[str, ...] = ()
    traits: Tuple[str, ...] = ()
    current_rc: Optional[Tuple[int, int]] = None
    is_primary_carry: bool = False
    is_main_tank: bool = False
    priority_score: float = 0.0

    def __post_init__(self) -> None:
        self.key = normalize_champ_key(self.key) or str(self.key or "").strip().lower()
        self.star = max(1, int(self.star or 1))
        self.cost = max(1, int(self.cost or 1))
        self.attack_range = max(1, int(self.attack_range or 1))
        self.items = tuple(
            ik for ik in (normalize_item_key(x) for x in (self.items or ())) if ik
        )
        self.traits = tuple(str(t) for t in (self.traits or ()) if t)
        if self.current_rc is not None:
            self.current_rc = (int(self.current_rc[0]), int(self.current_rc[1]))

    @property
    def canonical_sig(self) -> Tuple[str, int, Tuple[str, ...]]:
        """Identity key for canonical duplicate matching (0 redundant swaps)."""
        return (self.key, self.star, tuple(sorted(self.items)))

    @property
    def is_frontline_archetype(self) -> bool:
        return self.archetype in ("tank", "bruiser", "assassin_diver", "midrange") or self.attack_range <= 2

    @property
    def is_ranged_archetype(self) -> bool:
        return not self.is_frontline_archetype


@dataclass
class LobbyThreatProfile:
    """Aggregated opponent threat signals weighted by matchmaking next_opp_prob."""

    assassin_threat: float = 0.0
    corner_sniper_threat: float = 0.0
    aoe_threat: float = 0.0
    enemy_carry_side: str = "center"  # 'left' | 'right' | 'center'
    enemy_carry_col: int = 3
    top_threat_names: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class PositioningPlan:
    """Solved Challenger board layout with metadata and exact swap evaluation hooks."""

    assignments: Dict[Tuple[int, int], str] = field(default_factory=dict)
    unit_assignments: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    unit_specs: Dict[str, BoardUnitSpec] = field(default_factory=dict)
    score: float = 0.0
    carry_corner: Tuple[int, int] = (3, 6)
    threat_profile: LobbyThreatProfile = field(default_factory=LobbyThreatProfile)
    active_rules: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    solve_time_ms: float = 0.0
    _score_eval: Optional[Callable[[Dict[Tuple[int, int], BoardUnitSpec]], float]] = field(
        default=None, repr=False, compare=False
    )

    @property
    def board_map(self) -> Dict[Tuple[int, int], str]:
        """Compatibility alias returning {(row, col): champ_key} board assignments."""
        return self.assignments


# ---------------------------------------------------------------------------
# 4. Internal Helpers
# ---------------------------------------------------------------------------
def _dir_flag(directives: Any, *names: str) -> bool:
    if directives is None:
        return False
    if isinstance(directives, dict):
        for n in names:
            if directives.get(n):
                return True
        return False
    for n in names:
        if getattr(directives, n, False):
            return True
    return False


def _parse_rc_key(raw_key: Any) -> Optional[Tuple[int, int]]:
    if isinstance(raw_key, (tuple, list)) and len(raw_key) == 2:
        r, c = int(raw_key[0]), int(raw_key[1])
        if 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS:
            return (r, c)
        return None
    if isinstance(raw_key, str) and "," in raw_key:
        parts = raw_key.split(",", 1)
        try:
            r, c = int(parts[0].strip()), int(parts[1].strip())
            if 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS:
                return (r, c)
        except ValueError:
            return None
    return None


def _is_unverified_unit(raw_v: Any) -> bool:
    """Return True when a board unit explicitly carries identity_verified=False."""
    if isinstance(raw_v, dict):
        return raw_v.get("identity_verified") is False
    if isinstance(raw_v, (str, BoardUnitSpec)):
        return False
    return getattr(raw_v, "identity_verified", True) is False


def _has_choreographer_trait(traits: Iterable[str]) -> bool:
    for t in traits:
        tl = strip_accents(str(t)).lower()
        if "choreographer" in tl or "bien dao" in tl:
            return True
    return False


def _is_row_hard_illegal(spec: BoardUnitSpec, row: int) -> bool:
    """Hard row legality invariant: melee/R2 NEVER Row 3; ranged R3+/R4+ NEVER Row 0."""
    if spec.archetype in ("tank", "bruiser", "assassin_diver", "midrange") or spec.attack_range <= 2:
        return row == 3
    if spec.attack_range >= 3 or spec.archetype in ("backline_carry", "backline_support"):
        return row == 0
    return False


def _is_row_legal_for_heatmap(spec: BoardUnitSpec, row: int, allow_r2_bodyguard: bool = False) -> bool:
    if _is_row_hard_illegal(spec, row):
        return False
    if spec.archetype == "tank":
        return row in (0, 1)
    if spec.archetype in ("bruiser", "assassin_diver"):
        if spec.attack_range == 2 or allow_r2_bodyguard:
            return row in (0, 1, 2)
        return row in (0, 1)
    if spec.archetype == "midrange":
        return row in (0, 1, 2)
    return row in (2, 3)


def _pairs_non_adjacent(
    pair_a: Tuple[Tuple[int, int], Tuple[int, int]],
    pair_b: Tuple[Tuple[int, int], Tuple[int, int]],
) -> bool:
    for ha in pair_a:
        for hb in pair_b:
            if _DIST_MATRIX[(ha, hb)] <= 1:
                return False
    return True


def _select_disjoint_pairs(
    n_front: int,
    n_back: int,
    n_mixed: int,
    anchor_col: int = 6,
    lock_right_corner: bool = False,
    blocked_hexes: Optional[Set[Tuple[int, int]]] = None,
) -> Optional[Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], List[Tuple[Tuple[int, int], Tuple[int, int]]], List[Tuple[Tuple[int, int], Tuple[int, int]]]]]:
    """Backtracking selector for mutually non-adjacent odd-r hex pairs (<= 6 pairs deep, <0.05ms)."""
    blocked = blocked_hexes or set()
    back_pool = [
        p for p in (_DUET_BACK_PAIRS_RIGHT if (lock_right_corner or anchor_col >= 4) else _DUET_BACK_PAIRS_LEFT)
        if p[0] not in blocked and p[1] not in blocked
    ]
    if lock_right_corner:
        # Prioritize pairs containing (3, 6) first
        back_pool.sort(key=lambda p: (0 if (3, 6) in p else 1))
    front_pool = [p for p in _DUET_FRONT_PAIRS if p[0] not in blocked and p[1] not in blocked]
    if n_front > 3:
        front_pool.extend(p for p in _DUET_OVERFLOW_FRONT_PAIRS if p[0] not in blocked and p[1] not in blocked)
    mixed_pool = [p for p in _DUET_MIXED_PAIRS if p[0] not in blocked and p[1] not in blocked]

    chosen_all: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    chosen_b: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    chosen_m: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    chosen_f: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

    def _can_add(p: Tuple[Tuple[int, int], Tuple[int, int]]) -> bool:
        for prev in chosen_all:
            if not _pairs_non_adjacent(p, prev):
                return False
        return True

    def _dfs_back(idx: int, rem: int) -> bool:
        if rem == 0:
            return _dfs_mixed(0, n_mixed)
        for i in range(idx, len(back_pool)):
            p = back_pool[i]
            if _can_add(p):
                chosen_all.append(p)
                chosen_b.append(p)
                if _dfs_back(i + 1, rem - 1):
                    return True
                chosen_b.pop()
                chosen_all.pop()
        return False

    def _dfs_mixed(idx: int, rem: int) -> bool:
        if rem == 0:
            return _dfs_front(0, n_front)
        for i in range(idx, len(mixed_pool)):
            p = mixed_pool[i]
            if _can_add(p):
                chosen_all.append(p)
                chosen_m.append(p)
                if _dfs_mixed(i + 1, rem - 1):
                    return True
                chosen_m.pop()
                chosen_all.pop()
        return False

    def _dfs_front(idx: int, rem: int) -> bool:
        if rem == 0:
            return True
        for i in range(idx, len(front_pool)):
            p = front_pool[i]
            if _can_add(p):
                chosen_all.append(p)
                chosen_f.append(p)
                if _dfs_front(i + 1, rem - 1):
                    return True
                chosen_f.pop()
                chosen_all.pop()
        return False

    if _dfs_back(0, n_back):
        return (list(chosen_f), list(chosen_b), list(chosen_m))
    return None


# ---------------------------------------------------------------------------
# 5. Challenger Set 19 Positioning Engine
# ---------------------------------------------------------------------------
class PositioningEngine:
    """Fast (<1.0ms) Challenger Set 19 board positioning solver, deploy picker & swap planner."""

    def __init__(self, db: Optional[MetaTFTDatabase] = None) -> None:
        self.db = db

    # ---- Unit Spec Builders ----
    def make_unit_spec(
        self,
        unit_id: str,
        champ_key: str,
        star: int = 1,
        items: Optional[Iterable[str]] = None,
        current_rc: Optional[Tuple[int, int]] = None,
    ) -> BoardUnitSpec:
        ck = normalize_champ_key(champ_key) or str(champ_key or "").strip().lower()
        ch = self.db.champions.get(ck) if (self.db is not None and ck) else None
        if ch is not None:
            cost = int(ch.cost)
            atk_range = int(ch.attack_range)
            raw_role = str(getattr(ch, "raw_role", "") or "")
            traits = tuple(ch.traits or ())
            role = ch.role or classify_champion_role(raw_role, list(traits), atk_range)
            arch = getattr(ch, "pos_archetype", "") or classify_positioning_archetype(
                raw_role, list(traits), atk_range, champ_key=ck
            )
        else:
            cost = 2
            # Heuristic fallback when db is absent or champ is unknown
            if ck in SET19_ASSASSIN_DIVERS:
                atk_range = 1
                role = "bruiser"
                arch = "assassin_diver"
            elif ck in ("amumu", "braum", "leona", "annie", "garen", "nasus", "taric", "thresh", "yorick", "ekko", "galio", "illaoi", "gragas", "ksante", "swain", "wukong", "alistar", "drmundo", "rell", "renekton", "sett", "shyvana", "olaf", "lillia", "kennen", "kobuko", "elise", "tibbers"):
                atk_range = 1
                role = "tank"
                arch = "tank"
            elif ck in ("graves", "gwen", "vladimir", "baronnashor"):
                atk_range = 2
                role = "bruiser"
                arch = "midrange"
            elif ck in ("vi", "viego", "yasuo", "yone", "leesin", "mordekaiser", "jax", "katarina", "camille", "qiyana", "nunu", "smeech"):
                atk_range = 1
                role = "bruiser"
                arch = "bruiser"
            elif ck in ("sona", "lulu", "janna", "yuumi", "bard", "twistedfate"):
                atk_range = 4
                role = "ap"
                arch = "backline_support"
            else:
                atk_range = 4
                role = "ad"
                arch = "backline_carry"
            traits = ()
        norm_items = tuple(
            ik for ik in (normalize_item_key(x) for x in (items or ())) if ik
        )
        # Range-extender artifacts (Sniper's Focus, RFC, Fishbones) shift non-tank melee fighters to backline
        if arch != "tank" and role != "tank" and any(it in RANGE_EXTENDER_ITEMS for it in norm_items):
            atk_range = max(3, atk_range + 2)
            arch = "backline_carry"
        return BoardUnitSpec(
            unit_id=unit_id,
            key=ck,
            star=max(1, int(star or 1)),
            cost=cost,
            role=role,
            archetype=arch,
            attack_range=atk_range,
            items=norm_items,
            traits=traits,
            current_rc=current_rc,
        )

    def build_unit_specs_from_board(
        self,
        board: Dict[Any, Any],
        target_comp: Optional[MetaComp] = None,
    ) -> List[BoardUnitSpec]:
        """Convert state.board ({(r,c): TrackedUnit}) or state.to_dict()['board'] ({'r,c': dict}) to BoardUnitSpecs."""
        specs: List[BoardUnitSpec] = []
        idx = 0
        for raw_rc, u in (board or {}).items():
            rc = _parse_rc_key(raw_rc)
            if isinstance(u, BoardUnitSpec):
                sp = BoardUnitSpec(
                    unit_id=u.unit_id or f"{u.key}#{idx}",
                    key=u.key,
                    star=u.star,
                    cost=u.cost,
                    role=u.role,
                    archetype=u.archetype,
                    attack_range=u.attack_range,
                    items=u.items,
                    traits=u.traits,
                    current_rc=rc if rc is not None else u.current_rc,
                    is_primary_carry=u.is_primary_carry,
                    is_main_tank=u.is_main_tank,
                    priority_score=u.priority_score,
                )
            elif isinstance(u, dict):
                if _is_unverified_unit(u):
                    continue
                ck = normalize_champ_key(u.get("key", ""))
                if not ck or ck == "unknown":
                    continue
                sp = self.make_unit_spec(
                    unit_id=f"{ck}#{idx}",
                    champ_key=ck,
                    star=int(u.get("star") or u.get("tier") or 1),
                    items=u.get("items") or (),
                    current_rc=rc,
                )
            elif isinstance(u, str):
                ck = normalize_champ_key(u)
                if not ck or ck == "unknown":
                    continue
                sp = self.make_unit_spec(unit_id=f"{ck}#{idx}", champ_key=ck, star=1, items=(), current_rc=rc)
            else:
                if _is_unverified_unit(u):
                    continue
                ck = normalize_champ_key(getattr(u, "key", ""))
                if not ck or ck == "unknown":
                    continue
                sp = self.make_unit_spec(
                    unit_id=f"{ck}#{idx}",
                    champ_key=ck,
                    star=int(getattr(u, "star", 1) or 1),
                    items=getattr(u, "items", ()) or (),
                    current_rc=rc,
                )
            specs.append(sp)
            idx += 1
        self._annotate_roles_and_priorities(specs, target_comp=target_comp)
        return specs

    def build_unit_specs_from_comp(
        self,
        target_comp: MetaComp,
        board_items: Optional[Dict[str, Sequence[str]]] = None,
    ) -> List[BoardUnitSpec]:
        """Build BoardUnitSpecs from a static MetaComp (attaching equipped board_items or BIS hints)."""
        specs: List[BoardUnitSpec] = []
        star_set = {normalize_champ_key(c) for c in (target_comp.stars or []) if c}
        comp_items = {
            normalize_champ_key(k): list(v or [])
            for k, v in (target_comp.items or {}).items()
            if normalize_champ_key(k)
        }
        has_explicit_board_items = board_items is not None
        norm_board_items: Dict[str, List[str]] = {}
        if has_explicit_board_items:
            for k, v in (board_items or {}).items():
                nk = normalize_champ_key(k)
                if nk:
                    norm_board_items[nk] = list(v or [])
        for idx, raw_ck in enumerate(target_comp.champs or []):
            ck = normalize_champ_key(raw_ck)
            if not ck:
                continue
            unit_items = norm_board_items.get(ck, ()) if has_explicit_board_items else comp_items.get(ck, ())
            sp = self.make_unit_spec(
                unit_id=f"{ck}#{idx}",
                champ_key=ck,
                star=3 if ck in star_set else 2,
                items=unit_items,
                current_rc=None,
            )
            specs.append(sp)
        self._annotate_roles_and_priorities(specs, target_comp=target_comp)
        return specs

    def _coerce_unit_specs(
        self,
        board_units: Union[Sequence[BoardUnitSpec], Dict[Any, Any], MetaComp, Sequence[str]],
        target_comp: Optional[MetaComp] = None,
    ) -> List[BoardUnitSpec]:
        if isinstance(board_units, MetaComp):
            return self.build_unit_specs_from_comp(board_units)
        if isinstance(board_units, dict):
            return self.build_unit_specs_from_board(board_units, target_comp=target_comp)
        out: List[BoardUnitSpec] = []
        for idx, item in enumerate(board_units or ()):
            if isinstance(item, BoardUnitSpec):
                out.append(
                    BoardUnitSpec(
                        unit_id=item.unit_id or f"{item.key}#{idx}",
                        key=item.key,
                        star=item.star,
                        cost=item.cost,
                        role=item.role,
                        archetype=item.archetype,
                        attack_range=item.attack_range,
                        items=item.items,
                        traits=item.traits,
                        current_rc=item.current_rc,
                        is_primary_carry=item.is_primary_carry,
                        is_main_tank=item.is_main_tank,
                        priority_score=item.priority_score,
                    )
                )
            elif isinstance(item, str):
                ck = normalize_champ_key(item)
                if ck and ck != "unknown":
                    out.append(self.make_unit_spec(unit_id=f"{ck}#{idx}", champ_key=ck))
            elif isinstance(item, dict):
                if _is_unverified_unit(item):
                    continue
                ck = normalize_champ_key(item.get("key", ""))
                if ck and ck != "unknown":
                    rc = _parse_rc_key(item.get("current_rc") or item.get("rc"))
                    out.append(
                        self.make_unit_spec(
                            unit_id=str(item.get("unit_id") or f"{ck}#{idx}"),
                            champ_key=ck,
                            star=int(item.get("star") or item.get("tier") or 1),
                            items=item.get("items") or (),
                            current_rc=rc,
                        )
                    )
            elif not _is_unverified_unit(item):
                ck = normalize_champ_key(getattr(item, "key", ""))
                if ck and ck != "unknown":
                    rc = _parse_rc_key(getattr(item, "current_rc", None))
                    out.append(
                        self.make_unit_spec(
                            unit_id=f"{ck}#{idx}",
                            champ_key=ck,
                            star=int(getattr(item, "star", 1) or 1),
                            items=getattr(item, "items", ()) or (),
                            current_rc=rc,
                        )
                    )
        self._annotate_roles_and_priorities(out, target_comp=target_comp)
        return out

    def _annotate_roles_and_priorities(
        self,
        specs: List[BoardUnitSpec],
        target_comp: Optional[MetaComp] = None,
    ) -> None:
        if not specs:
            return
        comp_item_keys = {
            normalize_champ_key(k)
            for k in (target_comp.items or {}).keys()
            if normalize_champ_key(k)
        } if target_comp is not None else set()
        comp_star_keys = {
            normalize_champ_key(c)
            for c in (target_comp.stars or [])
            if normalize_champ_key(c)
        } if target_comp is not None else set()

        carry_scores: List[Tuple[float, int]] = []
        tank_scores: List[Tuple[float, int]] = []
        for idx, sp in enumerate(specs):
            completed_items = sum(1 for it in sp.items if it not in BASE_COMPONENTS_VI)
            tank_items = sum(1 for it in sp.items if it in _CENTER_TANK_ITEMS or it in _IONIC_ITEMS or it in _EVENSHROUD_ITEMS)
            off_items = max(0, completed_items - tank_items)
            has_gargoyle = any(it in _GARGOYLE_ITEMS for it in sp.items)
            has_sniper = any(it in _SNIPER_ITEMS for it in sp.items)

            # Offensive carry priority
            c_sc = (
                sp.cost * 2.5
                + (sp.star - 1) * 4.5
                + off_items * 5.5
                + completed_items * 1.5
                + (6.0 if has_sniper else 0.0)
                + (3.0 if sp.key in comp_item_keys else 0.0)
                + (2.0 if sp.key in comp_star_keys else 0.0)
            )
            if sp.archetype == "backline_carry":
                c_sc += 8.0
            elif sp.archetype == "backline_support":
                c_sc += 1.5
            elif sp.archetype in ("midrange", "assassin_diver", "bruiser"):
                c_sc += 3.0
            else:
                c_sc -= 8.0

            # Tank priority
            t_sc = (
                (10.0 if sp.archetype == "tank" else (2.5 if sp.archetype in ("bruiser", "midrange") else -12.0))
                + sp.cost * 2.0
                + (sp.star - 1) * 3.5
                + tank_items * 5.0
                + (7.0 if has_gargoyle else 0.0)
                + (2.0 if sp.key in comp_item_keys and sp.archetype == "tank" else 0.0)
            )
            sp.priority_score = round(max(c_sc, t_sc), 2)
            carry_scores.append((c_sc, idx))
            tank_scores.append((t_sc, idx))

        # Preserve explicit caller tags if already set, otherwise assign primary carry & main tank
        if not any(sp.is_primary_carry for sp in specs):
            ranged_carries = [(sc, i) for sc, i in carry_scores if specs[i].archetype == "backline_carry"]
            if ranged_carries:
                best_c_idx = max(ranged_carries, key=lambda x: (x[0], -x[1]))[1]
            else:
                non_tanks = [(sc, i) for sc, i in carry_scores if specs[i].archetype != "tank"]
                best_c_idx = max(non_tanks or carry_scores, key=lambda x: (x[0], -x[1]))[1]
            specs[best_c_idx].is_primary_carry = True

        if not any(sp.is_main_tank for sp in specs):
            front_cands = [(sc, i) for sc, i in tank_scores if specs[i].is_frontline_archetype]
            if front_cands:
                best_t_idx = max(front_cands, key=lambda x: (x[0], -x[1]))[1]
                specs[best_t_idx].is_main_tank = True

    # ---- Lobby Threat Analysis ----
    def analyze_lobby_threats(
        self,
        live_players: Optional[List[Any]] = None,
        visual_enemy_side: str = "center",
        my_power: float = 50.0,
    ) -> LobbyThreatProfile:
        """Score lobby assassin, corner sniper, and AoE threats weighted by next_opp_prob."""
        side = str(visual_enemy_side or "center").strip().lower()
        if side not in ("left", "right", "center"):
            side = "center"
        # Scouted visual_enemy_side rotates 180 deg when entering combat:
        # enemy scouted on 'left' lands on OUR RIGHT (col 6); 'right' lands on OUR LEFT (col 0)!
        enemy_col = 6 if side == "left" else (0 if side == "right" else 3)

        if not live_players:
            return LobbyThreatProfile(
                enemy_carry_side=side,
                enemy_carry_col=enemy_col,
            )

        alive_enemies: List[Any] = []
        for p in live_players:
            if isinstance(p, dict):
                is_alive = bool(p.get("alive", True))
                is_me = bool(p.get("is_me", False))
            else:
                is_alive = bool(getattr(p, "alive", True))
                is_me = bool(getattr(p, "is_me", False))
            if is_alive and not is_me:
                alive_enemies.append(p)

        if not alive_enemies:
            return LobbyThreatProfile(
                enemy_carry_side=side,
                enemy_carry_col=enemy_col,
            )

        def _pget(p: Any, k: str, default: Any = None) -> Any:
            return p.get(k, default) if isinstance(p, dict) else getattr(p, k, default)

        has_opp_probs = any(float(_pget(p, "next_opp_prob", 0) or 0) > 0 for p in alive_enemies)
        total_w = 0.0
        ass_acc = 0.0
        sniper_acc = 0.0
        aoe_acc = 0.0
        threat_hits: Dict[str, float] = {}

        for p in alive_enemies:
            prob = float(_pget(p, "next_opp_prob", 0) or 0)
            p_power = float(_pget(p, "power", my_power) or my_power)
            w = (max(0.04, prob / 100.0) if has_opp_probs else 1.0)
            if p_power >= max(10.0, float(my_power)) * 0.9:
                w *= 1.2

            units = _pget(p, "units", ()) or ()
            e_ass = 0.0
            e_sniper = 0.0
            e_aoe = 0.0
            for u in units:
                if isinstance(u, dict):
                    uk = normalize_champ_key(u.get("key", ""))
                    star = max(1, int(u.get("tier") or u.get("star") or 1))
                    n_items = len(u.get("items") or ())
                elif isinstance(u, str):
                    uk = normalize_champ_key(u)
                    star = 1
                    n_items = 0
                else:
                    uk = normalize_champ_key(getattr(u, "key", ""))
                    star = max(1, int(getattr(u, "star", 1) or 1))
                    n_items = len(getattr(u, "items", ()) or ())
                if not uk:
                    continue
                if uk in SET19_ASSASSIN_DIVERS:
                    contrib = (0.45 if star == 1 else (0.75 if star == 2 else 1.0)) + (0.20 if n_items >= 2 else 0.0)
                    e_ass += contrib
                    threat_hits[uk] = threat_hits.get(uk, 0.0) + w * contrib
                if uk in SET19_CORNER_SNIPERS:
                    contrib = 0.50 + (0.20 if star >= 2 else 0.0)
                    e_sniper += contrib
                    threat_hits[uk] = threat_hits.get(uk, 0.0) + w * contrib
                if uk in SET19_AOE_THREATS:
                    contrib = 0.32 + (0.22 if n_items >= 2 else 0.0) + (0.12 if star >= 2 else 0.0)
                    e_aoe += contrib
                    threat_hits[uk] = threat_hits.get(uk, 0.0) + w * contrib

            ass_acc += w * min(1.0, e_ass)
            sniper_acc += w * min(1.0, e_sniper)
            aoe_acc += w * min(1.0, e_aoe)
            total_w += w

        if total_w <= 0.0:
            total_w = 1.0
        ass_score = round(min(1.0, ass_acc / total_w), 3)
        sniper_score = round(min(1.0, sniper_acc / total_w), 3)
        aoe_score = round(min(1.0, aoe_acc / total_w), 3)
        top_names = [k for k, _ in sorted(threat_hits.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]

        notes: List[str] = []
        if ass_score >= 0.45:
            notes.append(f"Sát thủ/Áp sát cao ({int(ass_score * 100)}%) → kéo vệ sĩ bảo vệ góc Carry")
        if sniper_score >= 0.35:
            notes.append(f"Bắn góc cao ({int(sniper_score * 100)}%) → đặt mồi nhử góc đối diện")
        if aoe_score >= 0.45:
            notes.append(f"AoE mạnh ({int(aoe_score * 100)}%) → tách chủ lực chống dồn sát thương")

        return LobbyThreatProfile(
            assassin_threat=ass_score,
            corner_sniper_threat=sniper_score,
            aoe_threat=aoe_score,
            enemy_carry_side=side,
            enemy_carry_col=enemy_col,
            top_threat_names=top_names,
            notes=notes,
        )

    # ---- Core Board Solver (<1.0ms) ----
    def solve_board(
        self,
        board_units: Union[Sequence[BoardUnitSpec], Dict[Any, Any], MetaComp, Sequence[str]],
        target_comp: Optional[MetaComp] = None,
        directives: Optional[Any] = None,
        live_players: Optional[List[Any]] = None,
        visual_enemy_side: str = "center",
        mirror_side: bool = False,
        anti_aoe_spread: bool = True,
        stability_weight: float = 1.8,
    ) -> PositioningPlan:
        """Solve Challenger Set 19 board positioning via unary + pairwise/global scoring + 2-opt refinement."""
        t0 = time.perf_counter()
        # Extract any raw occupied 'unknown' or unverified (identity_verified=False) board hexes as immovable obstacles
        blocked_unknown_hexes: Set[Tuple[int, int]] = set()
        if isinstance(board_units, dict):
            for raw_k, raw_v in board_units.items():
                rc_u = _parse_rc_key(raw_k)
                if rc_u is None:
                    continue
                uk_raw = raw_v.get("key", "") if isinstance(raw_v, dict) else (raw_v if isinstance(raw_v, str) else getattr(raw_v, "key", ""))
                uk_norm = normalize_champ_key(str(uk_raw or ""))
                if not uk_norm or uk_norm == "unknown" or _is_unverified_unit(raw_v):
                    blocked_unknown_hexes.add(rc_u)
        specs = self._coerce_unit_specs(board_units, target_comp=target_comp)
        threat = self.analyze_lobby_threats(live_players=live_players, visual_enemy_side=visual_enemy_side)
        if not specs:
            return PositioningPlan(
                threat_profile=threat,
                solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Cap to 28 units defensively
        specs = specs[:28]
        n_units = len(specs)

        # ---- 1. Parse Active Augment Directives ----
        twin_guardians = _dir_flag(directives, "twin_guardians")
        hold_the_line = _dir_flag(directives, "hold_the_line")
        boxing_lessons = _dir_flag(directives, "boxing_lessons")
        submit_to_pit = _dir_flag(directives, "submit_to_pit")
        glass_cannon = _dir_flag(directives, "glass_cannon")
        its_me_baby = _dir_flag(directives, "its_me_baby")
        group_hug = _dir_flag(directives, "group_hug")
        strange_duet = _dir_flag(directives, "strange_duet")
        solo_plate = _dir_flag(directives, "solo_plate")
        solo_leveling = _dir_flag(directives, "solo_leveling")
        lock_board_units = _dir_flag(directives, "lock_board_units")
        exiles_isolated = _dir_flag(directives, "exiles_isolated", "exiles")
        cooking_pot = _dir_flag(directives, "cooking_pot")

        active_rules: List[str] = []
        reasons: List[str] = []
        for flag, name, desc in (
            (twin_guardians, "twin_guardians", "Twin Guardians: đúng 2 tank hàng 0 tại (0,2)/(0,4)"),
            (solo_plate, "solo_plate", "Solo Plate: tank Thú Tượng đứng một mình hàng 0"),
            (solo_leveling and n_units == 1, "solo_leveling", "Solo Leveling: đơn vị duy nhất đứng trung tâm hàng 0 (0,3)"),
            (lock_board_units, "lock_board_units", "No Scout No Pivot: khóa tướng trên sân"),
            (strange_duet, "strange_duet", "Strange Duet: ghép cặp đôi tách biệt (adj==1)"),
            (its_me_baby, "its_me_baby", "It's Me, Baby: khóa Carry chính tại góc (3,6)"),
            (glass_cannon, "glass_cannon", "Glass Cannon: giữ toàn bộ xạ thủ/pháp sư ở hàng 3"),
            (hold_the_line, "hold_the_line", "Hold the Line: dồn tuyến trước lên hàng 0"),
            (boxing_lessons, "boxing_lessons", "Boxing Lessons: ưu tiên 2 hàng trước"),
            (submit_to_pit, "submit_to_pit", "Submit to the Pit: ưu tiên 2 hàng đấu trường"),
            (group_hug, "group_hug", "Group Hug: gom sát nhau tối đa số cặp liền kề"),
            (exiles_isolated, "exiles_isolated", "Exiles: tách cô lập không đứng cạnh đồng minh"),
            (cooking_pot, "cooking_pot", "Cooking Pot: đặt tướng cầm Ấn kề Main Tank (+70 Máu/vòng)"),
        ):
            if flag:
                active_rules.append(name)
                reasons.append(desc)

        # Identify primary carry, main tank, weakest ranged bait, gargoyle holders, choreographers
        primary_carry_idx = next((i for i, sp in enumerate(specs) if sp.is_primary_carry), 0)
        main_tank_idx = next((i for i, sp in enumerate(specs) if sp.is_main_tank), -1)

        gargoyle_indices = [
            i for i, sp in enumerate(specs) if any(it in _GARGOYLE_ITEMS for it in sp.items)
        ]
        solo_front_idx = -1
        solo_front_hard = False
        if solo_plate and not twin_guardians and not strange_duet:
            solo_front_hard = True
            if main_tank_idx >= 0 and main_tank_idx in gargoyle_indices and specs[main_tank_idx].is_frontline_archetype:
                solo_front_idx = main_tank_idx
            elif gargoyle_indices:
                solo_front_idx = max(gargoyle_indices, key=lambda i: specs[i].priority_score)
            elif main_tank_idx >= 0:
                solo_front_idx = main_tank_idx
        elif (
            not group_hug
            and not hold_the_line
            and not twin_guardians
            and not strange_duet
        ):
            # Soft Solo Front Mode: keep main tank solo-front whenever main_tank holds Gargoyle
            # (even if a 2nd frontline unit like Taric/Zac also holds a spare Gargoyle or Thief's Gloves!)
            cand_g = -1
            if main_tank_idx >= 0 and main_tank_idx in gargoyle_indices and specs[main_tank_idx].is_frontline_archetype:
                cand_g = main_tank_idx
            elif len(gargoyle_indices) == 1 and specs[gargoyle_indices[0]].is_frontline_archetype:
                cand_g = gargoyle_indices[0]
            if cand_g >= 0:
                solo_front_idx = cand_g
                active_rules.append("solo_front_gargoyle")
                reasons.append(f"Solo Front: {specs[cand_g].key.title()} Thú Tượng đứng đơn hàng 0")

        # Twin Guardians: designate 2 best frontline units for (0,2)/(0,4)
        twin_guardian_set: Set[int] = set()
        if twin_guardians:
            front_cands = [i for i, sp in enumerate(specs) if sp.is_frontline_archetype]
            front_cands.sort(
                key=lambda i: (
                    1 if specs[i].archetype == "tank" else 0,
                    1 if specs[i].is_main_tank else 0,
                    specs[i].priority_score,
                ),
                reverse=True,
            )
            twin_guardian_set = set(front_cands[:2])

        # Weakest ranged unit -> opposite corner bait (suppressed under Group Hug / Strange Duet!)
        ranged_indices = [i for i, sp in enumerate(specs) if sp.is_ranged_archetype]
        bait_idx = -1
        if len(ranged_indices) >= 2 and not group_hug and not strange_duet:
            bait_cands = [
                i for i in ranged_indices
                if i != primary_carry_idx
                and specs[i].key != "twistedfate"
                and not any(it in _SNIPER_ITEMS for it in specs[i].items)
            ]
            if bait_cands:
                bait_idx = min(
                    bait_cands,
                    key=lambda i: (len(specs[i].items), specs[i].cost, specs[i].star, specs[i].priority_score),
                )

        # Choreographer count on board (>= 2 triggers teamwide front-shield / back-amp)
        choreographer_flags = [_has_choreographer_trait(sp.traits) for sp in specs]
        choreographer_team_active = sum(1 for f in choreographer_flags if f) >= 2

        # Determine carry corner anchor_col (0 or 6)
        pos_weights = (getattr(target_comp, "positioning_weights", None) or {}) if target_comp is not None else {}
        pos_lists = (getattr(target_comp, "positioning", None) or {}) if target_comp is not None else {}
        pro_pos = (getattr(target_comp, "pro_positioning", None) or {}) if target_comp is not None else {}
        pro_by_champ: Dict[str, List[Tuple[int, int]]] = {}
        for rc_p, ck_p in pro_pos.items():
            pro_by_champ.setdefault(normalize_champ_key(ck_p), []).append(rc_p)

        if its_me_baby:
            anchor_col = 6
        else:
            pc_sp = specs[primary_carry_idx]
            anchor_col = 0 if mirror_side else 6
            w_pc = pos_weights.get(pc_sp.key) or {}
            if w_pc and pc_sp.is_ranged_archetype:
                left_w = 0
                right_w = 0
                for (r, c), cnt in w_pc.items():
                    if r in (2, 3):
                        mc = (6 - c) if mirror_side else c
                        if mc <= 2:
                            left_w += cnt
                        elif mc >= 4:
                            right_w += cnt
                if left_w > right_w:
                    anchor_col = 0
                elif right_w > left_w:
                    anchor_col = 6
            elif pc_sp.key in pos_lists and pc_sp.is_ranged_archetype:
                for r, c in pos_lists[pc_sp.key]:
                    if r in (2, 3):
                        mc = (6 - c) if mirror_side else c
                        anchor_col = 0 if mc <= 3 else 6
                        break

        # ---- 2. Precompute Unary Score Matrix U[u_idx][hex_idx] ----
        allow_bodyguard = threat.assassin_threat >= 0.45
        n_tanks = sum(1 for x in specs if x.archetype == "tank")
        unary: List[List[float]] = [[0.0] * 28 for _ in range(n_units)]

        for u_idx, sp in enumerate(specs):
            u_items = set(sp.items)
            has_sniper = bool(u_items & _SNIPER_ITEMS)
            has_gargoyle = bool(u_items & _GARGOYLE_ITEMS)
            has_center_tank_item = bool(u_items & _CENTER_TANK_ITEMS)
            has_void_gauntlet = "voidgauntlet" in u_items
            is_choreo = choreographer_flags[u_idx]
            w_map = pos_weights.get(sp.key) or {}
            max_w = max(w_map.values()) if w_map else 0
            log_max_w = math.log1p(max_w) if max_w > 0 else 1.0
            rank_list = pos_lists.get(sp.key) or []
            pro_rcs = pro_by_champ.get(sp.key) or []

            # Precompute mirrored heatmap lookup for this unit
            hm_bonus: Dict[Tuple[int, int], float] = {}
            if w_map:
                for (r, c), cnt in w_map.items():
                    mc = (6 - c) if mirror_side else c
                    if _is_row_legal_for_heatmap(sp, r, allow_r2_bodyguard=allow_bodyguard):
                        val = 24.0 * (math.log1p(cnt) / log_max_w)
                        if val > hm_bonus.get((r, mc), -1.0):
                            hm_bonus[(r, mc)] = val
            elif rank_list:
                for r_i, (r, c) in enumerate(rank_list[:8]):
                    mc = (6 - c) if mirror_side else c
                    if _is_row_legal_for_heatmap(sp, r, allow_r2_bodyguard=allow_bodyguard):
                        hm_bonus.setdefault((r, mc), max(4.0, 22.0 - 4.0 * r_i))

            pro_mirrored: Set[Tuple[int, int]] = set()
            for r, c in pro_rcs:
                mc = (6 - c) if mirror_side else c
                if _is_row_legal_for_heatmap(sp, r, allow_r2_bodyguard=allow_bodyguard):
                    pro_mirrored.add((r, mc))

            # 2nd-row bruiser pocket (e.g. Bodyguard Jax (1,0)/(1,6) behind 4+ frontline tanks)
            bruiser_row1_pocket = False
            if sp.archetype == "bruiser" and n_tanks >= 4 and w_map:
                row0_max = max((cnt for (r, _), cnt in w_map.items() if r == 0), default=0)
                row1_max = max((cnt for (r, _), cnt in w_map.items() if r == 1), default=0)
                row1_sum = sum(cnt for (r, _), cnt in w_map.items() if r == 1)
                legal_hm_sum = sum(
                    cnt
                    for (r, _), cnt in w_map.items()
                    if _is_row_legal_for_heatmap(sp, r, allow_r2_bodyguard=allow_bodyguard)
                )
                if row1_max > 0 and (
                    row1_max >= 3 * row0_max
                    or (legal_hm_sum > 0 and row1_sum >= 0.5 * legal_hm_sum)
                ):
                    bruiser_row1_pocket = True

            row_u = unary[u_idx]
            row_illegal = [_is_row_hard_illegal(sp, r) for r in range(BOARD_ROWS)]
            for h_idx, rc in enumerate(ALL_BOARD_HEXES):
                r, c = rc
                # Hard Row Legality (-1e6) & occupied 'unknown' hex protection
                if row_illegal[r] or rc in blocked_unknown_hexes:
                    row_u[h_idx] = HARD_ILLEGAL_PENALTY
                    continue

                sc = 0.0
                # Base archetype row preferences
                if sp.archetype == "tank":
                    if r == 0:
                        sc += 30.0
                    elif r == 1:
                        sc += 12.0
                    else:  # r == 2
                        sc -= 400.0
                elif sp.archetype == "bruiser":
                    if r == 0:
                        sc += 18.0 if bruiser_row1_pocket else 26.0
                    elif r == 1:
                        sc += 28.0 if bruiser_row1_pocket else 20.0
                    else:  # r == 2
                        sc += (-12.0 if allow_bodyguard else -220.0)
                elif sp.archetype == "assassin_diver":
                    if r == 0:
                        sc += 24.0
                    elif r == 1:
                        sc += 18.0
                    else:  # r == 2
                        sc += (-10.0 if (allow_bodyguard or sp.attack_range == 2) else -180.0)
                    if c in (0, 1, 5, 6):
                        sc += 6.0
                elif sp.archetype == "midrange":
                    if r == 0:
                        sc += 20.0
                    elif r == 1:
                        sc += 24.0
                    else:  # r == 2
                        sc += 14.0
                elif sp.archetype == "backline_carry":
                    if r == 3:
                        sc += 32.0
                    elif r == 2:
                        sc += 14.0
                    else:  # r == 1
                        sc -= 450.0
                else:  # backline_support
                    if r == 3:
                        sc += 26.0
                    elif r == 2:
                        sc += 18.0
                    else:  # r == 1
                        sc -= 400.0

                # MetaTFT Heatmap + ProComp Consensus (only on legal rows!)
                sc += hm_bonus.get(rc, 0.0)
                if rc in pro_mirrored:
                    sc += 10.0

                # Primary Carry Corner & Corner Bait
                if u_idx == primary_carry_idx and sp.is_ranged_archetype:
                    if rc == (3, anchor_col):
                        sc += 34.0
                    elif r == 3 and abs(c - anchor_col) == 1:
                        sc += 14.0
                if u_idx == bait_idx:
                    opp_col = 6 - anchor_col
                    bait_bonus = 38.0 if (threat.corner_sniper_threat >= 0.35 or threat.aoe_threat >= 0.45) else 26.0
                    if rc == (3, opp_col):
                        sc += bait_bonus
                    elif r == 3 and abs(c - opp_col) == 1:
                        sc += 10.0

                # Sniper's Focus (+50 at corners (3,0)/(3,6))
                if has_sniper and rc in ((3, 0), (3, 6)):
                    sc += 50.0

                # Gargoyle / Sunfire / Bramble / Aegis / Main Tank -> Center-Front (0, 3)
                if (has_gargoyle or has_center_tank_item or u_idx == main_tank_idx) and sp.is_frontline_archetype:
                    if rc == (0, 3):
                        sc += 36.0 if (has_gargoyle or solo_front_idx == u_idx) else 26.0
                    elif rc in ((0, 2), (0, 4)):
                        sc += 18.0
                if has_void_gauntlet and r in (0, 1):
                    sc += 12.0

                # Janna (Windblessed): align tornado column with threat.enemy_carry_col
                if sp.key == "janna" and r in (2, 3):
                    dc_e = abs(c - threat.enemy_carry_col)
                    if dc_e == 0:
                        sc += 42.0
                    elif dc_e == 1:
                        sc += 16.0

                # Choreographer (Biên Đạo): Row 0-1 for melee, Row 2-3 for carries (2x on Choreographer units)
                if is_choreo or choreographer_team_active:
                    mult = 2.0 if is_choreo else 1.0
                    if sp.is_frontline_archetype and r in (0, 1):
                        sc += 14.0 * mult
                    elif sp.is_ranged_archetype and r in (2, 3):
                        sc += 14.0 * mult

                # Enemy Carry Side frontline shift (180-deg combat rotation: scouted 'left' lands on OUR RIGHT cols 4-5!)
                if threat.enemy_carry_side in ("left", "right") and sp.is_frontline_archetype and solo_front_idx < 0:
                    if threat.enemy_carry_side == "left" and r == 0 and c in (4, 5):
                        sc += 6.0
                    elif threat.enemy_carry_side == "right" and r == 0 and c in (1, 2):
                        sc += 6.0

                # ---- Augment Unary Directives ----
                if its_me_baby:
                    if u_idx == primary_carry_idx and rc == (3, 6):
                        sc += 200.0
                    elif u_idx != primary_carry_idx and rc == (3, 6):
                        sc -= 50.0

                if glass_cannon and sp.is_ranged_archetype:
                    if r == 3:
                        sc += 40.0
                    elif r == 2:
                        sc -= 25.0

                if hold_the_line:
                    if sp.is_frontline_archetype and r == 0:
                        sc += 45.0
                    elif sp.is_ranged_archetype and r in (2, 3):
                        sc += 20.0

                if boxing_lessons and sp.is_frontline_archetype and r in (0, 1):
                    sc += 25.0

                if submit_to_pit and sp.is_frontline_archetype and r in (0, 1):
                    sc += 22.0

                if group_hug:
                    # Encourage tight 2-row diamond clumps instead of flat single-row lines
                    if sp.is_frontline_archetype and r == 1:
                        sc += 12.0
                    elif sp.is_ranged_archetype and r == 2 and not glass_cannon:
                        sc += 10.0

                if twin_guardians:
                    if u_idx in twin_guardian_set:
                        if rc in ((0, 2), (0, 4)):
                            sc += 95.0
                        elif r == 0:
                            sc += 55.0
                    else:
                        if r == 0:
                            sc -= 300.0
                        elif sp.is_frontline_archetype and r == 1:
                            sc += 28.0

                if solo_front_idx >= 0:
                    if u_idx == solo_front_idx:
                        if rc == (0, 3):
                            sc += 120.0 if solo_front_hard else 65.0
                        elif r == 0:
                            sc += 80.0 if solo_front_hard else 35.0
                    elif sp.is_frontline_archetype:
                        if r == 0:
                            sc -= 150.0 if solo_front_hard else 52.0
                        elif r == 1:
                            sc += 28.0 if solo_front_hard else 20.0

                if solo_leveling and n_units == 1:
                    if rc == (0, 3):
                        sc += 180.0
                    elif r == 0:
                        sc += 80.0
                    elif sp.is_ranged_archetype and rc == (3, anchor_col):
                        sc += 40.0

                # Zero-PingPong stability bonus on current hex
                if sp.current_rc == rc:
                    sc += float(stability_weight)

                row_u[h_idx] = sc

        # ---- 3. Pairwise & Global Scoring Function (flat 0..27 integer indexing for <1.0ms solve) ----
        ionic_idxs = tuple(i for i, sp in enumerate(specs) if any(it in _IONIC_ITEMS for it in sp.items))
        evenshroud_idxs = tuple(i for i, sp in enumerate(specs) if any(it in _EVENSHROUD_ITEMS for it in sp.items))
        iso_idxs = tuple(
            i for i, sp in enumerate(specs)
            if exiles_isolated or sp.key == "amumu" or any(it in _ISOLATION_ITEMS for it in sp.items)
        )
        randuin_idxs = tuple(i for i, sp in enumerate(specs) if any(it in _CLUMP_AURA_ITEMS for it in sp.items))
        row_aura_idxs = tuple(i for i, sp in enumerate(specs) if any(it in _ROW_AURA_ITEMS for it in sp.items))
        tf_idxs = tuple(i for i, sp in enumerate(specs) if sp.key == "twistedfate" and i != primary_carry_idx)

        # Cooking Pot adjacency: reward hex_distance == 1 (+32.0) between Bodyguard Emblem holder
        # (or highest-cost Spatula/Pan/Emblem holder) and main_tank_idx for +70 perm HP/round.
        def _is_bodyguard_emblem(it: str) -> bool:
            return "bodyguard" in it and "emblem" in it

        def _is_emblem_or_pan_item(it: str) -> bool:
            return (
                "emblem" in it
                or it in ("spatula", "fryingpan", "tacticianscrown", "tacticianscape", "tacticiansshield", "tftemblemchangeme")
            )

        cooking_pot_pairs: Tuple[Tuple[int, int], ...] = ()
        if cooking_pot and main_tank_idx >= 0 and n_units >= 2:
            bg_holders = [
                i for i, sp in enumerate(specs)
                if i != main_tank_idx and any(_is_bodyguard_emblem(it) for it in sp.items)
            ]
            if bg_holders:
                cooking_pot_pairs = tuple((i, main_tank_idx) for i in bg_holders)
            else:
                emblem_holders = [
                    i for i, sp in enumerate(specs)
                    if i != main_tank_idx and any(_is_emblem_or_pan_item(it) for it in sp.items)
                ]
                if emblem_holders:
                    best_emb = max(
                        emblem_holders,
                        key=lambda i: (specs[i].cost, specs[i].priority_score, -i),
                    )
                    cooking_pot_pairs = ((best_emb, main_tank_idx),)
                elif any(_is_emblem_or_pan_item(it) for it in specs[main_tank_idx].items):
                    front_partners = [
                        i for i, sp in enumerate(specs)
                        if i != main_tank_idx and sp.is_frontline_archetype
                    ]
                    if front_partners:
                        best_partner = max(
                            front_partners,
                            key=lambda i: (
                                1 if specs[i].archetype in ("bruiser", "assassin_diver", "midrange") else 0,
                                specs[i].priority_score,
                                -i,
                            ),
                        )
                        cooking_pot_pairs = ((main_tank_idx, best_partner),)

        has_ionic = [i in ionic_idxs for i in range(n_units)]
        has_evenshroud = [i in evenshroud_idxs for i in range(n_units)]
        wants_isolation = [i in iso_idxs for i in range(n_units)]
        has_randuin = [i in randuin_idxs for i in range(n_units)]
        has_row_aura = [i in row_aura_idxs for i in range(n_units)]
        is_tf = [sp.key == "twistedfate" for sp in specs]
        is_carry_for_aura = [
            (i == primary_carry_idx) or (sp.archetype == "backline_carry")
            for i, sp in enumerate(specs)
        ]
        is_spread_carry = [
            sp.archetype == "backline_carry"
            and (i == primary_carry_idx or len(sp.items) >= 1 or sp.cost >= 3)
            and not (has_row_aura[i] or has_randuin[i] or is_tf[i])
            for i, sp in enumerate(specs)
        ]
        spread_carry_idxs = tuple(i for i in range(n_units) if is_spread_carry[i])
        bodyguard_cands = tuple(
            (i, 34.0 if specs[i].is_frontline_archetype else 24.0, specs[i].is_frontline_archetype)
            for i in range(n_units)
            if i != primary_carry_idx
            and not wants_isolation[i]
            and specs[i].archetype in ("bruiser", "assassin_diver", "tank", "midrange", "backline_support")
        )

        # Primary AP carry & AD carry indices for Ionic Spark / Evenshroud alignment
        ap_carries = [i for i, sp in enumerate(specs) if sp.role == "ap"]
        ap_carry_idx = max(ap_carries, key=lambda i: (1 if i == primary_carry_idx else 0, specs[i].priority_score)) if ap_carries else primary_carry_idx
        ad_carries = [i for i, sp in enumerate(specs) if sp.role == "ad"]
        ad_carry_idx = max(ad_carries, key=lambda i: (1 if i == primary_carry_idx else 0, specs[i].priority_score)) if ad_carries else primary_carry_idx

        do_anti_aoe_spread = (
            bool(anti_aoe_spread)
            and len(spread_carry_idxs) >= 2
            and not group_hug
            and not strange_duet
            and threat.assassin_threat < 0.45
        )
        aoe_spread_pen = -34.0 if threat.aoe_threat >= 0.45 else -22.0
        do_assassin_guard = threat.assassin_threat >= 0.45 and not strange_duet and n_units >= 2
        need_row0_count = (twin_guardians and n_units >= 2) or (solo_front_idx >= 0)
        need_full_adj = bool(iso_idxs or strange_duet or group_hug or randuin_idxs or tf_idxs)

        dist28 = _DIST_28
        hex_row = _HEX_ROW
        hex_col = _HEX_COL

        def _evaluate_hex_idxs(h_by_idx: List[int]) -> float:
            total = 0.0
            row0_count = 0

            # Unary sum + optional Row 0 tally
            if need_row0_count:
                for i in range(n_units):
                    hi = h_by_idx[i]
                    total += unary[i][hi]
                    if hi < 7:
                        row0_count += 1
            else:
                for i in range(n_units):
                    total += unary[i][h_by_idx[i]]

            # Adjacency-dependent terms (only run O(N^2) loop when needed!)
            if need_full_adj:
                adj_counts = [0] * n_units
                adj_pairs = 0
                for i in range(n_units):
                    d_row = dist28[h_by_idx[i]]
                    for j in range(i + 1, n_units):
                        if d_row[h_by_idx[j]] == 1:
                            adj_counts[i] += 1
                            adj_counts[j] += 1
                            adj_pairs += 1
                if randuin_idxs:
                    for i in randuin_idxs:
                        total += 22.0 * adj_counts[i]
                if iso_idxs:
                    for i in iso_idxs:
                        ac = adj_counts[i]
                        if ac == 0:
                            total += 28.0
                        else:
                            total -= 80.0 + 15.0 * (ac - 1)
                if group_hug:
                    total += 11.0 * adj_pairs
                if strange_duet:
                    for ac in adj_counts:
                        if ac == 1:
                            total += 95.0
                        elif ac >= 2:
                            total -= 140.0 * (ac - 1)
                        else:
                            total -= 45.0
                if tf_idxs:
                    pc_h = h_by_idx[primary_carry_idx]
                    d_pc_row = dist28[pc_h]
                    for i in tf_idxs:
                        d_pc = d_pc_row[h_by_idx[i]]
                        if d_pc == 1:
                            total += 73.0 if adj_counts[i] == 1 else 55.0
                        else:
                            total -= 10.0 * d_pc

            # Anti-AoE carry spread (tiny loop over carries only!)
            if do_anti_aoe_spread:
                m_sc = len(spread_carry_idxs)
                for a_i in range(m_sc):
                    ui = spread_carry_idxs[a_i]
                    d_row = dist28[h_by_idx[ui]]
                    for b_i in range(a_i + 1, m_sc):
                        if d_row[h_by_idx[spread_carry_idxs[b_i]]] == 1:
                            total += aoe_spread_pen

            # Cooking Pot (+70 perm HP/round): Emblem holder adjacent to main tank
            if cooking_pot_pairs:
                for cp_a, cp_b in cooking_pot_pairs:
                    if dist28[h_by_idx[cp_a]][h_by_idx[cp_b]] == 1:
                        total += 32.0

            # Row aura (Zeke's / Chalice / Infinity Force / Locket / Banshee's)
            if row_aura_idxs:
                for i in row_aura_idxs:
                    hi = h_by_idx[i]
                    ri = hex_row[hi]
                    ci = hex_col[hi]
                    for j in range(n_units):
                        if j == i:
                            continue
                        hj = h_by_idx[j]
                        if hex_row[hj] == ri:
                            dc = ci - hex_col[hj]
                            if -2 <= dc <= 2:
                                total += 26.0 if is_carry_for_aura[j] else 12.0

            # Ionic Spark & Evenshroud column alignment with live AP/AD carry columns
            if ionic_idxs:
                ap_col = hex_col[h_by_idx[ap_carry_idx]]
                for i in ionic_idxs:
                    hi = h_by_idx[i]
                    ri = hex_row[hi]
                    dc = abs(hex_col[hi] - ap_col)
                    if ri == 0:
                        total += 52.0 if dc <= 1 else (16.0 if dc == 2 else -12.0)
                    elif ri == 1 and dc <= 1:
                        total += 20.0
                    else:
                        total -= 12.0
            if evenshroud_idxs:
                ad_col = hex_col[h_by_idx[ad_carry_idx]]
                for i in evenshroud_idxs:
                    hi = h_by_idx[i]
                    ri = hex_row[hi]
                    dc = abs(hex_col[hi] - ad_col)
                    if ri == 0:
                        total += 52.0 if dc <= 1 else (16.0 if dc == 2 else -12.0)
                    elif ri == 1 and dc <= 1:
                        total += 20.0
                    else:
                        total -= 12.0

            # Anti-Assassin backline bodyguard adjacent to primary carry
            if do_assassin_guard:
                d_pc_row = dist28[h_by_idx[primary_carry_idx]]
                bodyguard_found = False
                for i, bg_bonus, is_front_bg in bodyguard_cands:
                    hi = h_by_idx[i]
                    if d_pc_row[hi] == 1:
                        bodyguard_found = True
                        total += bg_bonus if (is_front_bg and hex_row[hi] == 2) else 24.0
                        break
                if not bodyguard_found:
                    total -= 14.0

            # Global Augment Rules
            if twin_guardians and n_units >= 2:
                if row0_count == 2:
                    total += 220.0
                else:
                    total -= 300.0 * abs(row0_count - 2)

            if solo_front_idx >= 0:
                sr = hex_row[h_by_idx[solo_front_idx]]
                if solo_front_hard:
                    if sr == 0 and row0_count == 1:
                        total += 160.0
                    elif row0_count > 1:
                        total -= 150.0 * (row0_count - 1)
                else:
                    if sr == 0 and row0_count == 1:
                        total += 32.0

            return total

        # ---- 4. Stage 1: Initial Seed Placement ----
        placement: List[Optional[Tuple[int, int]]] = [None] * n_units
        used_hexes: Set[Tuple[int, int]] = set()

        if strange_duet and n_units >= 2:
            self._seed_strange_duet(
                specs=specs,
                unary=unary,
                placement=placement,
                used_hexes=used_hexes,
                anchor_col=anchor_col,
                lock_right_corner=its_me_baby,
                primary_carry_idx=primary_carry_idx,
                blocked_hexes=blocked_unknown_hexes,
            )

        # Greedy priority fill for any unseeded units
        seed_order = [
            i for i in range(n_units) if placement[i] is None
        ]
        seed_order.sort(
            key=lambda i: (
                2 if (its_me_baby and i == primary_carry_idx) else 0,
                1 if i == primary_carry_idx else 0,
                1 if i == solo_front_idx else 0,
                1 if i in twin_guardian_set else 0,
                1 if i == main_tank_idx else 0,
                1 if (has_ionic[i] or has_evenshroud[i] or wants_isolation[i]) else 0,
                specs[i].priority_score,
                -i,
            ),
            reverse=True,
        )

        # Precompute legal hex index list per unit for fast seeding & 2-opt
        legal_hex_idxs: List[Tuple[int, ...]] = [
            tuple(h for h in range(28) if unary[i][h] > HARD_ILLEGAL_PENALTY * 0.5)
            for i in range(n_units)
        ]

        row0_seeded = sum(1 for rc in placement if rc is not None and rc[0] == 0)
        for u_idx in seed_order:
            best_rc: Optional[Tuple[int, int]] = None
            best_val = -1e18
            row_u = unary[u_idx]
            for h_idx in legal_hex_idxs[u_idx]:
                rc = ALL_BOARD_HEXES[h_idx]
                if rc in used_hexes:
                    continue
                val = row_u[h_idx]
                if twin_guardians and h_idx < 7 and row0_seeded >= 2:
                    val -= 400.0
                if solo_front_hard and h_idx < 7 and u_idx != solo_front_idx:
                    val -= 300.0
                d_row = dist28[h_idx]
                for prev_i, prev_rc in enumerate(placement):
                    if prev_rc is None:
                        continue
                    prev_h = prev_rc[0] * 7 + prev_rc[1]
                    if d_row[prev_h] == 1:
                        if wants_isolation[u_idx] or wants_isolation[prev_i]:
                            val -= 85.0
                        if has_randuin[u_idx] or has_randuin[prev_i]:
                            val += 22.0
                        if group_hug:
                            val += 11.0
                        if is_tf[u_idx] and prev_i == primary_carry_idx:
                            val += 55.0
                        if is_tf[prev_i] and u_idx == primary_carry_idx:
                            val += 55.0
                        if do_anti_aoe_spread and is_spread_carry[u_idx] and is_spread_carry[prev_i]:
                            val += aoe_spread_pen
                        if cooking_pot_pairs:
                            for cp_a, cp_b in cooking_pot_pairs:
                                if (u_idx == cp_a and prev_i == cp_b) or (u_idx == cp_b and prev_i == cp_a):
                                    val += 32.0
                    if rc[0] == prev_rc[0] and abs(rc[1] - prev_rc[1]) <= 2:
                        if has_row_aura[u_idx]:
                            val += 26.0 if is_carry_for_aura[prev_i] else 12.0
                        if has_row_aura[prev_i]:
                            val += 26.0 if is_carry_for_aura[u_idx] else 12.0
                if has_ionic[u_idx] and placement[ap_carry_idx] is not None:
                    dc = abs(rc[1] - placement[ap_carry_idx][1])
                    if h_idx < 7 and dc <= 1:
                        val += 52.0
                if has_evenshroud[u_idx] and placement[ad_carry_idx] is not None:
                    dc = abs(rc[1] - placement[ad_carry_idx][1])
                    if h_idx < 7 and dc <= 1:
                        val += 52.0

                if val > best_val:
                    best_val = val
                    best_rc = rc

            if best_rc is None:
                best_rc = next(
                    (rc for rc in ALL_BOARD_HEXES if rc not in used_hexes and rc not in blocked_unknown_hexes),
                    next(rc for rc in ALL_BOARD_HEXES if rc not in used_hexes),
                )
            placement[u_idx] = best_rc
            used_hexes.add(best_rc)
            if best_rc[0] == 0:
                row0_seeded += 1

        h_list: List[int] = [rc[0] * 7 + rc[1] for rc in placement if rc is not None]
        cur_score = _evaluate_hex_idxs(h_list)

        # ---- 5. Stage 2: Pairwise 2-Opt & Single-Unit Relocation (up to 3 passes) ----
        occ_flags = [False] * 28
        for hi in h_list:
            occ_flags[hi] = True

        for _ in range(3):
            improved = False

            # Pass A: Single-unit relocate to empty legal hex
            for i in range(n_units):
                orig_h = h_list[i]
                best_h = orig_h
                best_sc = cur_score
                for cand_h in legal_hex_idxs[i]:
                    if occ_flags[cand_h]:
                        continue
                    h_list[i] = cand_h
                    cand_sc = _evaluate_hex_idxs(h_list)
                    if cand_sc > best_sc + 1e-6:
                        best_sc = cand_sc
                        best_h = cand_h
                h_list[i] = best_h
                if best_h != orig_h:
                    occ_flags[orig_h] = False
                    occ_flags[best_h] = True
                    cur_score = best_sc
                    improved = True

            # Pass B: Pairwise 2-Opt swaps between units
            for i in range(n_units):
                hi = h_list[i]
                ui_row = unary[i]
                for j in range(i + 1, n_units):
                    hj = h_list[j]
                    if ui_row[hj] <= HARD_ILLEGAL_PENALTY * 0.5:
                        continue
                    if unary[j][hi] <= HARD_ILLEGAL_PENALTY * 0.5:
                        continue
                    h_list[i] = hj
                    h_list[j] = hi
                    cand_sc = _evaluate_hex_idxs(h_list)
                    if cand_sc > cur_score + 1e-6:
                        cur_score = cand_sc
                        hi = hj
                        improved = True
                    else:
                        h_list[i] = hi
                        h_list[j] = hj

            if not improved:
                break

        pos_list: List[Tuple[int, int]] = [ALL_BOARD_HEXES[hi] for hi in h_list]

        # ---- 6. Assemble PositioningPlan + Exact Swap Evaluator ----
        assignments: Dict[Tuple[int, int], str] = {}
        unit_assignments: Dict[str, Tuple[int, int]] = {}
        unit_specs_map: Dict[str, BoardUnitSpec] = {}
        for i, sp in enumerate(specs):
            rc = pos_list[i]
            assignments[rc] = sp.key
            unit_assignments[sp.unit_id] = rc
            unit_specs_map[sp.unit_id] = sp

        carry_corner = pos_list[primary_carry_idx]

        # Build reusable exact evaluator for plan_next_swap() on arbitrary board permutations of these specs
        spec_sigs = [sp.canonical_sig for sp in specs]

        def _score_eval(board_map: Dict[Tuple[int, int], BoardUnitSpec]) -> float:
            used_slots: Set[int] = set()
            mapped: List[Optional[Tuple[int, int]]] = [None] * n_units
            unmatched_items: List[Tuple[Tuple[int, int], BoardUnitSpec]] = []

            for rc_b, bu in board_map.items():
                bsig = bu.canonical_sig
                found_i = -1
                for idx_s in range(n_units):
                    if idx_s not in used_slots and spec_sigs[idx_s] == bsig:
                        found_i = idx_s
                        break
                if found_i >= 0:
                    used_slots.add(found_i)
                    mapped[found_i] = rc_b
                else:
                    unmatched_items.append((rc_b, bu))

            for rc_b, bu in unmatched_items:
                found_i = -1
                for idx_s in range(n_units):
                    if idx_s not in used_slots and specs[idx_s].key == bu.key:
                        found_i = idx_s
                        break
                if found_i >= 0:
                    used_slots.add(found_i)
                    mapped[found_i] = rc_b

            eval_h = [
                (mapped[idx_s][0] * 7 + mapped[idx_s][1]) if mapped[idx_s] is not None else h_list[idx_s]
                for idx_s in range(n_units)
            ]
            raw_sc = _evaluate_hex_idxs(eval_h)
            stab_adj = sum(
                float(stability_weight)
                for idx_s in range(n_units)
                if specs[idx_s].current_rc == ALL_BOARD_HEXES[eval_h[idx_s]]
            )
            return raw_sc - stab_adj

        pure_plan_score = cur_score - sum(
            float(stability_weight)
            for idx_s in range(n_units)
            if specs[idx_s].current_rc == pos_list[idx_s]
        )

        # Add concise tactical reasons
        for i, sp in enumerate(specs):
            if has_ionic[i]:
                reasons.append(f"Nỏ Sét ({sp.key.title()}) căn cột Carry AP tại {pos_list[i]}")
            if has_evenshroud[i]:
                reasons.append(f"Giáp Vai ({sp.key.title()}) căn cột Carry AD tại {pos_list[i]}")
            if wants_isolation[i] and not exiles_isolated:
                reasons.append(f"Cô lập {sp.key.title()} tại {pos_list[i]}")
            if is_tf[i]:
                reasons.append(f"Twisted Fate Tango cạnh Carry tại {pos_list[i]}")
            if sp.key == "janna":
                reasons.append(f"Janna căn lốc cột {pos_list[i][1]} đối đầu địch")
        reasons.extend(threat.notes)

        solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PositioningPlan(
            assignments=assignments,
            unit_assignments=unit_assignments,
            unit_specs=unit_specs_map,
            score=round(pure_plan_score, 2),
            carry_corner=carry_corner,
            threat_profile=threat,
            active_rules=active_rules,
            reasons=reasons[:8],
            solve_time_ms=solve_ms,
            _score_eval=_score_eval,
        )

    def _seed_strange_duet(
        self,
        specs: List[BoardUnitSpec],
        unary: List[List[float]],
        placement: List[Optional[Tuple[int, int]]],
        used_hexes: Set[Tuple[int, int]],
        anchor_col: int,
        lock_right_corner: bool,
        primary_carry_idx: int,
        blocked_hexes: Optional[Set[Tuple[int, int]]] = None,
    ) -> None:
        """Seed Strange Duet onto mathematically exact mutually-non-adjacent odd-r hex pairs (adj_count == 1)."""
        front_idxs = [i for i, sp in enumerate(specs) if sp.is_frontline_archetype]
        back_idxs = [i for i, sp in enumerate(specs) if sp.is_ranged_archetype]
        front_idxs.sort(key=lambda i: specs[i].priority_score, reverse=True)
        back_idxs.sort(
            key=lambda i: (1 if i == primary_carry_idx else 0, specs[i].priority_score),
            reverse=True,
        )

        # If total units is odd, set aside the 1 weakest unit to be placed isolated (distance >= 2)
        odd_unit: Optional[int] = None
        if (len(front_idxs) + len(back_idxs)) % 2 == 1:
            if len(front_idxs) % 2 == 1 and (not back_idxs or len(back_idxs) % 2 == 0):
                odd_unit = front_idxs.pop()
            elif len(back_idxs) % 2 == 1 and (not front_idxs or len(front_idxs) % 2 == 0):
                odd_unit = back_idxs.pop()
            else:
                # Pick weakest overall
                if front_idxs and (not back_idxs or specs[front_idxs[-1]].priority_score <= specs[back_idxs[-1]].priority_score):
                    odd_unit = front_idxs.pop()
                elif back_idxs:
                    odd_unit = back_idxs.pop()

        n_front_pairs = len(front_idxs) // 2
        n_back_pairs = len(back_idxs) // 2
        n_mixed_pairs = 1 if (len(front_idxs) % 2 == 1 and len(back_idxs) % 2 == 1) else 0

        selected = _select_disjoint_pairs(
            n_front=n_front_pairs,
            n_back=n_back_pairs,
            n_mixed=n_mixed_pairs,
            anchor_col=anchor_col,
            lock_right_corner=lock_right_corner,
            blocked_hexes=blocked_hexes,
        )
        if selected is None:
            return
        front_pairs, back_pairs, mixed_pairs = selected

        # Assign back pairs (put primary carry on highest-unary hex of the best back pair!)
        b_cursor = 0
        for p0, p1 in back_pairs:
            u0 = back_idxs[b_cursor]
            u1 = back_idxs[b_cursor + 1]
            b_cursor += 2
            sc_direct = unary[u0][p0[0] * 7 + p0[1]] + unary[u1][p1[0] * 7 + p1[1]]
            sc_flip = unary[u0][p1[0] * 7 + p1[1]] + unary[u1][p0[0] * 7 + p0[1]]
            if sc_direct >= sc_flip:
                placement[u0], placement[u1] = p0, p1
            else:
                placement[u0], placement[u1] = p1, p0
            used_hexes.add(p0)
            used_hexes.add(p1)

        # Assign front pairs
        f_cursor = 0
        for p0, p1 in front_pairs:
            u0 = front_idxs[f_cursor]
            u1 = front_idxs[f_cursor + 1]
            f_cursor += 2
            sc_direct = unary[u0][p0[0] * 7 + p0[1]] + unary[u1][p1[0] * 7 + p1[1]]
            sc_flip = unary[u0][p1[0] * 7 + p1[1]] + unary[u1][p0[0] * 7 + p0[1]]
            if sc_direct >= sc_flip:
                placement[u0], placement[u1] = p0, p1
            else:
                placement[u0], placement[u1] = p1, p0
            used_hexes.add(p0)
            used_hexes.add(p1)

        # Assign mixed (Row 1 front + Row 2 back) pair if both counts were odd
        if mixed_pairs and f_cursor < len(front_idxs) and b_cursor < len(back_idxs):
            p_front, p_back = mixed_pairs[0]
            if p_front[0] > p_back[0]:
                p_front, p_back = p_back, p_front
            placement[front_idxs[f_cursor]] = p_front
            placement[back_idxs[b_cursor]] = p_back
            used_hexes.add(p_front)
            used_hexes.add(p_back)

        # Place odd leftover unit on a legal hex at distance >= 2 from all pairs so no pair becomes a triple
        if odd_unit is not None:
            best_iso: Optional[Tuple[int, int]] = None
            best_iso_sc = -1e18
            for h_idx, rc in enumerate(ALL_BOARD_HEXES):
                if rc in used_hexes:
                    continue
                if unary[odd_unit][h_idx] <= HARD_ILLEGAL_PENALTY * 0.5:
                    continue
                if all(_DIST_MATRIX[(rc, uh)] >= 2 for uh in used_hexes):
                    if unary[odd_unit][h_idx] > best_iso_sc:
                        best_iso_sc = unary[odd_unit][h_idx]
                        best_iso = rc
            if best_iso is not None:
                placement[odd_unit] = best_iso
                used_hexes.add(best_iso)

    # ---- Deploy Picker ----
    def pick_deploy_hex(
        self,
        current_board: Dict[Any, Any],
        incoming_unit: Any,
        target_comp: Optional[MetaComp] = None,
        directives: Optional[Any] = None,
        live_players: Optional[List[Any]] = None,
        visual_enemy_side: str = "center",
        mirror_side: bool = False,
    ) -> Tuple[int, int]:
        """Solve board with incoming unit added and return its optimal unoccupied legal hex."""
        existing_specs = self.build_unit_specs_from_board(current_board or {}, target_comp=target_comp)
        # Include ALL raw keys of current_board (including 'unknown' tracked units) so occupied hexes are never overwritten
        occupied: Set[Tuple[int, int]] = set()
        for raw_rc in (current_board or {}).keys():
            parsed_rc = _parse_rc_key(raw_rc)
            if parsed_rc is not None:
                occupied.add(parsed_rc)
        for sp in existing_specs:
            if sp.current_rc is not None:
                occupied.add(sp.current_rc)

        if isinstance(incoming_unit, BoardUnitSpec):
            inc_spec = BoardUnitSpec(
                unit_id="__incoming__",
                key=incoming_unit.key,
                star=incoming_unit.star,
                cost=incoming_unit.cost,
                role=incoming_unit.role,
                archetype=incoming_unit.archetype,
                attack_range=incoming_unit.attack_range,
                items=incoming_unit.items,
                traits=incoming_unit.traits,
                current_rc=None,
            )
        elif isinstance(incoming_unit, dict):
            inc_spec = self.make_unit_spec(
                unit_id="__incoming__",
                champ_key=incoming_unit.get("key", ""),
                star=int(incoming_unit.get("star") or incoming_unit.get("tier") or 1),
                items=incoming_unit.get("items") or (),
                current_rc=None,
            )
        elif isinstance(incoming_unit, str):
            inc_spec = self.make_unit_spec(unit_id="__incoming__", champ_key=incoming_unit)
        else:
            inc_spec = self.make_unit_spec(
                unit_id="__incoming__",
                champ_key=getattr(incoming_unit, "key", ""),
                star=int(getattr(incoming_unit, "star", 1) or 1),
                items=getattr(incoming_unit, "items", ()) or (),
                current_rc=None,
            )

        combined = existing_specs + [inc_spec]
        plan = self.solve_board(
            combined,
            target_comp=target_comp,
            directives=directives,
            live_players=live_players,
            visual_enemy_side=visual_enemy_side,
            mirror_side=mirror_side,
            stability_weight=10.0,
        )
        chosen = plan.unit_assignments.get("__incoming__")
        if chosen is not None and chosen not in occupied and not _is_row_hard_illegal(inc_spec, chosen[0]):
            return chosen

        # If solver swapped incoming onto an occupied hex, evaluate every free legal hex directly
        free_hexes = [rc for rc in ALL_BOARD_HEXES if rc not in occupied]
        if not free_hexes:
            return (0, 3) if inc_spec.is_frontline_archetype else (3, 6)

        if plan._score_eval is not None:
            fixed_map: Dict[Tuple[int, int], BoardUnitSpec] = {
                sp.current_rc: sp for sp in existing_specs if sp.current_rc is not None
            }
            best_free: Optional[Tuple[int, int]] = None
            best_sc = -1e18
            for rc in free_hexes:
                if _is_row_hard_illegal(inc_spec, rc[0]):
                    continue
                cand_map = dict(fixed_map)
                cand_map[rc] = inc_spec
                sc = plan._score_eval(cand_map)
                if sc > best_sc:
                    best_sc = sc
                    best_free = rc
            if best_free is not None:
                return best_free

        # Role-safe fallback scan
        pref_rows = (0, 1, 2) if inc_spec.is_frontline_archetype else (3, 2, 1)
        pref_cols = (3, 2, 4, 1, 5, 0, 6) if inc_spec.is_frontline_archetype else (
            (0, 6, 1, 5, 2, 4, 3) if mirror_side else (6, 0, 5, 1, 4, 2, 3)
        )
        for r in pref_rows:
            for c in pref_cols:
                if (r, c) not in occupied:
                    return (r, c)
        return free_hexes[0]

    # ---- Cycle-Optimal Zero-PingPong Swap Planner ----
    def plan_next_swap(
        self,
        current_board: Dict[Any, Any],
        plan: PositioningPlan,
        swap_cooldown_pairs: Optional[Iterable[Any]] = None,
        min_gain_threshold: float = 10.0,
        directives: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Plan the single highest-impact board drag with canonical duplicate matching & <= K-1 convergence.

        Priority:
            1. Direct 2-Cycle swap (fixes 2 units in 1 drag)
            2. Move to empty target hex (fixes 1 unit without displacing another)
            3. Highest-impact K-cycle reduction (fixes 1 unit & shrinks cycle length L -> L-1)
        Gated by `min_gain_threshold`, bypassed for hard violations (melee in Row 3, ranged in Row 0,
        broken Twin Guardians, Solo Plate, Solo Leveling, Strange Duet, or It's Me Baby).
        Respects `lock_board_units` / No Scout No Pivot by suppressing swaps for locked board units.
        """
        if not current_board or plan is None or not plan.assignments:
            return None
        if _dir_flag(directives, "lock_board_units") or "lock_board_units" in (plan.active_rules or ()):
            return None

        # 1. Build current board map {(r, c): BoardUnitSpec} (verified known units only) + track occupied unknown/unverified obstacle hexes
        cur_specs = self.build_unit_specs_from_board(current_board)
        cur_map: Dict[Tuple[int, int], BoardUnitSpec] = {
            sp.current_rc: sp for sp in cur_specs if sp.current_rc is not None
        }
        unknown_rcs: Set[Tuple[int, int]] = set()
        if isinstance(current_board, dict):
            for raw_k, raw_v in current_board.items():
                rc_u = _parse_rc_key(raw_k)
                if rc_u is not None and rc_u not in cur_map:
                    unknown_rcs.add(rc_u)
        if not cur_map:
            return None

        # 2. Build target map {(r, c): BoardUnitSpec} from plan
        target_map: Dict[Tuple[int, int], BoardUnitSpec] = {}
        if plan.unit_assignments and plan.unit_specs:
            for uid, rc in plan.unit_assignments.items():
                sp = plan.unit_specs.get(uid)
                if sp is not None:
                    target_map[rc] = sp
        if not target_map:
            for idx, (rc, ck) in enumerate(plan.assignments.items()):
                target_map[rc] = self.make_unit_spec(unit_id=f"tgt_{ck}#{idx}", champ_key=ck)

        # 3. Canonical Matching for identical (key, star, items) units -> 0 redundant swaps!
        matched_cur: Set[Tuple[int, int]] = set()
        matched_tgt: Set[Tuple[int, int]] = set()
        want: Dict[Tuple[int, int], Tuple[int, int]] = {}  # cur_rc -> target_rc

        # Pass 3a: Lock any unit ALREADY sitting on a target hex with identical canonical_sig
        for rc, cu in cur_map.items():
            tu = target_map.get(rc)
            if tu is not None and cu.canonical_sig == tu.canonical_sig:
                matched_cur.add(rc)
                matched_tgt.add(rc)

        # Pass 3b: Match remaining units by exact canonical_sig (min hex distance bijection)
        rem_cur_by_sig: Dict[Tuple[str, int, Tuple[str, ...]], List[Tuple[int, int]]] = {}
        rem_tgt_by_sig: Dict[Tuple[str, int, Tuple[str, ...]], List[Tuple[int, int]]] = {}
        for rc, cu in cur_map.items():
            if rc not in matched_cur:
                rem_cur_by_sig.setdefault(cu.canonical_sig, []).append(rc)
        for rc, tu in target_map.items():
            if rc not in matched_tgt:
                rem_tgt_by_sig.setdefault(tu.canonical_sig, []).append(rc)

        for sig, c_list in rem_cur_by_sig.items():
            t_list = rem_tgt_by_sig.get(sig)
            if not t_list:
                continue
            pairs_scored = sorted(
                ((_DIST_MATRIX[(crc, trc)], crc, trc) for crc in c_list for trc in t_list),
                key=lambda x: (x[0], x[1], x[2]),
            )
            for _, crc, trc in pairs_scored:
                if crc in matched_cur or trc in matched_tgt:
                    continue
                matched_cur.add(crc)
                matched_tgt.add(trc)
                if crc != trc:
                    want[crc] = trc

        # Pass 3c: Fallback matching by champion key (handles static comp plans with different star/items)
        for rc, cu in cur_map.items():
            if rc in matched_cur:
                continue
            tu = target_map.get(rc)
            if tu is not None and rc not in matched_tgt and cu.key == tu.key:
                matched_cur.add(rc)
                matched_tgt.add(rc)

        rem_cur_by_key: Dict[str, List[Tuple[int, int]]] = {}
        rem_tgt_by_key: Dict[str, List[Tuple[int, int]]] = {}
        for rc, cu in cur_map.items():
            if rc not in matched_cur:
                rem_cur_by_key.setdefault(cu.key, []).append(rc)
        for rc, tu in target_map.items():
            if rc not in matched_tgt:
                rem_tgt_by_key.setdefault(tu.key, []).append(rc)

        for ck, c_list in rem_cur_by_key.items():
            t_list = rem_tgt_by_key.get(ck)
            if not t_list:
                continue
            pairs_scored = sorted(
                ((_DIST_MATRIX[(crc, trc)], crc, trc) for crc in c_list for trc in t_list),
                key=lambda x: (x[0], x[1], x[2]),
            )
            for _, crc, trc in pairs_scored:
                if crc in matched_cur or trc in matched_tgt:
                    continue
                matched_cur.add(crc)
                matched_tgt.add(trc)
                if crc != trc:
                    want[crc] = trc

        if not want:
            return None

        # 4. Normalize Cooldown Pairs
        cooldown_edges: Set[frozenset[Tuple[int, int]]] = set()
        if swap_cooldown_pairs:
            for item in swap_cooldown_pairs:
                if isinstance(item, (set, frozenset)) and len(item) == 2:
                    pts = list(item)
                    p0, p1 = _parse_rc_key(pts[0]), _parse_rc_key(pts[1])
                    if p0 is not None and p1 is not None:
                        cooldown_edges.add(frozenset((p0, p1)))
                elif isinstance(item, (tuple, list)) and len(item) == 2:
                    p0, p1 = _parse_rc_key(item[0]), _parse_rc_key(item[1])
                    if p0 is not None and p1 is not None:
                        cooldown_edges.add(frozenset((p0, p1)))

        def _on_cooldown(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
            return frozenset((a, b)) in cooldown_edges

        # 5. Detect Hard Violations on Current Board
        active_set = set(plan.active_rules or ())
        cur_row0 = sum(1 for rc in cur_map if rc[0] == 0)
        cur_n = len(cur_map)
        cur_adj: Dict[Tuple[int, int], int] = {rc: 0 for rc in cur_map}
        cur_rcs = list(cur_map.keys())
        for i in range(len(cur_rcs)):
            for j in range(i + 1, len(cur_rcs)):
                if _DIST_MATRIX[(cur_rcs[i], cur_rcs[j])] == 1:
                    cur_adj[cur_rcs[i]] += 1
                    cur_adj[cur_rcs[j]] += 1

        violating_rcs: Set[Tuple[int, int]] = set()
        for rc, cu in cur_map.items():
            if _is_row_hard_illegal(cu, rc[0]):
                violating_rcs.add(rc)

        global_violation = False
        global_violation_reason = ""
        if "twin_guardians" in active_set and cur_n >= 2 and cur_row0 != 2:
            global_violation = True
            global_violation_reason = f"Vi phạm Twin Guardians ({cur_row0} tướng hàng 0 ≠ 2)"
        elif "solo_plate" in active_set and cur_row0 != 1:
            global_violation = True
            global_violation_reason = f"Vi phạm Solo Plate ({cur_row0} tướng hàng 0 ≠ 1)"
        elif "solo_leveling" in active_set and cur_n == 1:
            sole_rc, sole_u = next(iter(cur_map.items()))
            if sole_u.is_frontline_archetype and sole_rc != (0, 3):
                global_violation = True
                global_violation_reason = "Vi phạm Solo Leveling (đơn vị duy nhất chưa đứng trung tâm (0,3))"
        elif "strange_duet" in active_set and cur_n >= 2:
            bad_duet = [
                rc for rc, ac in cur_adj.items()
                if ac >= 2 or (cur_n % 2 == 0 and ac == 0)
            ]
            zero_cnt = sum(1 for ac in cur_adj.values() if ac == 0)
            if bad_duet or (cur_n % 2 == 1 and zero_cnt > 1):
                global_violation = True
                global_violation_reason = "Vi phạm Strange Duet (không tách cặp đôi adj==1)"
                violating_rcs.update(bad_duet)
        elif "its_me_baby" in active_set:
            pc_tgt = target_map.get((3, 6))
            pc_cur = cur_map.get((3, 6))
            if pc_tgt is not None and (pc_cur is None or pc_cur.key != pc_tgt.key):
                global_violation = True
                global_violation_reason = "Vi phạm It's Me, Baby (Carry chưa ở góc 3,6)"

        # 6. Gain Calculation Helper
        base_score = plan._score_eval(cur_map) if plan._score_eval is not None else None
        remaining_total_gain = max(0.0, plan.score - base_score) if base_score is not None else 0.0
        misplaced_cnt = len(want)

        def _simulate_gain(src_rc: Tuple[int, int], dst_rc: Tuple[int, int], is_two_cycle: bool, is_k_cycle: bool) -> float:
            if plan._score_eval is not None and base_score is not None:
                sim = dict(cur_map)
                u_s = sim.pop(src_rc)
                u_d = sim.pop(dst_rc, None)
                sim[dst_rc] = u_s
                if u_d is not None:
                    sim[src_rc] = u_d
                step_delta = plan._score_eval(sim) - base_score
                if is_k_cycle:
                    amortized = remaining_total_gain / float(max(1, misplaced_cnt - 1))
                    return max(step_delta, amortized) if remaining_total_gain >= min_gain_threshold else step_delta
                return step_delta

            # Fallback heuristic when plan has no _score_eval (e.g. manually constructed PositioningPlan)
            src_u = cur_map[src_rc]
            dst_u = cur_map.get(dst_rc)
            g = 22.0 if (src_u.is_primary_carry or src_u.is_main_tank) else 14.0
            if is_two_cycle and dst_u is not None:
                g += 22.0 if (dst_u.is_primary_carry or dst_u.is_main_tank) else 14.0
            if src_rc in violating_rcs or (dst_rc in violating_rcs):
                g += 120.0
            if global_violation:
                g += 80.0
            return g

        # 7. Categorize Candidates by Strict Priority (1: Direct 2-Cycle, 2: Empty Target Hex, 3: K-Cycle Reduction)
        p1_two_cycles: List[Tuple[Tuple[int, int], Tuple[int, int], float, bool, str]] = []
        seen_2c: Set[frozenset[Tuple[int, int]]] = set()
        for src_rc, dst_rc in want.items():
            if dst_rc in want and want[dst_rc] == src_rc:
                edge = frozenset((src_rc, dst_rc))
                if edge in seen_2c or _on_cooldown(src_rc, dst_rc):
                    continue
                seen_2c.add(edge)
                g = _simulate_gain(src_rc, dst_rc, is_two_cycle=True, is_k_cycle=False)
                local_viol = (src_rc in violating_rcs) or (dst_rc in violating_rcs)
                global_viol_fix = bool(global_violation and g > 0.0)
                is_viol = local_viol or global_viol_fix
                rsn = (
                    global_violation_reason
                    if global_viol_fix
                    else (
                        f"Sửa vị trí sai hàng: đổi {cur_map[src_rc].key}↔{cur_map[dst_rc].key}"
                        if is_viol
                        else f"Đổi 2 chiều (2-cycle) {cur_map[src_rc].key}↔{cur_map[dst_rc].key}"
                    )
                )
                p1_two_cycles.append((src_rc, dst_rc, g, is_viol, rsn))

        p2_empty_moves: List[Tuple[Tuple[int, int], Tuple[int, int], float, bool, str]] = []
        for src_rc, dst_rc in want.items():
            if dst_rc not in cur_map and dst_rc not in unknown_rcs and not _on_cooldown(src_rc, dst_rc):
                g = _simulate_gain(src_rc, dst_rc, is_two_cycle=False, is_k_cycle=False)
                local_viol = src_rc in violating_rcs
                global_viol_fix = bool(global_violation and g > 0.0)
                is_viol = local_viol or global_viol_fix
                rsn = (
                    global_violation_reason
                    if global_viol_fix
                    else (
                        f"Sửa vị trí sai hàng: kéo {cur_map[src_rc].key} → {dst_rc}"
                        if is_viol
                        else f"Di chuyển vào ô trống {cur_map[src_rc].key} → {dst_rc}"
                    )
                )
                p2_empty_moves.append((src_rc, dst_rc, g, is_viol, rsn))

        p3_k_cycles: List[Tuple[Tuple[int, int], Tuple[int, int], float, bool, str]] = []
        for src_rc, dst_rc in want.items():
            if dst_rc in cur_map and want.get(dst_rc) != src_rc and not _on_cooldown(src_rc, dst_rc):
                g = _simulate_gain(src_rc, dst_rc, is_two_cycle=False, is_k_cycle=True)
                local_viol = (src_rc in violating_rcs) or (dst_rc in violating_rcs)
                global_viol_fix = bool(global_violation and g > 0.0)
                is_viol = local_viol or global_viol_fix
                rsn = (
                    global_violation_reason
                    if global_viol_fix
                    else (
                        f"Sửa vị trí sai hàng (rút chu trình): {cur_map[src_rc].key} → {dst_rc}"
                        if is_viol
                        else f"Rút gọn chu trình (K-cycle): {cur_map[src_rc].key} → {dst_rc}"
                    )
                )
                p3_k_cycles.append((src_rc, dst_rc, g, is_viol, rsn))

        # Select best candidate honoring Priority 1 > Priority 2 > Priority 3 & min_gain_threshold gate
        for bucket in (p1_two_cycles, p2_empty_moves, p3_k_cycles):
            if not bucket:
                continue
            eligible = [
                item for item in bucket
                if item[3] or item[2] >= float(min_gain_threshold)
            ]
            if not eligible:
                continue
            eligible.sort(
                key=lambda item: (
                    1 if item[3] else 0,
                    item[2],
                    cur_map[item[0]].priority_score,
                ),
                reverse=True,
            )
            src_rc, dst_rc, gain, is_viol, reason = eligible[0]
            dst_u = cur_map.get(dst_rc)
            return {
                "src_rc": src_rc,
                "dst_rc": dst_rc,
                "src_key": cur_map[src_rc].key,
                "dst_key": dst_u.key if dst_u is not None else "",
                "gain": round(float(gain), 2),
                "is_violation": bool(is_viol),
                "reason": reason,
            }

        return None
