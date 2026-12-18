"""Phase-Gated Tactical FSM Planner fusing GameState, MetaTFT Positioning, Item/Augment/Econ Planners, and Qwen LLM into 26 Symbolic Actions."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import is_dataclass, replace as dc_replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    ITEM_ROLE_MAP,
    ITEM_TO_RECIPE,
    ITEM_VI_NAMES,
    ORNN_ARTIFACTS,
    classify_item_power,
    is_non_equippable_special_item,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)

try:
    from ..data.game_constants import UNIQUE_PER_CHAMP_ITEMS
except ImportError:
    UNIQUE_PER_CHAMP_ITEMS = {
        "sunfirecape",
        "morellonomicon",
        "redbuff",
        "bluebuff",
        "guardianangel",
        "quicksilver",
        "ionicspark",
        "spectralgauntlet",
        "voidstaff",
        "lastwhisper",
        "thiefsgloves",
    }

try:
    from ..data.game_constants import CANT_REFORGE_ITEMS
except ImportError:
    CANT_REFORGE_ITEMS = {
        "chaliceofpower",
        "randuinsomen",
        "zekesherald",
        "zzrotportal",
        "aegisofthelegion",
        "bansheesveil",
        "locketoftheironsolari",
        "shroudofstillness",
        "zephyr",
        "virtueofthemartyr",
        "needlesslybiggem",
        "obsidiancleaver",
        "spite",
        "moonstone",
        "eternalflame",
        "knightsvow",
    }

try:
    from ..data.game_constants import TACTICIAN_ITEMS
except ImportError:
    TACTICIAN_ITEMS = {"tacticianscrown", "tacticianscape", "tacticiansshield"}

try:
    from ..data.game_constants import RANGE_EXTENDER_ITEMS
except ImportError:
    RANGE_EXTENDER_ITEMS = {"snipersfocus", "rapidfirecannon", "fishbones"}

try:
    from ..data.game_constants import PANDORA_PANIC_HP
except ImportError:
    PANDORA_PANIC_HP = 25

from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..engine.game_state import TFTGameStateTracker
from ..engine.planners import (
    AugmentAdvisor,
    AugmentContext,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    breaks_interest,
    build_counter_positioning,
    infer_play_style,
    is_board_stabilized,
    is_frontline_champ,
    parse_stage,
    plan_carousel_orbit,
)

try:
    from ..engine.planners import effective_eco_cap
except ImportError:
    def effective_eco_cap(directives: Optional[AugmentDirectives], hp: int = 100) -> int:
        if directives is None:
            return 50
        cap = int(getattr(directives, "interest_cap", 50) or 0)
        free_roll_cap = int(getattr(directives, "free_roll_gold_cap", 0) or 0)
        if free_roll_cap > cap and int(hp) > 45 and cap > 0:
            return max(cap, free_roll_cap)
        return cap

try:
    from ..engine.planners import is_item_role_allowed_for_champ
except ImportError:
    _FALLBACK_ARTIFACT_ROLES: Dict[str, str] = {
        normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS
    }

    def is_item_role_allowed_for_champ(
        champ_key: str,
        item_key: str,
        db: MetaTFTDatabase,
        comp_item_plan: Optional[Any] = None,
        target_comp: Optional[MetaComp] = None,
    ) -> Tuple[bool, str]:
        """Fallback role-fit guard matching Challenger item/role rules when planners helper is unavailable."""
        ck = normalize_champ_key(str(champ_key or ""))
        if not ck or ck == "unknown":
            return False, "unknown_champ"
        ik = normalize_item_key(str(item_key or ""))
        if not ik:
            return True, "empty_item"
        if is_non_equippable_special_item(ik):
            return False, "non_equippable"
        base_ik = ItemCraftPlanner._base_bis_key(ik)
        if target_comp is not None and getattr(target_comp, "items", None):
            bis_raw = (target_comp.items or {}).get(ck) or []
            bis_norm = {
                ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                for x in bis_raw
                if normalize_item_key(str(x))
            }
            if base_ik in bis_norm or ik in bis_norm:
                return True, "explicit_bis"
        if comp_item_plan is not None:
            raw_map: Any = None
            if hasattr(comp_item_plan, "champ_bis") and isinstance(getattr(comp_item_plan, "champ_bis", None), dict):
                raw_map = comp_item_plan.champ_bis
            elif isinstance(comp_item_plan, dict):
                raw_map = (
                    comp_item_plan.get("champ_bis")
                    or comp_item_plan.get("per_champ")
                    or comp_item_plan.get("items")
                    or comp_item_plan.get("allocations")
                    or comp_item_plan
                )
            if isinstance(raw_map, dict):
                entry = raw_map.get(ck)
                raw_lst = (entry.get("items") or entry.get("bis")) if isinstance(entry, dict) else entry
                if isinstance(raw_lst, (list, tuple, set)):
                    plan_norm = {
                        ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                        for x in raw_lst
                        if normalize_item_key(str(x))
                    }
                    if base_ik in plan_norm or ik in plan_norm:
                        return True, "explicit_bis"
        if "emblem" in ik:
            incompat_fn = getattr(db, "champ_has_incompatible_trait", None)
            if callable(incompat_fn) and incompat_fn(ck, ik):
                return False, "emblem_incompatible"
            return True, "emblem_compatible"
        if ik in BASE_COMPONENTS_VI or ik in TACTICIAN_ITEMS or ik in ("thiefsgloves", "thiefsglovesradiant"):
            return True, "flex_or_component"
        i_role = ITEM_ROLE_MAP.get(base_ik) or _FALLBACK_ARTIFACT_ROLES.get(ik) or ""
        ch = db.champions.get(ck) if db is not None else None
        u_role = (ch.role if ch else "") or ""
        if not i_role or i_role == "flex" or not u_role or i_role == u_role:
            return True, "role_match"
        if u_role == "tank":
            return (i_role == "tank"), f"tank_vs_{i_role}"
        if u_role == "bruiser":
            return (i_role in ("bruiser", "ad", "tank")), f"bruiser_vs_{i_role}"
        if u_role == "ad":
            return (i_role == "ad"), f"ad_vs_{i_role}"
        if u_role == "ap":
            if is_frontline_champ(ck, db):
                return (i_role in ("ap", "bruiser", "tank")), f"ap_bruiser_vs_{i_role}"
            return (i_role == "ap"), f"ap_vs_{i_role}"
        return True, "default"

from ..vision.scanners import BoardVisionScanner
from .actions import ActionInvariantValidator, ActionType, AgentAction
from .som_grounder import SetOfMarksGrounder

try:
    from ..engine.positioning import PositioningEngine
except ImportError:
    PositioningEngine = None  # type: ignore[assignment,misc]

try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except ImportError:
    def get_tier_s_blueprint(_comp_or_key: Any) -> Optional[Dict[str, Any]]:
        return None

_REMOVER_KEYS = ("magneticremover", "goldenitemremover")
_ORNN_ARTIFACT_KEYS_FSM = {normalize_item_key(a["key"]) for a in ORNN_ARTIFACTS}
_COMPONENT_ROLE_MAP: Dict[str, str] = {
    "bfsword": "ad",
    "recurvebow": "ad",
    "sparringgloves": "ad",
    "needlesslylargerod": "ap",
    "tearofthegoddess": "ap",
    "chainvest": "tank",
    "negatroncloak": "tank",
    "giantsbelt": "tank",
}


def _canon_emblem_key(ik: str) -> str:
    """Normalize Set-suffixed emblem keys (e.g. bodyguard19emblem -> bodyguardemblem) for blueprint lookup."""
    nk = normalize_item_key(str(ik or ""))
    if not nk or "emblem" not in nk:
        return nk
    return re.sub(r"\d+(?=emblem$)", "", nk)


def _sg_get(sg: Any, key: str, default: Any = None) -> Any:
    """Safely read attribute or dict key from an ActiveStepGuide / dict without raising."""
    if sg is None:
        return default
    if isinstance(sg, dict):
        return sg.get(key, default)
    return getattr(sg, key, default)


def _sg_champ_set(sg: Any, *keys: str) -> Set[str]:
    """Extract normalized champion keys from one or more step_guide fields."""
    out: Set[str] = set()
    if sg is None:
        return out
    for k in keys:
        raw = _sg_get(sg, k)
        if not raw:
            continue
        items = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, (list, tuple, set)) else []
        for entry in items:
            ck = normalize_champ_key(str(entry or ""))
            if ck and ck != "unknown":
                out.add(ck)
    return out


def _sg_phase(sg: Any) -> str:
    """Return normalized step phase code (e.g. S2_OPENER, S3_BRIDGE, S4_ROLLDOWN, S5_CAPOUT)."""
    for k in ("step_id", "phase_id", "step_code", "phase", "step_key"):
        val = _sg_get(sg, k)
        if val:
            s = str(val).strip().upper()
            if s:
                return s
    return ""


def _sg_item_holder_map(sg: Any) -> Dict[str, Set[str]]:
    """Parse step_guide.item_holder_map ({final_carry: holder | [holders]}) into normalized sets."""
    raw = _sg_get(sg, "item_holder_map") or _sg_get(sg, "item_holders")
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Set[str]] = {}
    for raw_carry, raw_holders in raw.items():
        ck = normalize_champ_key(str(raw_carry or ""))
        if not ck or ck == "unknown":
            continue
        h_list = [raw_holders] if isinstance(raw_holders, str) else (
            list(raw_holders) if isinstance(raw_holders, (list, tuple, set)) else []
        )
        h_set = {
            normalize_champ_key(str(h or ""))
            for h in h_list
            if normalize_champ_key(str(h or "")) and normalize_champ_key(str(h or "")) != "unknown"
        }
        if h_set:
            out[ck] = h_set
    return out


def _sg_missions_list(sg: Any) -> List[Any]:
    raw = (
        _sg_get(sg, "unlock_missions")
        or _sg_get(sg, "active_unlock_missions")
        or _sg_get(sg, "missions")
        or ()
    )
    return list(raw) if isinstance(raw, (list, tuple, set)) else []


def _sg_mission_is_completed(m: Any) -> bool:
    if isinstance(m, dict):
        return bool(m.get("completed", m.get("is_completed", m.get("done", False))))
    return bool(getattr(m, "completed", getattr(m, "is_completed", getattr(m, "done", False))))


def _sg_mission_kind(m: Any) -> str:
    raw = (
        (m.get("kind") or m.get("mission_type") or m.get("type") or "")
        if isinstance(m, dict)
        else (getattr(m, "kind", "") or getattr(m, "mission_type", "") or getattr(m, "type", "") or "")
    )
    return str(raw).strip().lower()


def _sg_mission_is_urgent(m: Any) -> bool:
    if isinstance(m, dict):
        return bool(m.get("urgent", False))
    return bool(getattr(m, "urgent", False))


def _sg_active_bridge_champs(sg: Any) -> Set[str]:
    """Return unlock bridge champion keys needed for active incomplete unlock missions.

    When `step_guide` has an explicit `unlock_bridge_champs` attribute/key (even empty `[]`),
    trust `step_guide.unlock_bridge_champs` directly without scraping `m.bridge_champs` from
    non-urgent / outside-window missions. Only fall back to `m.bridge_champs` when
    `unlock_bridge_champs` is missing (`None`) AND `bool(m.urgent)` is True.
    """
    if sg is None:
        return set()
    _MISSING = object()
    if isinstance(sg, dict):
        explicit_raw = sg.get("unlock_bridge_champs", _MISSING)
    else:
        explicit_raw = getattr(sg, "unlock_bridge_champs", _MISSING)
    has_explicit_bridge = (explicit_raw is not _MISSING) and (explicit_raw is not None)
    missions = _sg_missions_list(sg)

    if has_explicit_bridge:
        raw_bridge = _sg_champ_set(sg, "unlock_bridge_champs")
        if not raw_bridge:
            return set()
        if missions and not any(not _sg_mission_is_completed(m) for m in missions):
            return set()
        return raw_bridge

    if not missions:
        return set()
    bridge_missions = [
        m for m in missions
        if _sg_mission_kind(m) in ("field_bridge_units", "field_trait_count")
        or "bridge" in _sg_mission_kind(m)
        or "field" in _sg_mission_kind(m)
    ]
    if not bridge_missions:
        return set()
    urgent_incomplete_bridge = [
        m for m in bridge_missions
        if (not _sg_mission_is_completed(m)) and _sg_mission_is_urgent(m)
    ]
    if not urgent_incomplete_bridge:
        return set()
    out: Set[str] = set()
    for m in urgent_incomplete_bridge:
        for fld in ("bridge_champs", "champs", "required_champs"):
            vals = m.get(fld) if isinstance(m, dict) else getattr(m, fld, None)
            if isinstance(vals, (list, tuple, set)):
                for v in vals:
                    ck = normalize_champ_key(str(v or ""))
                    if ck and ck != "unknown":
                        out.add(ck)
    return out


def _sg_has_incomplete_missions(sg: Any) -> bool:
    """Return True when step_guide has at least one incomplete mission (or no mission list restricting hold)."""
    if sg is None:
        return False
    missions = _sg_missions_list(sg)
    if not missions:
        return True
    return any(not _sg_mission_is_completed(m) for m in missions)


def _sg_extract_step_positioning(sg: Any) -> Dict[Tuple[int, int], str]:
    """Normalize step_guide.step_positioning into {(row, col): champ_key} supporting both key orientations."""
    raw = _sg_get(sg, "step_positioning")
    if not isinstance(raw, dict) or not raw:
        return {}
    out: Dict[Tuple[int, int], str] = {}
    for k, v in raw.items():
        # Format A: {(r, c): champ_key} or {"r,c": champ_key}
        rc_k: Optional[Tuple[int, int]] = None
        if isinstance(k, (tuple, list)) and len(k) == 2:
            try:
                rc_k = (int(k[0]), int(k[1]))
            except (TypeError, ValueError):
                rc_k = None
        elif isinstance(k, str) and "," in k:
            parts = k.split(",")
            if len(parts) == 2:
                try:
                    rc_k = (int(parts[0].strip()), int(parts[1].strip()))
                except (TypeError, ValueError):
                    rc_k = None
        if rc_k is not None:
            ck = normalize_champ_key(str(v or ""))
            if 0 <= rc_k[0] <= 3 and 0 <= rc_k[1] <= 6 and ck and ck != "unknown":
                out[rc_k] = ck
            continue
        # Format B: {champ_key: (r, c)} or {champ_key: [(r, c), ...]}
        ck_key = normalize_champ_key(str(k or ""))
        if not ck_key or ck_key == "unknown":
            continue
        if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            rc_v = (int(v[0]), int(v[1]))
            if 0 <= rc_v[0] <= 3 and 0 <= rc_v[1] <= 6 and rc_v not in out:
                out[rc_v] = ck_key
        elif isinstance(v, (list, tuple)):
            for cand in v:
                if isinstance(cand, (tuple, list)) and len(cand) == 2:
                    try:
                        rc_c = (int(cand[0]), int(cand[1]))
                    except (TypeError, ValueError):
                        continue
                    if 0 <= rc_c[0] <= 3 and 0 <= rc_c[1] <= 6 and rc_c not in out:
                        out[rc_c] = ck_key
                        break
    return out


def _build_step_pos_comp(
    target_comp: Optional[MetaComp],
    sg_step_pos: Dict[Tuple[int, int], str],
    sg_active_board: Set[str],
) -> Optional[MetaComp]:
    """Return a non-mutating MetaComp overlay aligning PositioningEngine with Stage 2-4 step_positioning."""
    if not sg_step_pos:
        return target_comp
    step_pos_by_champ: Dict[str, List[Tuple[int, int]]] = {}
    for rc, ck in sg_step_pos.items():
        step_pos_by_champ.setdefault(ck, []).append(rc)
    if target_comp is not None and is_dataclass(target_comp):
        merged_pos: Dict[str, List[Tuple[int, int]]] = {
            ck: list(rcs) for ck, rcs in (getattr(target_comp, "positioning", None) or {}).items()
        }
        for ck, rcs in step_pos_by_champ.items():
            prev = [x for x in merged_pos.get(ck, []) if x not in rcs]
            merged_pos[ck] = list(rcs) + prev
        merged_pro = dict(getattr(target_comp, "pro_positioning", None) or {})
        merged_pro.update(sg_step_pos)
        try:
            return dc_replace(target_comp, pro_positioning=merged_pro, positioning=merged_pos)
        except Exception:
            return target_comp
    if target_comp is None:
        return MetaComp(
            title="Step Guide",
            champs=sorted(sg_active_board | set(sg_step_pos.values())),
            positioning=step_pos_by_champ,
            pro_positioning=dict(sg_step_pos),
        )
    return target_comp


class TacticalFSMPlanner:
    """Produces a priority-ordered, invariant-checked, coordinate-grounded list of symbolic TFT actions."""

    def __init__(
        self,
        db: MetaTFTDatabase,
        item_planner: ItemCraftPlanner,
        augment_advisor: AugmentAdvisor,
        grounder: Optional[SetOfMarksGrounder] = None,
        comp_selector: Optional[DynamicCompSelector] = None,
    ) -> None:
        self.db = db
        self.item_planner = item_planner
        self.augment_advisor = augment_advisor
        self.grounder = grounder or SetOfMarksGrounder()
        self.comp_selector = comp_selector
        self.pos_engine = PositioningEngine(db) if PositioningEngine is not None else None

    def _champ_name(self, ck: str) -> str:
        ch = self.db.champions.get(ck)
        return ch.name if ch else ck.title()

    def _champ_cost(self, ck: str) -> int:
        ch = self.db.champions.get(ck)
        return int(ch.cost) if ch else 1

    def _is_frontline_unit(self, champ_key: str, items: Optional[Sequence[Any]] = None) -> bool:
        """Delegate frontline/backline classification directly to planners.is_frontline_champ (supports attack_range & range extenders)."""
        ck = normalize_champ_key(champ_key)
        if not ck or ck == "unknown":
            return False
        norm_items = [normalize_item_key(str(x)) for x in (items or []) if normalize_item_key(str(x))]
        try:
            return bool(is_frontline_champ(ck, self.db, norm_items))
        except TypeError:
            if set(norm_items) & set(RANGE_EXTENDER_ITEMS):
                return False
            ch = self.db.champions.get(ck)
            if ch is not None:
                atk_r = int(getattr(ch, "attack_range", 1) or 1)
                if atk_r >= 3:
                    return False
                if is_frontline_champ(ck, self.db):
                    return True
                return atk_r <= 2
            return bool(is_frontline_champ(ck, self.db))

    def _is_frontline_champ(self, ck: str, items: Optional[Sequence[Any]] = None) -> bool:
        return self._is_frontline_unit(ck, items)

    def _is_row_compatible(self, ck: str, row: int, items: Optional[Sequence[Any]] = None) -> bool:
        ck_norm = normalize_champ_key(ck)
        if not ck_norm or ck_norm == "unknown":
            return True
        norm_items = [normalize_item_key(str(x)) for x in (items or []) if normalize_item_key(str(x))]
        if set(norm_items) & set(RANGE_EXTENDER_ITEMS):
            return row > 0
        ch = self.db.champions.get(ck_norm)
        if ch is None:
            return True
        role = str(getattr(ch, "role", "") or "").lower()
        atk_range = int(getattr(ch, "attack_range", 1) or 1)
        if role == "tank" and row >= 3:
            return False
        if role == "bruiser" and atk_range <= 2 and row >= 3:
            return False
        if atk_range >= 3 and row <= 0:
            return False
        if role in ("ad", "ap") and atk_range >= 2 and row <= 0:
            return False
        return True

    @staticmethod
    def _unit_team_slots(u: Dict[str, Any], directives: Optional[AugmentDirectives] = None) -> int:
        """Return board team slots occupied by `u` (2 for Baron Nashor or Golden Dragon Mogul's Mail holder)."""
        uk = normalize_champ_key(str(u.get("key") or ""))
        if uk == "baronnashor":
            return 2
        if directives is not None and bool(getattr(directives, "golden_dragon", False)):
            norm_items = {normalize_item_key(str(x)) for x in (u.get("items") or []) if x}
            if "mogulsmail" in norm_items:
                return 2
        return 1

    @staticmethod
    def _count_completed_items(raw_items: Any) -> int:
        norm_list = [normalize_item_key(str(x)) for x in (raw_items or []) if normalize_item_key(str(x))]
        if not norm_list:
            return 0
        if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in norm_list):
            return 1
        return sum(
            1
            for x in norm_list
            if x not in BASE_COMPONENTS_VI and x not in CONSUMABLE_KEYS and not is_non_equippable_special_item(x)
        )

    def _emblem_trait_names(self, item_key: str) -> List[str]:
        """Resolve an Emblem item key to display trait name(s) matching ChampionInfo.traits."""
        ik = normalize_item_key(item_key)
        if not ik or "emblem" not in ik:
            return []
        out: List[str] = []
        traits_map = getattr(self.db, "traits_map", None) or {}
        get_incompat = getattr(self.db, "get_emblem_incompatible_traits", None)
        if callable(get_incompat):
            try:
                for t_api in get_incompat(ik):
                    disp = traits_map.get(t_api) or traits_map.get(str(t_api).rstrip("0123456789")) or ""
                    if disp and disp not in out:
                        out.append(disp)
            except Exception:
                pass
        if not out:
            stem = ik.replace("emblem", "")
            if len(stem) >= 3:
                for api_t, disp_t in traits_map.items():
                    api_clean = strip_accents(str(api_t)).lower()
                    disp_clean = "".join(c for c in strip_accents(str(disp_t)).lower() if c.isalnum())
                    if (stem in api_clean or stem in disp_clean) and disp_t not in out:
                        out.append(disp_t)
                        break
        return out

    def _copy_count(self, state_dict: Dict[str, Any], ck: str) -> Tuple[int, int]:
        """Return (one_star_count, two_star_count) across board + bench."""
        c1, c2 = 0, 0
        for u in list((state_dict.get("board") or {}).values()) + list((state_dict.get("bench") or {}).values()):
            if u.get("key") == ck:
                st = int(u.get("star", 1))
                if st == 1:
                    c1 += 1
                elif st == 2:
                    c2 += 1
        return c1, c2

    def _bench_copy_count(self, state_dict: Dict[str, Any], ck: str) -> Tuple[int, int]:
        """Return (one_star_count, two_star_count) on bench ONLY (during combat, board units cannot merge mid-fight)."""
        c1, c2 = 0, 0
        for u in (state_dict.get("bench") or {}).values():
            if normalize_champ_key(str(u.get("key") or "")) == ck:
                st = int(u.get("star", 1))
                if st == 1:
                    c1 += 1
                elif st == 2:
                    c2 += 1
        return c1, c2

    def _has_three_star(self, state_dict: Dict[str, Any], ck: str) -> bool:
        for u in list((state_dict.get("board") or {}).values()) + list((state_dict.get("bench") or {}).values()):
            if u.get("key") == ck and int(u.get("star", 1)) >= 3:
                return True
        return False

    def _trait_synergy_delta(
        self,
        board: Dict[str, Dict[str, Any]],
        cand_ck: str,
        comp_traits: Set[str],
        directives: Optional[AugmentDirectives] = None,
    ) -> float:
        """Score trait breakpoint synergy gained by adding `cand_ck` to `board` (incl. board Emblems, vertical scaling & Built Different)."""
        ck = normalize_champ_key(cand_ck)
        if not ck or ck == "unknown":
            return 0.0
        ch_cand = self.db.champions.get(ck)
        if not ch_cand or not ch_cand.traits:
            return 0.0
        unique_board = {
            normalize_champ_key(u.get("key", ""))
            for u in board.values()
            if u.get("key") and u.get("key") != "unknown"
        }
        if ck in unique_board:
            return 0.0

        trait_counts: Counter[str] = Counter()
        for b_ck in unique_board:
            ch_b = self.db.champions.get(b_ck)
            if ch_b:
                for tr in ch_b.traits:
                    trait_counts[tr] += 1
        # Count equipped Emblems on board into trait_counts
        for bu in board.values():
            for raw_it in (bu.get("items") or []):
                ik = normalize_item_key(str(raw_it))
                if ik and "emblem" in ik:
                    for tr in self._emblem_trait_names(ik):
                        trait_counts[tr] += 1

        bp_map = getattr(self.db, "trait_breakpoints", None) or {}
        is_built_different = bool(getattr(directives, "built_different", False)) if directives is not None else False
        delta = 0.0
        for tr in ch_cand.traits:
            before = trait_counts[tr]
            after = before + 1
            tr_norm = strip_accents(tr).lower()
            raw_bps = bp_map.get(tr) or bp_map.get(tr_norm) or [2, 4, 6]
            bps = [int(b) for b in raw_bps if int(b) > 0] if isinstance(raw_bps, (list, tuple, set)) else [2, 4, 6]
            is_comp_trait = (tr in comp_traits) or (tr_norm in comp_traits)
            crossed = [bp for bp in bps if before < bp <= after]
            if is_built_different:
                if crossed:
                    delta -= 35.0
                continue
            if crossed:
                bp_hit = max(crossed)
                if bp_hit >= 6:
                    delta += 28.0 if is_comp_trait else 20.0
                elif bp_hit >= 4:
                    delta += 19.0 if is_comp_trait else 13.0
                else:
                    delta += 14.0 if is_comp_trait else 9.0
            elif any(after + 1 == bp for bp in bps):
                delta += 3.0 if is_comp_trait else 1.5
        return delta

    def _unit_combat_score(
        self,
        unit: Dict[str, Any],
        board_without: Dict[str, Dict[str, Any]],
        target_set: Set[str],
        llm_in_set: Set[str],
        comp_traits: Set[str],
        directives: Optional[AugmentDirectives] = None,
        step_active_targets: Optional[Set[str]] = None,
        unlock_bridge_champs: Optional[Set[str]] = None,
    ) -> float:
        """Unified combat power score combining star level, cost (+7-cost legendary), target/LLM, step/unlock bridges, item power (TG de-duped), and traits."""
        uk = normalize_champ_key(unit.get("key", ""))
        if not uk or uk == "unknown":
            return 8.0
        star = max(1, int(unit.get("star", 1)))
        cost = self._champ_cost(uk)
        star_base = 65.0 if star >= 3 else (28.0 if star == 2 else 10.0)
        cost_mult = 15.0 if star >= 3 else (9.5 if star == 2 else 5.5)
        score = star_base + cost * cost_mult
        if cost >= 7:
            score += 16.0
        if uk in target_set:
            score += 10.0
        if uk in llm_in_set:
            score += 8.0
        if step_active_targets or unlock_bridge_champs:
            already_on_board_wo = any(
                normalize_champ_key(bu.get("key", "")) == uk for bu in board_without.values()
            )
            if not already_on_board_wo:
                if step_active_targets and uk in step_active_targets:
                    score += 8.0
                if unlock_bridge_champs and uk in unlock_bridge_champs:
                    score += 14.0
        norm_items = [normalize_item_key(str(x)) for x in (unit.get("items") or []) if normalize_item_key(str(x))]
        tg_item = next((x for x in norm_items if x in ("thiefsgloves", "thiefsglovesradiant")), None)
        if tg_item is not None:
            score += classify_item_power(tg_item)
        else:
            for it_k in norm_items:
                score += classify_item_power(it_k)
        score += self._trait_synergy_delta(board_without, uk, comp_traits, directives=directives)
        return score

    def _is_item_role_allowed(
        self,
        champ_key: str,
        item_key: str,
        comp_item_plan: Optional[Any] = None,
        target_comp: Optional[MetaComp] = None,
        allow_emergency_bruiser_on_tank: bool = False,
    ) -> bool:
        plan_arg = comp_item_plan if hasattr(comp_item_plan, "champ_bis") else None
        try:
            res = is_item_role_allowed_for_champ(
                champ_key,
                item_key,
                self.db,
                comp_item_plan=plan_arg,
                target_comp=target_comp,
                allow_emergency_bruiser_on_tank=allow_emergency_bruiser_on_tank,
            )
        except TypeError:
            res = is_item_role_allowed_for_champ(champ_key, item_key, self.db)
        return bool(res[0]) if isinstance(res, tuple) else bool(res)

    def _find_best_unit_for_item(
        self,
        board: Dict[str, Dict[str, Any]],
        champ_key: str,
        target_set: Set[str],
        allowed_loose: Optional[Set[str]] = None,
        forbid_unrelated_loose: bool = False,
        allow_fallback: bool = False,
        item_key: str = "",
        non_target_holder_only: bool = False,
        max_fallback_star: int = 3,
        target_comp: Optional[MetaComp] = None,
        prefer_non_carry: bool = False,
        item_cooldown_locs: Optional[Set[Tuple[str, Any]]] = None,
        comp_item_plan: Optional[Any] = None,
        allow_emergency_bruiser_on_tank: bool = False,
        bypass_role_guard: bool = False,
        min_star: int = 0,
        allow_unique_unverified: bool = False,
        exclude_champs: Optional[Set[str]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Find the best verified board unit (rc) eligible to receive an item or 2-component craft."""
        if item_key and is_non_equippable_special_item(item_key):
            return None
        norm_ik = normalize_item_key(item_key) if item_key else ""
        base_ik = ItemCraftPlanner._base_bis_key(norm_ik) if norm_ik else ""
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}
        requires_empty_slots = norm_ik in ("thiefsgloves", "thiefsglovesradiant")
        is_emblem = "emblem" in norm_ik
        is_tactician = norm_ik in TACTICIAN_ITEMS
        prefer_low_value = bool(prefer_non_carry or is_tactician)
        item_role = (ITEM_ROLE_MAP.get(base_ik) or artifact_roles.get(norm_ik) or "") if norm_ik else ""
        want_ck = normalize_champ_key(champ_key) if champ_key else ""
        item_cd = item_cooldown_locs or set()

        comp_items_norm: Dict[str, Set[str]] = {}
        if target_comp is not None and getattr(target_comp, "items", None):
            for ck_i, bis_i in (target_comp.items or {}).items():
                nck = normalize_champ_key(ck_i)
                if nck and bis_i:
                    comp_items_norm[nck] = {
                        ItemCraftPlanner._base_bis_key(normalize_item_key(x))
                        for x in bis_i
                        if normalize_item_key(x)
                    }
        plan_items_norm: Dict[str, Set[str]] = {}
        if comp_item_plan is not None:
            raw_plan_map: Any = None
            if hasattr(comp_item_plan, "champ_bis") and isinstance(getattr(comp_item_plan, "champ_bis", None), dict):
                raw_plan_map = comp_item_plan.champ_bis
            elif isinstance(comp_item_plan, dict):
                raw_plan_map = (
                    comp_item_plan.get("champ_bis")
                    or comp_item_plan.get("per_champ")
                    or comp_item_plan.get("items")
                    or comp_item_plan.get("allocations")
                    or comp_item_plan
                )
            if isinstance(raw_plan_map, dict):
                for ck_p, bis_p in raw_plan_map.items():
                    nck_p = normalize_champ_key(str(ck_p))
                    if not nck_p:
                        continue
                    raw_lst_p = (
                        bis_p.get("items") or bis_p.get("bis")
                        if isinstance(bis_p, dict)
                        else bis_p
                    )
                    if isinstance(raw_lst_p, (list, tuple, set)):
                        norm_p = {
                            ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                            for x in raw_lst_p
                            if normalize_item_key(str(x))
                        }
                        if norm_p:
                            plan_items_norm.setdefault(nck_p, set()).update(norm_p)

        incompat_fn = getattr(self.db, "champ_has_incompatible_trait", None)
        unique_unlock_rc: Optional[Tuple[int, int]] = None
        if allow_unique_unverified and want_ck and min_star >= 2:
            matched_u_rcs: List[Tuple[int, int]] = []
            for rc_str_u, u_u in board.items():
                if (
                    normalize_champ_key(u_u.get("key", "")) == want_ck
                    and int(u_u.get("star", 1)) >= min_star
                ):
                    r_u, c_u = rc_str_u.split(",")
                    matched_u_rcs.append((int(r_u), int(c_u)))
            if len(matched_u_rcs) == 1:
                unique_unlock_rc = matched_u_rcs[0]

        exact: List[Tuple[Tuple[int, int, int], Tuple[int, int]]] = []
        fallback: List[Tuple[Tuple[int, int, int, int, int], Tuple[int, int]]] = []
        for rc_str, u in board.items():
            r_s, c_s = rc_str.split(",")
            rc = (int(r_s), int(c_s))
            uk = normalize_champ_key(u.get("key", ""))
            # Hard-skip unverified & unknown board units AND target-scoped item cooldown hexes!
            # Only a unique star>=2 MỞ KHÓA unlock target (e.g. kobuko_ziggs2_1_item) may pass allow_unique_unverified.
            if not uk or uk == "unknown":
                continue
            if exclude_champs and uk in exclude_champs:
                continue
            if u.get("identity_verified", True) is False and rc != unique_unlock_rc:
                continue
            if item_cd and (("board", rc) in item_cd or ("board", rc_str) in item_cd):
                continue

            star = int(u.get("star", 1))
            if min_star > 0 and star < min_star:
                continue

            raw_items = u.get("items") or []
            norm_items = [normalize_item_key(x) for x in raw_items if normalize_item_key(x)]
            norm_bases = [ItemCraftPlanner._base_bis_key(x) for x in norm_items]
            if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in norm_items):
                continue
            if requires_empty_slots and len(norm_items) > 0:
                continue
            loose_items = [x for x in norm_items if x in BASE_COMPONENTS_VI]
            has_matching_loose = 1 if (allowed_loose and any(x in allowed_loose for x in loose_items)) else 0

            if forbid_unrelated_loose and loose_items and not has_matching_loose:
                continue
            if len(norm_items) >= 3 and not has_matching_loose:
                continue

            cost = self._champ_cost(uk)

            # Hard-reject duplicate unique items (with radiant suffix stripped) and duplicate / incompatible Emblems
            if base_ik and base_ik in UNIQUE_PER_CHAMP_ITEMS and base_ik in norm_bases:
                continue
            if is_emblem:
                if norm_ik in norm_items or base_ik in norm_bases:
                    continue
                if uk and uk != "unknown" and callable(incompat_fn) and incompat_fn(uk, item_key):
                    continue

            # Avoid Blue Buff + Shojin overlap unless both are in the unit's explicit comp BIS
            if base_ik in ("bluebuff", "spearofshojin"):
                other_mana = "spearofshojin" if base_ik == "bluebuff" else "bluebuff"
                if other_mana in norm_bases:
                    u_bis = comp_items_norm.get(uk, set()) | plan_items_norm.get(uk, set())
                    if not ("bluebuff" in u_bis and "spearofshojin" in u_bis):
                        continue

            # Tactician items / prefer_non_carry: NEVER place on Main Carry / Main Tank with explicit BIS!
            if prefer_low_value:
                if uk in comp_items_norm or uk in plan_items_norm:
                    continue
                in_tgt_lv = 1 if uk in target_set else 0
                fallback.append(((has_matching_loose, in_tgt_lv, -cost, -star, -len(norm_items)), rc))
                continue

            u_explicit_bis = comp_items_norm.get(uk, set()) | plan_items_norm.get(uk, set())
            is_explicit_bis = bool(base_ik and (base_ik in u_explicit_bis or norm_ik in u_explicit_bis))

            if want_ck and uk == want_ck:
                if item_key and not is_explicit_bis and not bypass_role_guard:
                    if not self._is_item_role_allowed(
                        uk,
                        item_key,
                        comp_item_plan=comp_item_plan,
                        target_comp=target_comp,
                        allow_emergency_bruiser_on_tank=allow_emergency_bruiser_on_tank,
                    ):
                        continue
                exact.append(((has_matching_loose, star, cost), rc))
            else:
                if non_target_holder_only:
                    if not uk or uk == "unknown" or uk in target_set:
                        continue
                if star > max_fallback_star:
                    continue
                if item_key and not bypass_role_guard:
                    if not self._is_item_role_allowed(
                        uk,
                        item_key,
                        comp_item_plan=comp_item_plan,
                        target_comp=target_comp,
                        allow_emergency_bruiser_on_tank=allow_emergency_bruiser_on_tank,
                    ):
                        continue
                ch = self.db.champions.get(uk)
                u_role = ch.role if ch else ""
                role_match = 0
                if item_role and u_role:
                    if item_role == u_role:
                        role_match = 2
                    elif item_role == "tank" and u_role == "bruiser":
                        role_match = 1
                    elif item_role == "bruiser" and u_role in ("tank", "ad"):
                        role_match = 1
                    elif item_role == "ad" and u_role == "bruiser":
                        role_match = 1
                in_tgt = 1 if uk in target_set else 0
                fallback.append(((role_match, has_matching_loose, in_tgt, star, cost), rc))
        if prefer_low_value:
            if fallback:
                fallback.sort(key=lambda x: x[0], reverse=True)
                return fallback[0][1]
            return None
        if exact:
            exact.sort(key=lambda x: x[0], reverse=True)
            return exact[0][1]
        if (not want_ck or allow_fallback) and fallback:
            fallback.sort(key=lambda x: x[0], reverse=True)
            return fallback[0][1]
        return None

    def plan(
        self,
        state: TFTGameStateTracker,
        win: Dict[str, Any],
        target_comp: Optional[MetaComp] = None,
        target_champs: Optional[List[str]] = None,
        phase: Optional[str] = None,
        augment_choices: Optional[List[str]] = None,
        armory_items: Optional[List[Dict[str, Any]]] = None,
        loot_orbs_xy: Optional[Sequence[Sequence[Any]]] = None,
        carousel_ctx: Optional[Dict[str, Any]] = None,
        llm_plan: Optional[Dict[str, Any]] = None,
        enemy_side: str = "center",
        mirror_side: bool = False,
        shop_locked: bool = False,
        uninspected_hexes: Optional[List[Tuple[int, int]]] = None,
        max_board_override: Optional[int] = None,
        allow_scout_in_combat: bool = True,
        camera_away: bool = False,
        rerolled_aug_slots: Optional[Set[int]] = None,
        bench_full_hint: bool = False,
        gold_known: bool = True,
        orb_blacklist: Optional[List[Tuple[int, int]]] = None,
        swap_cooldown_pairs: Optional[Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
        last_scout_ts: float = 0.0,
        allow_carousel_fallback: bool = True,
        anvil_opening_wait: bool = False,
        overall_win_chance: float = 50.0,
        remover_cooldown_locs: Optional[Set[Tuple[str, Any]]] = None,
        round_timer_s: Optional[int] = None,
        live_players: Optional[List[Any]] = None,
        aug_reroll_available: Optional[List[bool]] = None,
        aug_tiers: Optional[List[str]] = None,
        aug_card_geoms: Optional[List[Dict[str, Any]]] = None,
        play_style_override: str = "auto",
        pandora_items_override: bool = False,
        tactician_xy: Optional[Tuple[int, int]] = None,
        swap_cooldown_champs: Optional[Set[str]] = None,
        round_swaps_done: int = 0,
        free_roll_used_stage: str = "",
        round_mirrors_done: int = 0,
        swap_cooldowns: Optional[Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
        unit_bars_xy: Optional[Sequence[Sequence[int]]] = None,
        orb_fail_counts: Optional[Dict[Any, int]] = None,
        item_cooldown_locs: Optional[Set[Tuple[str, Any]]] = None,
        comp_item_plan: Optional[Any] = None,
        step_guide: Optional[Any] = None,
        shop_cooldown_slots: Optional[Set[Tuple[int, str]]] = None,
        free_rolls_remaining: int = 0,
        uninspectable_bench_slots: Optional[Sequence[int]] = None,
    ) -> List[AgentAction]:
        state_dict = state.to_dict()
        stage = str(state_dict.get("stage") or "2-1")
        stage_num, round_num = parse_stage(stage) or (2, 1)
        gold = int(state_dict.get("gold") or 0)
        hp = int(state_dict.get("hp") or 100)
        level = max(1, int(state_dict.get("level") or 1))
        cur_xp = int(getattr(state, "cur_xp", 0) or 0)
        max_xp = int(getattr(state, "max_xp", 0) or 0)
        shop: List[Optional[str]] = state_dict.get("shop") or [None] * 5
        board: Dict[str, Dict[str, Any]] = state_dict.get("board") or {}
        bench: Dict[str, Dict[str, Any]] = state_dict.get("bench") or {}
        item_bench: List[Dict[str, Any]] = state_dict.get("item_bench") or []
        augs_picked: List[str] = state_dict.get("augments") or []
        dummy_hexes_rc: Set[Tuple[int, int]] = set()
        raw_dummies = state_dict.get("dummy_hexes")
        if raw_dummies is None:
            raw_dummies = getattr(state, "dummy_hexes", None)
        for _dh in (raw_dummies or ()):
            if isinstance(_dh, (tuple, list)) and len(_dh) == 2:
                try:
                    _dr, _dc = int(_dh[0]), int(_dh[1])
                    if 0 <= _dr <= 3 and 0 <= _dc <= 6:
                        dummy_hexes_rc.add((_dr, _dc))
                except (TypeError, ValueError):
                    pass
            elif isinstance(_dh, str) and "," in _dh:
                try:
                    _p_dh = _dh.split(",")
                    if len(_p_dh) == 2:
                        _dr, _dc = int(_p_dh[0].strip()), int(_p_dh[1].strip())
                        if 0 <= _dr <= 3 and 0 <= _dc <= 6:
                            dummy_hexes_rc.add((_dr, _dc))
                except (TypeError, ValueError):
                    pass
        comp_traits: Set[str] = (
            set(target_comp.traits) | {strip_accents(t).lower() for t in target_comp.traits}
            if (target_comp and target_comp.traits)
            else set()
        )

        try:
            directives = AugmentDirectives.from_augments(
                augs_picked,
                equipped_items=state.equipped_counts,
                db=self.db,
                item_bench=item_bench,
            )
        except TypeError:
            directives = AugmentDirectives.from_augments(
                augs_picked,
                equipped_items=state.equipped_counts,
                db=self.db,
            )
        eff_pandora = bool(directives.pandora_items or pandora_items_override)
        protected_bench_min = (
            9 - int(directives.protect_right_bench_slots)
            if int(directives.protect_right_bench_slots or 0) > 0
            else 9
        )
        used_board_slots = sum(self._unit_team_slots(u, directives) for u in board.values())
        max_board = max_board_override if max_board_override is not None else max(1, level + directives.bonus_team_size)
        if bool(getattr(directives, "solo_leveling", False)) and (stage_num, round_num) <= (2, 7):
            if used_board_slots >= 1 and len(board) >= 1:
                max_board = 1
            else:
                max_board = min(max_board, 1)
        eco_cap = effective_eco_cap(directives, hp)
        active_phase = phase or ("combat" if state_dict.get("in_combat") else "planning")

        # ===================================================================
        # 0) CAMERA RETURN GUARD (C1): Immediately snap back home if scouting away
        # ===================================================================
        if camera_away and active_phase != "carousel":
            return self._finalize(
                [
                    AgentAction(
                        action_type=ActionType.RETURN_HOME_BOARD,
                        params={},
                        priority=99,
                        label="Quay về sân nhà [Space]",
                        reason="Camera đang ở sân đối thủ — quay về sân nhà ngay",
                    )
                ],
                active_phase,
                state_dict,
                max_board,
                win,
            )

        # H7: Respect intentionally emptied target_champs=[] without resurrecting 3★ targets
        if target_champs is not None:
            target_list = list(target_champs)
        else:
            target_list = list((target_comp.champs if target_comp else []) or state_dict.get("target_champs") or [])
        target_set: Set[str] = {normalize_champ_key(c) for c in target_list if c}
        hero_ck_dir = normalize_champ_key(directives.hero_augment_champ) if directives.hero_augment_champ else ""
        if hero_ck_dir and not self._has_three_star(state_dict, hero_ck_dir):
            target_set.add(hero_ck_dir)

        # Step-by-Step Tier S ActiveStepGuide integration (T4: targets, unlock bridges, item holders, retire transfer, positioning)
        sg_phase = _sg_phase(step_guide)
        sg_active_board = _sg_champ_set(step_guide, "active_board_targets")
        sg_bench_hold = _sg_champ_set(step_guide, "bench_hold_targets")
        sg_unlock_bridge = _sg_active_bridge_champs(step_guide)

        # H1: Merge MetaTFT early_options[str(level)] (Lv <= 7) ONLY when step_guide has not locked active_board_targets
        # (prevents buying unrequested raw early_options flex units like Braum x18 on Tier S slow-roll comps!)
        early_interest_set: Set[str] = set()
        if not sg_active_board and target_comp is not None and level <= 7 and target_comp.early_options and (target_champs is None or bool(target_list)):
            eo_key = str(level) if str(level) in target_comp.early_options else ("4" if level < 4 and "4" in target_comp.early_options else "")
            if eo_key:
                for opt in (target_comp.early_options.get(eo_key) or [])[:2]:
                    for c in (opt.get("champs") or []):
                        nc = normalize_champ_key(c)
                        if nc and not self._has_three_star(state_dict, nc):
                            early_interest_set.add(nc)
        sg_cap_targets = _sg_champ_set(step_guide, "cap_targets")
        sg_mandatory_3stars = _sg_champ_set(step_guide, "mandatory_3stars")
        sg_optional_3stars = _sg_champ_set(step_guide, "optional_3stars")
        sg_retire_units = _sg_champ_set(step_guide, "retire_units")
        sg_holder_map = _sg_item_holder_map(step_guide)
        sg_item_holders: Set[str] = set().union(*sg_holder_map.values()) if sg_holder_map else set()
        sg_pending_rolls = max(0, int(_sg_get(step_guide, "pending_unlock_rolls", 0) or 0))
        sg_hold_gold = max(0, int(_sg_get(step_guide, "hold_gold_target", 0) or 0))
        sg_next_adds = _sg_champ_set(step_guide, "next_level_adds")
        sg_step_pos = _sg_extract_step_positioning(step_guide)
        sg_missions_incomplete = _sg_has_incomplete_missions(step_guide)
        sg_is_retire_phase = sg_phase in ("S4_ROLLDOWN", "S5_CAPOUT")
        sg_is_early_holder_phase = (sg_phase in ("S2_OPENER", "S3_BRIDGE")) or (
            step_guide is not None and not sg_phase and stage_num <= 3
        )
        if sg_is_retire_phase and sg_retire_units:
            early_interest_set -= (sg_retire_units - sg_active_board - target_set - sg_unlock_bridge)

        # H3: Support both Qwen3 schema (action/in/out/sell) and legacy schema (economy/buy)
        llm = llm_plan or {}
        llm_action = str(llm.get("action") or "").lower().strip()
        llm_economy = str(llm.get("economy") or "").lower().strip()
        llm_buy_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("buy") or []) if c}
        llm_in_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("in") or []) if c}
        llm_sell_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("sell") or []) if c}
        llm_out_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("out") or []) if c}
        # Only buy late-game cap_targets once entering S5_CAPOUT or Lv8+ (prevents buying Lv8-10 flex units like Braum/Rell/Zeri during Lv6 slow-roll!)
        # Cause B: Protect owned active_cap_buy_all in SELL_BENCH, while at bench >= 7 only BUY cap_targets in active_board_targets | next_level_adds | target_set!
        active_cap_buy_all = sg_cap_targets if (sg_phase == "S5_CAPOUT" or level >= 8) else set()
        active_cap_buy = (
            active_cap_buy_all
            if (len(bench) < 7 and not bench_full_hint)
            else (active_cap_buy_all & (sg_active_board | sg_next_adds | target_set))
        )
        sg_buy_union = (
            sg_active_board
            | sg_bench_hold
            | sg_unlock_bridge
            | active_cap_buy
            | sg_mandatory_3stars
            | sg_optional_3stars
        )
        buy_interest_set = target_set | early_interest_set | llm_buy_set | sg_buy_union

        try:
            play_style, inferred_stars = infer_play_style(
                list(target_list),
                target_comp,
                self.db,
                override=play_style_override,
                hero_augment_champ=hero_ck_dir,
            )
        except TypeError:
            play_style, inferred_stars = infer_play_style(
                list(target_list),
                target_comp,
                self.db,
                override=play_style_override,
            )
        raw_actions: List[AgentAction] = []

        # ===================================================================
        # A) CAROUSEL PHASE (Preposition / Velocity-Lead Intercept / Orbit — no blind clicks!)
        # ===================================================================
        if active_phase == "carousel":
            ctx = carousel_ctx or {}
            # Barrier preposition / cage-probe override (hold barrier edge or probe release gate)
            mode_ovr = str(ctx.get("mode_override") or "")
            if mode_ovr in ("preposition", "probe") and ctx.get("override_wp"):
                owp = ctx["override_wp"]
                wp_pre = (int(round(owp[0])), int(round(owp[1])))
                raw_tac = ctx.get("tactician_xy")
                pre_params: Dict[str, Any] = {"waypoint_xy": wp_pre, "mode": mode_ovr}
                if raw_tac:
                    pre_params["tactician_xy"] = (int(round(raw_tac[0])), int(round(raw_tac[1])))
                if ctx.get("target_name"):
                    pre_params["target_name"] = str(ctx.get("target_name"))
                if ctx.get("target_cost") is not None and int(ctx.get("target_cost") or 0) > 0:
                    pre_params["target_cost"] = int(ctx.get("target_cost") or 0)
                if ctx.get("track_id") is not None:
                    pre_params["track_id"] = ctx.get("track_id")
                pre_label = (
                    "Chợ: Canh mép rào chờ mở cửa"
                    if mode_ovr == "preposition"
                    else "Chợ: Thử cổng rào chờ mở cửa"
                )
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.CAROUSEL_MOVE,
                        params=pre_params,
                        priority=100,
                        label=pre_label,
                        reason=str(ctx.get("reason") or f"Carousel {mode_ovr} -> {wp_pre}"),
                    )
                )
                return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

            has_real_ctx = bool(ctx.get("target_xy") and ctx.get("tactician_xy"))
            if not has_real_ctx and not allow_carousel_fallback:
                return []
            center = tuple(ctx.get("center_xy") or win.get("arena_center_pt") or (960, 540))
            tac = tuple(ctx.get("tactician_xy") or (center[0] - 260, center[1] + 120))
            tgt = tuple(ctx.get("target_xy") or (center[0] + 180, center[1] - 80))
            obs = [tuple(o) for o in (ctx.get("obstacles_xy") or [])]
            scale_c = float(win.get("scale") or 1.0)

            orbit_fn = getattr(self.item_planner, "plan_carousel_orbit", None) or plan_carousel_orbit
            orbit_kwargs: Dict[str, Any] = {"scale": scale_c}
            if ctx.get("omega") is not None:
                orbit_kwargs["omega"] = float(ctx["omega"])
            if ctx.get("ring_radii") is not None:
                orbit_kwargs["ring_radii"] = tuple(ctx["ring_radii"])
            if ctx.get("tactician_speed") is not None:
                orbit_kwargs["tactician_speed"] = float(ctx["tactician_speed"])
            if ctx.get("prev_orbit_dir") is not None:
                orbit_kwargs["prev_orbit_dir"] = int(ctx["prev_orbit_dir"])
            orbit_kwargs["latency_s"] = float(ctx.get("latency_s") or 0.14)
            try:
                orbit_res = orbit_fn(tac, tgt, center, obs, **orbit_kwargs)
            except TypeError:
                orbit_res = orbit_fn(tac, tgt, center, obs, scale=scale_c)

            orbit_dir: Optional[int] = None
            if isinstance(orbit_res, (tuple, list)) and len(orbit_res) >= 3:
                mode = str(orbit_res[0])
                wp = (int(round(orbit_res[1][0])), int(round(orbit_res[1][1])))
                orbit_dir = int(orbit_res[2])
            else:
                mode = str(orbit_res[0])
                wp = (int(round(orbit_res[1][0])), int(round(orbit_res[1][1])))
                if mode == "orbit":
                    cross = (tac[0] - center[0]) * (wp[1] - center[1]) - (tac[1] - center[1]) * (wp[0] - center[0])
                    if abs(cross) > 1e-3:
                        orbit_dir = 1 if cross > 0 else -1
                    elif ctx.get("prev_orbit_dir") is not None:
                        orbit_dir = int(ctx["prev_orbit_dir"])

            raw_tname = str(ctx.get("target_name") or "").strip()
            norm_tk = normalize_item_key(raw_tname) if raw_tname else ""
            disp_name = ITEM_VI_NAMES.get(norm_tk) or BASE_COMPONENTS_VI.get(norm_tk) or raw_tname
            t_cost = int(ctx.get("target_cost") or 0)
            cost_suffix = f" ({t_cost}v)" if t_cost > 0 else ""
            if disp_name:
                if mode == "orbit":
                    c_label = f"Chợ: Đi vòng đón đầu {disp_name}{cost_suffix}"
                else:
                    c_label = f"Chợ: Lao thẳng nhặt {disp_name}{cost_suffix}"
            else:
                mode_vi = "Đi vòng né tướng" if mode == "orbit" else "Lao thẳng nhặt đồ"
                c_label = f"Chợ: {mode_vi}"

            c_params: Dict[str, Any] = {
                "tactician_xy": (int(round(tac[0])), int(round(tac[1]))),
                "waypoint_xy": wp,
                "mode": mode,
            }
            if disp_name:
                c_params["target_name"] = disp_name
            if t_cost > 0:
                c_params["target_cost"] = t_cost
            if orbit_dir is not None:
                c_params["orbit_dir"] = orbit_dir
            if ctx.get("track_id") is not None:
                c_params["track_id"] = ctx.get("track_id")

            raw_actions.append(
                AgentAction(
                    action_type=ActionType.CAROUSEL_MOVE,
                    params=c_params,
                    priority=100,
                    label=c_label,
                    reason=f"Carousel {mode} -> {wp}",
                )
            )
            return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

        # ===================================================================
        # B) MODAL OVERLAYS: AUGMENT PICK / REROLL & ARMORY PICK (Exclusive Modal Guard)
        # ===================================================================
        if augment_choices:
            contested_cnt = 0
            if self.comp_selector is not None and target_comp is not None and live_players:
                try:
                    contested_cnt = self.comp_selector._count_live_contesters(target_comp, live_players)
                except Exception:
                    contested_cnt = 0
            eff_aug_stage = (
                "2-1"
                if stage_num == 1
                else ("3-2" if (stage_num, round_num) == (3, 1) else ("4-2" if (stage_num, round_num) == (4, 1) else stage))
            )
            aug_state_d = dict(state_dict) if eff_aug_stage != stage else state_dict
            if eff_aug_stage != stage:
                aug_state_d["stage"] = eff_aug_stage
            aug_ctx = AugmentContext.from_state_dict(
                aug_state_d,
                live_players=live_players,
                overall_win_chance=overall_win_chance,
                contested_count=contested_cnt,
                round_timer_s=round_timer_s,
                equipped_counts=dict(state.equipped_counts),
            )
            rerolled = {int(x) for x in (rerolled_aug_slots or set())}
            scored = self.augment_advisor.score_choices(
                augment_choices,
                target_comp,
                stage=eff_aug_stage,
                ctx=aug_ctx,
                rerolled_slots=rerolled,
                comp_selector=self.comp_selector,
                card_tiers=aug_tiers,
                reroll_available=aug_reroll_available,
            )
            choices = scored.get("choices") or []
            matched = [c for c in choices if float(c.get("confidence") or 0.0) >= 0.55]
            # C6: Require >=1 confident OCR match and guard combat false triggers
            if choices and matched and (active_phase != "combat" or len(matched) >= 2):
                win_cards = win.get("augment_cards") or []
                scan_cards = aug_card_geoms or []

                def _card_geom(idx_c: int) -> Dict[str, Any]:
                    g_base = dict(win_cards[idx_c]) if 0 <= idx_c < len(win_cards) else {}
                    if 0 <= idx_c < len(scan_cards) and isinstance(scan_cards[idx_c], dict):
                        for gk in ("card_rect", "title_rect", "reroll_rect", "click_pt", "reroll_pt"):
                            if scan_cards[idx_c].get(gk):
                                g_base[gk] = scan_cards[idx_c][gk]
                    return g_base

                def _build_aug_params(ch_d: Dict[str, Any], is_reroll: bool) -> Dict[str, Any]:
                    idx_c = int(ch_d["index"])
                    geom = _card_geom(idx_c)
                    piv_title = str(ch_d.get("pivot_comp_title") or "")
                    piv_ckey = str(ch_d.get("pivot_comp_cluster_key") or "")
                    if not piv_ckey and piv_title and getattr(self.db, "comps", None):
                        matched_piv = next((c for c in self.db.comps if c.title == piv_title), None)
                        if matched_piv is not None:
                            piv_ckey = str(getattr(matched_piv, "cluster_key", "") or "")
                    ap: Dict[str, Any] = {
                        "index": idx_c,
                        "name": str(ch_d.get("name") or ""),
                        "raw_title": str(ch_d.get("raw_title") or ch_d.get("raw") or ""),
                        "api_name": str(ch_d.get("api_name") or ""),
                        "tier": str(ch_d.get("tier") or ""),
                        "score": float(ch_d.get("score") or 0.0),
                        "confidence": float(ch_d.get("confidence") or 0.0),
                        "pivot_comp_title": piv_title,
                        "pivot_comp_cluster_key": piv_ckey,
                    }
                    if is_reroll:
                        ap["rerolled_slots"] = sorted(rerolled)
                        ap["reroll_available"] = bool(ch_d.get("reroll_available", True))
                        if geom.get("reroll_pt"):
                            ap["xy"] = (int(geom["reroll_pt"][0]), int(geom["reroll_pt"][1]))
                    else:
                        if geom.get("click_pt"):
                            ap["xy"] = (int(geom["click_pt"][0]), int(geom["click_pt"][1]))
                    if geom.get("card_rect"):
                        ap["card_rect"] = [int(v) for v in geom["card_rect"]]
                    if geom.get("title_rect"):
                        ap["title_rect"] = [int(v) for v in geom["title_rect"]]
                    if geom.get("reroll_rect"):
                        ap["reroll_rect"] = [int(v) for v in geom["reroll_rect"]]
                    return ap

                best_idx = int(scored.get("best_idx", 0))
                best = next((c for c in choices if int(c["index"]) == best_idx), max(choices, key=lambda c: float(c["score"])))
                rec_action = str(scored.get("recommended_action") or "pick")
                reroll_plan = scored.get("reroll_plan") or {}
                reroll_indices = list(scored.get("reroll_indices") or [])

                if rec_action == "reroll" and reroll_indices:
                    r_idx = int(reroll_plan.get("target_idx", reroll_indices[0]))
                    r_ch = next((c for c in choices if int(c["index"]) == r_idx), None)
                    if r_ch is not None:
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.REROLL_AUGMENT,
                                params=_build_aug_params(r_ch, is_reroll=True),
                                priority=99,
                                label=f"Đổi Lõi #{r_idx + 1} ({str(r_ch['name'])[:18]})",
                                reason=str(reroll_plan.get("reason") or f"Điểm thấp ({r_ch['score']:.0f}đ) — tối ưu EV đổi miễn phí"),
                            )
                        )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.PICK_AUGMENT,
                            params=_build_aug_params(best, is_reroll=False),
                            priority=96,
                            label=f"Chọn Lõi [{best['tier']}]: {str(best['name'])[:22]}",
                            reason=str(best.get("reason") or "Lõi dự phòng cao điểm nhất"),
                        )
                    )
                else:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.PICK_AUGMENT,
                            params=_build_aug_params(best, is_reroll=False),
                            priority=98,
                            label=f"Chọn Lõi [{best['tier']}]: {str(best['name'])[:22]}",
                            reason=str(best.get("reason") or "Lõi tối ưu đội hình"),
                        )
                    )

        if armory_items:
            bench_comps = [
                normalize_item_key(it.get("key", ""))
                for it in item_bench
                if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
            ]
            scored_armory = self.item_planner.score_armory_choices(
                armory_items,
                target_comp,
                bench_comps,
                state.equipped_counts,
                pandora_items=eff_pandora,
            )
            if scored_armory:
                top_arm = scored_armory[0]
                a_idx = int(top_arm.get("slot_idx", top_arm.get("index", 0)))
                a_name = ITEM_VI_NAMES.get(normalize_item_key(top_arm.get("key", "")), top_arm.get("name", f"Món #{a_idx + 1}"))
                arm_params: Dict[str, Any] = {"index": a_idx, "item_key": top_arm.get("key", "")}
                if top_arm.get("click_pt"):
                    arm_params["xy"] = tuple(top_arm["click_pt"])
                if top_arm.get("rect"):
                    arm_params["rect"] = list(top_arm["rect"])
                pick_arm_act = AgentAction(
                    action_type=ActionType.PICK_ARMORY,
                    params=arm_params,
                    priority=97,
                    label=f"Lò Rèn: Chọn {a_name}",
                    reason=top_arm.get("reason", "Tối ưu đội hình"),
                )
                # Armory Modal Exclusivity: return modal action(s) immediately so nothing clicks behind the Armory modal!
                if raw_actions:
                    raw_actions.append(pick_arm_act)
                    return self._finalize(raw_actions, active_phase, state_dict, max_board, win)
                return self._finalize([pick_arm_act], active_phase, state_dict, max_board, win)
        elif anvil_opening_wait and not raw_actions:
            return []

        # Augment Modal Exclusivity Guard: ZERO shop/board/orb actions leak behind an open Augment modal!
        if any(a.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) for a in raw_actions):
            return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

        # Non-playable phase gate (M5): outside planning/combat (e.g. augment, unknown, loading), emit zero shop/board/econ actions!
        if active_phase not in ("planning", "combat"):
            return []

        # ===================================================================
        # C) SHOP BUY & SHOP LOCK (Core, Early Pairs/2★, Clear/Cluttered Mind, Trait Synergy & Interest Protection)
        # ===================================================================
        has_unbought_target = False
        free_bench_slots = [i for i in range(9) if str(i) not in bench]
        bought_slots_planned: Set[int] = set()
        need_units_for_empty_board = (used_board_slots < max_board and not bench)
        ps_low = play_style.lower()
        slow_roll_lvl = next(
            (tl for tl in (5, 6, 7) if f"lvl {tl}" in ps_low or f"lv{tl}" in ps_low or f"lv {tl}" in ps_low),
            0,
        )
        is_slow_roll = slow_roll_lvl > 0
        def _copies_owned_total(ck_q: str) -> int:
            total_c = 0
            for _u_c in list(board.values()) + list(bench.values()):
                if normalize_champ_key(_u_c.get("key", "")) == ck_q:
                    _st_c = int(_u_c.get("star", 1))
                    total_c += 9 if _st_c >= 3 else (3 if _st_c == 2 else 1)
            return total_c

        raw_stars = (
            (getattr(target_comp, "star_targets", None) or getattr(target_comp, "stars", None) or [])
            if target_comp is not None
            else []
        )
        star_targets = {normalize_champ_key(c) for c in raw_stars if c}
        if is_slow_roll and (target_champs is None or bool(target_list)):
            for sck in inferred_stars:
                ns = normalize_champ_key(sck)
                if ns and not self._has_three_star(state_dict, ns):
                    star_targets.add(ns)
        if hero_ck_dir and not self._has_three_star(state_dict, hero_ck_dir):
            star_targets.add(hero_ck_dir)
        if step_guide is not None:
            for sck in (sg_mandatory_3stars | sg_optional_3stars):
                if sck and not self._has_three_star(state_dict, sck):
                    star_targets.add(sck)
        # Bug #1C: Protect any near-3★ comp unit (>=4 copies in Slow-Roll, >=5 copies in Fast 8/9) from SELL_BENCH!
        near_3star_min_copies = 4 if is_slow_roll else 5
        for ck_n3 in (target_set | sg_active_board):
            if ck_n3 and not self._has_three_star(state_dict, ck_n3) and _copies_owned_total(ck_n3) >= near_3star_min_copies:
                star_targets.add(ck_n3)

        # Bug 1A: Distinguish pure unlock bridge champs from real core/board/star targets so we NEVER hoard 4-10+ copies!
        pure_bridge_set: Set[str] = sg_unlock_bridge - (target_set | sg_active_board | star_targets)
        core_unlock_bridge: Set[str] = sg_unlock_bridge - pure_bridge_set
        sg_protected_bench: Set[str] = (
            ((sg_bench_hold | core_unlock_bridge) - pure_bridge_set)
            if (step_guide is not None and sg_missions_incomplete)
            else core_unlock_bridge
        )
        sg_top_buy_set: Set[str] = sg_active_board | core_unlock_bridge

        # Track at most 1 single protected copy per needed pure_bridge_set champ (0 on bench if already fielded on board)
        pure_bridge_board_keys: Set[str] = {
            normalize_champ_key(u.get("key", ""))
            for u in board.values()
            if normalize_champ_key(u.get("key", "")) in pure_bridge_set
        }
        pure_bridge_keep_bench_idx: Dict[str, int] = {}
        for _pb_str, _pb_u in sorted(
            bench.items(),
            key=lambda kv: (-int(kv[1].get("star", 1)), int(kv[0])),
        ):
            _pb_k = normalize_champ_key(_pb_u.get("key", ""))
            if not _pb_k or _pb_k not in pure_bridge_set:
                continue
            if _pb_k not in pure_bridge_board_keys and _pb_k not in pure_bridge_keep_bench_idx:
                pure_bridge_keep_bench_idx[_pb_k] = int(_pb_str)

        # Cause B: Track at least 1 protected bench copy per owned active_cap_buy_all unit (when not already fielded on board)
        active_cap_board_keys: Set[str] = {
            normalize_champ_key(u.get("key", ""))
            for u in board.values()
            if normalize_champ_key(u.get("key", "")) in active_cap_buy_all
        }
        active_cap_keep_bench_idx: Dict[str, int] = {}
        for _ac_str, _ac_u in sorted(
            bench.items(),
            key=lambda kv: (-int(kv[1].get("star", 1)), int(kv[0])),
        ):
            _ac_k = normalize_champ_key(_ac_u.get("key", ""))
            if not _ac_k or _ac_k not in active_cap_buy_all:
                continue
            if _ac_k not in active_cap_board_keys and _ac_k not in active_cap_keep_bench_idx:
                active_cap_keep_bench_idx[_ac_k] = int(_ac_str)

        # Bug 1B: Normalize per-(slot, champ_key) shop cooldowns so FSM skips cooled-down stuck slots completely
        shop_cd_pairs: Set[Tuple[int, str]] = set()
        shop_cd_slots_only: Set[int] = set()
        for _cd_entry in (shop_cooldown_slots or ()):
            if isinstance(_cd_entry, int):
                shop_cd_slots_only.add(int(_cd_entry))
            elif isinstance(_cd_entry, (tuple, list)) and len(_cd_entry) >= 2:
                try:
                    _s_cd = int(_cd_entry[0])
                except (TypeError, ValueError):
                    continue
                _ck_cd = normalize_champ_key(str(_cd_entry[1] or ""))
                shop_cd_pairs.add((_s_cd, _ck_cd))
                if not _ck_cd:
                    shop_cd_slots_only.add(_s_cd)

        def _is_shop_slot_cooled(s_idx_q: int, ck_q: str) -> bool:
            return (
                s_idx_q in shop_cd_slots_only
                or (s_idx_q, ck_q) in shop_cd_pairs
                or (s_idx_q, "") in shop_cd_pairs
            )

        # Shared helpers for item-holder retirement transfer across D3 / D6 / E
        has_remover_any = any(normalize_item_key(it.get("key", "")) in _REMOVER_KEYS for it in item_bench)

        def _returned_slots_on_sell(raw_items: List[Any]) -> int:
            norm_list = [normalize_item_key(str(x)) for x in (raw_items or []) if normalize_item_key(str(x))]
            if not norm_list:
                return 0
            if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in norm_list):
                return 2 if (directives.salvage_bin and "thiefsgloves" in norm_list) else 1
            if directives.salvage_bin:
                total = 0
                for x in norm_list:
                    if x in ITEM_TO_RECIPE and x not in TACTICIAN_ITEMS and "radiant" not in x and "emblem" not in x:
                        total += 2
                    else:
                        total += 1
                return total
            return len(norm_list)

        comp_and_plan_bis: Dict[str, Set[str]] = {}
        if target_comp is not None and getattr(target_comp, "items", None):
            for ck_b, bis_b in (target_comp.items or {}).items():
                nck_b = normalize_champ_key(str(ck_b or ""))
                if nck_b and bis_b:
                    comp_and_plan_bis.setdefault(nck_b, set()).update(
                        ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                        for x in bis_b
                        if normalize_item_key(str(x))
                    )
        if comp_item_plan is not None:
            raw_pm_sg: Any = (
                comp_item_plan.champ_bis
                if hasattr(comp_item_plan, "champ_bis") and isinstance(getattr(comp_item_plan, "champ_bis", None), dict)
                else (comp_item_plan.get("champ_bis") if isinstance(comp_item_plan, dict) else None)
            )
            if isinstance(raw_pm_sg, dict):
                for ck_p, bis_p in raw_pm_sg.items():
                    nck_p = normalize_champ_key(str(ck_p or ""))
                    if not nck_p:
                        continue
                    lst_p = (bis_p.get("items") or bis_p.get("bis")) if isinstance(bis_p, dict) else bis_p
                    if isinstance(lst_p, (list, tuple, set)):
                        comp_and_plan_bis.setdefault(nck_p, set()).update(
                            ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                            for x in lst_p
                            if normalize_item_key(str(x))
                        )

        # Owned final carries (on board or bench with < 3 items) eligible to receive items from step_guide.retire_units
        owned_final_carries_board: Dict[str, int] = {}
        owned_final_carries_all: Dict[str, int] = {}
        for _z_fc, _map_fc in (("board", board), ("bench", bench)):
            for _u_fc in _map_fc.values():
                _ck_fc = normalize_champ_key(_u_fc.get("key", ""))
                if not _ck_fc or _ck_fc == "unknown" or _ck_fc in sg_retire_units:
                    continue
                _it_fc = [normalize_item_key(str(x)) for x in (_u_fc.get("items") or []) if normalize_item_key(str(x))]
                if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in _it_fc):
                    continue
                if len(_it_fc) >= 3:
                    continue
                if _ck_fc in sg_holder_map or (
                    _ck_fc in comp_and_plan_bis and _ck_fc in (target_set | sg_active_board | sg_cap_targets | star_targets)
                ):
                    owned_final_carries_all[_ck_fc] = min(owned_final_carries_all.get(_ck_fc, 99), len(_it_fc))
                    if _z_fc == "board":
                        owned_final_carries_board[_ck_fc] = min(owned_final_carries_board.get(_ck_fc, 99), len(_it_fc))

        def _retired_holder_bis_matches(
            holder_u: Dict[str, Any],
            *,
            require_board_carry: bool = False,
        ) -> Tuple[int, Set[str]]:
            """Return (matched_completed_bis_count, matched_carry_keys) for a retired item holder."""
            if step_guide is None or not sg_retire_units:
                return 0, set()
            h_ck = normalize_champ_key(holder_u.get("key", ""))
            if not h_ck or h_ck == "unknown" or h_ck not in sg_retire_units:
                return 0, set()
            if int(holder_u.get("star", 1)) >= 3:
                return 0, set()
            h_raw = holder_u.get("items") or []
            h_norm = [normalize_item_key(str(x)) for x in h_raw if normalize_item_key(str(x))]
            if not h_norm:
                return 0, set()
            tg_k = next((x for x in h_norm if x in ("thiefsgloves", "thiefsglovesradiant")), None)
            completed_held = (
                [tg_k]
                if tg_k is not None
                else [
                    x
                    for x in h_norm
                    if x not in BASE_COMPONENTS_VI
                    and x not in CONSUMABLE_KEYS
                    and x not in TACTICIAN_ITEMS
                    and not is_non_equippable_special_item(x)
                ]
            )
            if not completed_held:
                return 0, set()
            carry_pool = owned_final_carries_board if require_board_carry else owned_final_carries_all
            if not carry_pool:
                return 0, set()
            matched_carries: Set[str] = set()
            matched_items = 0
            for h_ik in completed_held:
                is_tg_h = h_ik in ("thiefsgloves", "thiefsglovesradiant")
                base_h = ItemCraftPlanner._base_bis_key(h_ik)
                hit_this_item = False
                for c_ck, c_nitems in carry_pool.items():
                    if c_ck == h_ck:
                        continue
                    if is_tg_h and c_nitems > 0:
                        continue
                    explicit_pair = h_ck in sg_holder_map.get(c_ck, set())
                    if not sg_is_retire_phase and not explicit_pair and c_ck not in comp_and_plan_bis:
                        continue
                    c_bis = comp_and_plan_bis.get(c_ck, set())
                    if h_ik in c_bis or base_h in c_bis:
                        matched_carries.add(c_ck)
                        hit_this_item = True
                    elif explicit_pair and self._is_item_role_allowed(
                        c_ck, h_ik, comp_item_plan=comp_item_plan, target_comp=target_comp
                    ):
                        matched_carries.add(c_ck)
                        hit_this_item = True
                if hit_this_item:
                    matched_items += 1
            return matched_items, matched_carries

        shop_counts: Counter[str] = Counter(
            normalize_champ_key(r or "")
            for idx_sc, r in enumerate(shop[:5])
            if normalize_champ_key(r or "") and not _is_shop_slot_cooled(idx_sc, normalize_champ_key(r or ""))
        )
        sellable_trash_gold = 0
        for _bs, bu in bench.items():
            buk = normalize_champ_key(bu.get("key", ""))
            b_st = int(bu.get("star", 1))
            if (
                not buk
                or buk == "unknown"
                or b_st >= 3
                or (bu.get("items") or [])
                or buk in target_set
                or buk in star_targets
                or buk in llm_in_set
                or buk in sg_protected_bench
                or (buk in pure_bridge_set and int(_bs) == pure_bridge_keep_bench_idx.get(buk, -1))
                or (buk in active_cap_buy_all and int(_bs) == active_cap_keep_bench_idx.get(buk, -1))
            ):
                continue
            uc = self._champ_cost(buk)
            sellable_trash_gold += uc if b_st <= 1 else (uc * 3 if uc == 1 else max(1, uc * 3 - 1))

        def _clear_mind_can_buy(ck_cand: str, completes_now: bool, completes_any: bool) -> bool:
            if directives.bench_mode != "clear":
                return True
            # During combat (non-planning), board units cannot merge mid-combat — buying ANY unit lands on the bench
            # and breaks Clear Mind's empty-bench +3 XP bonus!
            if active_phase != "planning":
                return False
            on_board_c1 = sum(
                1 for bu in board.values()
                if normalize_champ_key(bu.get("key", "")) == ck_cand and int(bu.get("star", 1)) == 1
            )
            on_board_c2 = sum(
                1 for bu in board.values()
                if normalize_champ_key(bu.get("key", "")) == ck_cand and int(bu.get("star", 1)) == 2
            )
            c1_all, c2_all = self._copy_count(state_dict, ck_cand)
            upgrades_board_now = bool(
                completes_now
                and (
                    (on_board_c1 >= 1 and c1_all >= 2)
                    or (on_board_c2 >= 1 and c2_all >= 2 and c1_all >= 2)
                )
            )
            upgrades_board_any = upgrades_board_now or bool(
                completes_any and (on_board_c1 >= 1 or (on_board_c2 >= 1 and c2_all >= 2))
            )
            # In last <=4s of planning, forbid BUY_SHOP unless immediate merge upgrades a board unit cleanly!
            if round_timer_s is not None and round_timer_s <= 4:
                return upgrades_board_now
            if used_board_slots < max_board:
                return True
            if upgrades_board_any:
                return True
            if directives.lock_board_units or not board:
                return False
            cand_u = {"key": ck_cand, "star": 1, "items": []}
            cand_slots = self._unit_team_slots(cand_u, directives)
            for rc_str_cm, bu in board.items():
                buk = normalize_champ_key(bu.get("key", ""))
                b_st = max(1, int(bu.get("star", 1)))
                if not buk or buk == "unknown" or b_st >= 3 or (bu.get("items") or []):
                    continue
                bu_slots = self._unit_team_slots(bu, directives)
                if used_board_slots - bu_slots + cand_slots > max_board:
                    continue
                board_wo = {k: v for k, v in board.items() if k != rc_str_cm}
                cur_sc = self._unit_combat_score(
                    bu,
                    board_wo,
                    target_set,
                    llm_in_set,
                    comp_traits,
                    directives,
                    step_active_targets=sg_active_board,
                    unlock_bridge_champs=sg_unlock_bridge,
                )
                new_sc = self._unit_combat_score(
                    cand_u,
                    board_wo,
                    target_set,
                    llm_in_set,
                    comp_traits,
                    directives,
                    step_active_targets=sg_active_board,
                    unlock_bridge_champs=sg_unlock_bridge,
                )
                if (new_sc - cur_sc) >= 6.0:
                    return True
            return False

        should_lock_shop = False
        lock_candidate: Optional[Tuple[int, str, int]] = None
        pure_bridge_planned: Set[str] = set()
        # M13: Compute remaining pool-mission deficit per incomplete bridge/trait unlock mission
        # so a single shop scan NEVER overbuys 2+ distinct pure_bridge champs when deficit == 1 (e.g. zac_5_beachpop_jugg)!
        bridge_mission_deficits: Dict[int, int] = {}
        bridge_champ_missions: Dict[str, List[int]] = {}
        if step_guide is not None and pure_bridge_set:
            owned_keys_pb = {
                normalize_champ_key(u.get("key", ""))
                for u in list(board.values()) + list(bench.values())
                if normalize_champ_key(u.get("key", ""))
            }
            bench_only_keys_pb = {
                normalize_champ_key(u.get("key", ""))
                for u in bench.values()
                if normalize_champ_key(u.get("key", ""))
            } - {
                normalize_champ_key(u.get("key", ""))
                for u in board.values()
                if normalize_champ_key(u.get("key", ""))
            }
            for m_idx, m_obj in enumerate(_sg_missions_list(step_guide)):
                if _sg_mission_is_completed(m_obj):
                    continue
                m_kind = _sg_mission_kind(m_obj)
                if m_kind not in ("field_trait_count", "field_bridge_units"):
                    continue
                m_raw_bridges = (
                    m_obj.get("bridge_champs")
                    if isinstance(m_obj, dict)
                    else getattr(m_obj, "bridge_champs", None)
                ) or []
                m_bridges = {
                    normalize_champ_key(str(x or ""))
                    for x in m_raw_bridges
                    if normalize_champ_key(str(x or ""))
                }
                m_pb_hits = m_bridges & pure_bridge_set
                if not m_pb_hits:
                    continue
                m_raw_pool = (
                    (m_obj.get("target_trait_champs") or m_obj.get("pool_champs"))
                    if isinstance(m_obj, dict)
                    else (getattr(m_obj, "target_trait_champs", None) or getattr(m_obj, "pool_champs", None))
                ) or []
                m_pool = {
                    normalize_champ_key(str(x or ""))
                    for x in m_raw_pool
                    if normalize_champ_key(str(x or ""))
                } | m_bridges
                explicit_def = (
                    m_obj.get("deficit")
                    if isinstance(m_obj, dict)
                    else getattr(m_obj, "deficit", None)
                )
                if explicit_def is not None:
                    m_def = max(0, int(explicit_def))
                else:
                    prog_txt = str(
                        (m_obj.get("progress_text") if isinstance(m_obj, dict) else getattr(m_obj, "progress_text", ""))
                        or ""
                    )
                    m_req = (
                        (m_obj.get("min_unique") or m_obj.get("min_count"))
                        if isinstance(m_obj, dict)
                        else (getattr(m_obj, "min_unique", None) or getattr(m_obj, "min_count", None))
                    )
                    m_cur_prog = 0
                    prog_match = re.search(r"(\d+)\s*/\s*(\d+)", prog_txt)
                    if prog_match:
                        m_cur_prog = int(prog_match.group(1))
                        if not m_req:
                            m_req = int(prog_match.group(2))
                    if m_req:
                        req_n = max(1, int(m_req))
                        owned_cnt_m = max(
                            len(owned_keys_pb & m_pool),
                            m_cur_prog + len(bench_only_keys_pb & m_pool),
                        )
                        m_def = max(0, req_n - owned_cnt_m)
                    else:
                        m_def = 1
                bridge_mission_deficits[m_idx] = m_def
                for pb_ck in m_pb_hits:
                    bridge_champ_missions.setdefault(pb_ck, []).append(m_idx)

        has_held_mandatory_buy = bool(
            step_guide is not None
            and sg_mandatory_3stars
            and any(
                (self._copy_count(state_dict, _mck_h)[0] + self._copy_count(state_dict, _mck_h)[1] * 3) >= 1
                for _mck_h in sg_mandatory_3stars
            )
        )
        primary_near_3_keys: Set[str] = set()
        if is_slow_roll and star_targets:
            _mand_pool_buy = sg_mandatory_3stars if sg_mandatory_3stars else star_targets
            for _mck_n in _mand_pool_buy:
                if self._has_three_star(state_dict, _mck_n):
                    continue
                _mc1_n, _mc2_n = self._copy_count(state_dict, _mck_n)
                if (_mc1_n + _mc2_n * 3) >= 7:
                    primary_near_3_keys.add(_mck_n)

        shop_scan_order = sorted(
            range(min(5, len(shop))),
            key=lambda si: (
                1 if normalize_champ_key(shop[si] or "") in pure_bridge_set else 0,
                self._champ_cost(normalize_champ_key(shop[si] or ""))
                if normalize_champ_key(shop[si] or "") in pure_bridge_set
                else 0,
                si,
            ),
        )
        for slot_idx in shop_scan_order:
            raw_ck = shop[slot_idx]
            ck = normalize_champ_key(raw_ck or "")
            if not ck or ck not in buy_interest_set or self._has_three_star(state_dict, ck):
                continue
            is_slot_cooled = _is_shop_slot_cooled(slot_idx, ck)
            if is_slot_cooled and not bench_full_hint:
                continue
            is_pure_bridge = ck in pure_bridge_set
            if is_pure_bridge:
                # Hard-cap pure unlock bridge champs at 1 single copy (board + bench) and skip when bench is tight!
                if _copies_owned_total(ck) >= 1 or ck in pure_bridge_planned:
                    continue
                # M13: Cap planned pure_bridge buys per shop scan by the pool unlock mission's remaining deficit!
                _m_ids_ck = bridge_champ_missions.get(ck)
                if _m_ids_ck is not None and not any(bridge_mission_deficits.get(mid, 0) > 0 for mid in _m_ids_ck):
                    continue
                if len(bench) >= 7 or bench_full_hint:
                    continue
            cost = self._champ_cost(ck)
            c1, c2 = self._copy_count(state_dict, ck)
            copies = c1 + c2 * 3
            if active_phase == "combat" and len(bench) >= 9:
                c1_bench, _c2_bench = self._bench_copy_count(state_dict, ck)
                completes_merge_now = (c1_bench >= 2)
            else:
                completes_merge_now = (c1 >= 2)
            shop_multi_merge = (
                (c1 == 1 and shop_counts[ck] >= 2 and gold >= cost * 2 and bool(free_bench_slots) and not bench_full_hint)
                or (c1 == 0 and shop_counts[ck] >= 3 and gold >= cost * 3 and len(free_bench_slots) >= 2 and not bench_full_hint)
            )
            completes_merge = completes_merge_now or shop_multi_merge
            is_core = (
                not is_pure_bridge
                and (
                    ck in (target_set | llm_buy_set | sg_top_buy_set | (sg_bench_hold - pure_bridge_set))
                    or (sg_phase == "S5_CAPOUT" and ck in active_cap_buy)
                )
            )
            is_star_carry = ck in star_targets

            # Finding #3b: Respect Pyke 85g hold_gold_target in BUY_SHOP so combat finishes >= 85g!
            if (
                gold_known
                and sg_hold_gold >= 85
                and gold >= 70
                and hp >= 40
                and not need_units_for_empty_board
            ):
                is_pyke_critical = (
                    completes_merge
                    or ck in ("pyke", "aurora")
                    or (cost >= 5 and is_core)
                )
                if not is_pyke_critical:
                    if gold >= sg_hold_gold and (gold - cost) < sg_hold_gold:
                        continue
                    if gold >= 75 and not is_star_carry:
                        continue
                    if not is_core and not is_star_carry:
                        continue

            # Finding #7A: Already-2★ 4th+ copy guard (Slow-Roll AND Fast 8/9!) — NEVER buy 4th+ copy of non-star
            # already-2★ units (unless Double Trouble 2nd copy, hero-augment carry, or rich 4-5g carry chase!)
            if (
                not (directives.double_trouble and is_core and c2 < 2)
                and c2 >= 1
                and not is_star_carry
                and ck != hero_ck_dir
            ):
                allow_chase_3star_high = (
                    cost >= 4
                    and is_core
                    and (
                        (c2 >= 2 and (len(bench) <= 6 or completes_merge))
                        or (len(bench) <= 4 and gold >= 60)
                    )
                )
                if not allow_chase_3star_high:
                    continue

            # Finding #7C1: Optional 3★ hysteresis — do NOT buy a lagging optional_3stars (<=2 copies) at bench >= 7
            # if it would immediately qualify for sg_dynamic_release_keys at bench >= 8 (unless completing a merge now!)
            if step_guide is not None and (len(bench) >= 7 or bench_full_hint) and copies <= 2 and not completes_merge_now:
                would_dyn_release = bool(
                    (ck in (sg_optional_3stars - sg_mandatory_3stars) and has_held_mandatory_buy)
                    or (
                        ck == "kennen"
                        and "lillia" in sg_mandatory_3stars
                        and "kennen" not in sg_mandatory_3stars
                        and _copies_owned_total("lillia") >= 1
                    )
                    or (
                        ck == "lillia"
                        and "kennen" in sg_mandatory_3stars
                        and "lillia" not in sg_mandatory_3stars
                        and _copies_owned_total("kennen") >= 1
                    )
                )
                if would_dyn_release:
                    continue

            # Finding #7C2: Do NOT buy a secondary star_target / non-merging unit into slot 9/9 when a primary
            # mandatory_3stars is sitting at 7/9 or 8/9 copies needing the last bench slot to hit 3★!
            if (
                primary_near_3_keys
                and (len(bench) >= 8 or (len(bench) + len(bought_slots_planned)) >= 8)
                and not completes_merge_now
                and ck not in primary_near_3_keys
                and ck not in sg_unlock_bridge
            ):
                continue

            # Slow-Roll 3★ eco discipline: at/below roll level, keep eco_cap interest by skipping non-star 4-5g copies that break interest
            if (
                is_slow_roll
                and level <= slow_roll_lvl
                and not is_star_carry
                and not is_pure_bridge
                and cost >= 4
                and gold_known
                and eco_cap > 0
                and breaks_interest(gold, cost, eco_cap)
                and not completes_merge
                and hp > 35
            ):
                continue

            # Stage 2 core-on-bench interest guard: avoid breaking interest at high HP for 1st copy of <=3g unit sitting on bench
            if (
                stage_num == 2
                and is_core
                and used_board_slots >= max_board
                and not is_star_carry
                and ck not in sg_top_buy_set
                and not completes_merge
                and cost <= 3
                and gold_known
                and eco_cap > 0
                and breaks_interest(gold, cost, eco_cap)
                and hp > 50
                and c1 == 0
            ):
                continue

            # Interest protection for non-core (early_interest_set) buys [Track 4A]
            if (
                not is_core
                and not is_pure_bridge
                and gold_known
                and eco_cap > 0
                and breaks_interest(gold, cost, eco_cap)
                and not completes_merge
                and not need_units_for_empty_board
                and hp > 35
            ):
                continue

            if not _clear_mind_can_buy(ck, completes_merge_now, completes_merge):
                continue

            has_unbought_target = True
            has_room_or_merge = bool((free_bench_slots and not bench_full_hint) or completes_merge_now)
            if not is_slot_cooled and gold >= cost and has_room_or_merge:
                bought_slots_planned.add(slot_idx)
                if is_pure_bridge:
                    pure_bridge_planned.add(ck)
                    for _mid_pb in bridge_champ_missions.get(ck, ()):
                        if bridge_mission_deficits.get(_mid_pb, 0) > 0:
                            bridge_mission_deficits[_mid_pb] -= 1
                    buy_prio = 89 if cost <= 2 else 88
                elif completes_merge and is_star_carry:
                    buy_prio = 93
                elif completes_merge:
                    buy_prio = 92
                elif ck in sg_unlock_bridge:
                    buy_prio = 92
                elif is_star_carry:
                    buy_prio = 91
                elif ck in sg_active_board:
                    buy_prio = 91
                elif is_core:
                    buy_prio = 90
                else:
                    buy_prio = 89
                if is_pure_bridge:
                    buy_reason = "Tướng cầu nối Mở Khóa Mùa 19 (tối đa 1 bản)"
                elif completes_merge:
                    buy_reason = "Lên sao ngay!"
                elif ck in sg_unlock_bridge:
                    buy_reason = "Tướng cầu nối Mở Khóa Mùa 19"
                elif is_star_carry:
                    buy_reason = "Tướng chủ lực 3★ Slow Roll"
                elif ck in sg_active_board and ck not in target_set:
                    buy_reason = f"Tướng chủ lực giai đoạn ({sg_phase or f'Lv{level}'})"
                elif is_core:
                    buy_reason = "Tướng mục tiêu trong đội hình"
                else:
                    buy_reason = f"Tướng đầu trận MetaTFT Lv{level}"
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.BUY_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=buy_prio,
                        label=f"Mua {self._champ_name(ck)} (ô {slot_idx + 1})",
                        reason=buy_reason,
                    )
                )
            elif (
                not is_slot_cooled
                and gold_known
                and gold < cost
                and is_core
                and has_room_or_merge
                and (gold + sellable_trash_gold) < cost
                and (completes_merge or (cost >= 4 and stage_num >= 3) or (is_star_carry and copies >= 5))
            ):
                should_lock_shop = True
                if lock_candidate is None:
                    lock_candidate = (slot_idx, ck, cost)

        # Shop Lock / Unlock reconciliation (P0-5): unlock if locked without valid reason; lock at prio 62 (below SELL_BENCH 64-65!)
        if shop_locked and not should_lock_shop:
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.LOCK_SHOP,
                    params={"unlock": True},
                    priority=89,
                    label="Mở khóa Shop (không còn tướng cần giữ)",
                    reason="Shop đang khóa nhưng không còn tướng cốt lõi thiếu vàng cần khóa",
                )
            )
        elif not shop_locked and should_lock_shop and lock_candidate is not None:
            l_slot, l_ck, l_cost = lock_candidate
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.LOCK_SHOP,
                    params={"slot": l_slot, "champ_key": l_ck, "cost": l_cost},
                    priority=62,
                    label=f"Khóa Shop giữ {self._champ_name(l_ck)}",
                    reason=f"Thiếu vàng ({gold}g < {l_cost}g) cho tướng quan trọng (không đủ rác bán)",
                )
            )

        # Track 3B: Early-Mid (Stage <= 3, Level <= 6) non-target 2★ completions & 1-2g early pairs
        if stage_num <= 3 and level <= 6:
            board_keys_3b = {
                normalize_champ_key(bu.get("key", ""))
                for bu in board.values()
                if normalize_champ_key(bu.get("key", ""))
            }
            for slot_idx, raw_ck in enumerate(shop[:5]):
                if slot_idx in bought_slots_planned:
                    continue
                ck = normalize_champ_key(raw_ck or "")
                if not ck or ck in buy_interest_set or self._has_three_star(state_dict, ck):
                    continue
                if _is_shop_slot_cooled(slot_idx, ck):
                    continue
                # Finding #7C3: Skip retired opener/holder units in Track 3B when bench >= 5!
                if step_guide is not None and ck in sg_retire_units and len(bench) >= 5:
                    continue
                # Under No Scout No Pivot, only upgrade non-target units already locked on board!
                if directives.lock_board_units and ck not in board_keys_3b:
                    continue
                cost = self._champ_cost(ck)
                if cost > 3 or gold < cost:
                    continue
                c1, _c2 = self._copy_count(state_dict, ck)
                if active_phase == "combat" and len(bench) >= 9:
                    c1_bench, _c2_bench = self._bench_copy_count(state_dict, ck)
                    completes_2_now = (c1_bench >= 2)
                else:
                    completes_2_now = (c1 >= 2)
                reserve_slot9_3b = bool(primary_near_3_keys and (len(bench) >= 8 or (len(bench) + len(bought_slots_planned)) >= 8))
                completes_2_multi = (
                    not reserve_slot9_3b
                    and c1 == 1
                    and shop_counts[ck] >= 2
                    and gold >= cost * 2
                    and bool(free_bench_slots)
                    and not bench_full_hint
                )
                if completes_2_now or completes_2_multi:
                    if not _clear_mind_can_buy(ck, completes_2_now, True):
                        continue
                    bought_slots_planned.add(slot_idx)
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=91,
                            label=f"Mua lên 2★ {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason="Chốt tướng 2★ giữ máu đầu-giữa trận!",
                        )
                    )
                elif (
                    c1 == 1
                    and cost <= 2
                    and free_bench_slots
                    and not bench_full_hint
                    and directives.bench_mode != "clear"
                    and not (is_slow_roll and (len(bench) >= 5 or level >= slow_roll_lvl - 1))
                    and not reserve_slot9_3b
                ):
                    if (
                        (stage_num, round_num) > (2, 3)
                        and gold_known
                        and eco_cap > 0
                        and breaks_interest(gold, cost, eco_cap)
                        and not need_units_for_empty_board
                        and hp > 35
                    ):
                        continue
                    bought_slots_planned.add(slot_idx)
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=88,
                            label=f"Mua giữ cặp {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason="Giữ cặp rẻ 1-2v lên 2★ giữ máu",
                        )
                    )

        # H1 + Track 3A/4A: Early-game full-board safeguard with trait breakpoint synergy & interest guard (disabled under No Scout No Pivot!)
        if (
            level <= 6
            and not directives.lock_board_units
            and (used_board_slots + len(bench) + len(bought_slots_planned)) < max_board
            and free_bench_slots
            and not bench_full_hint
        ):
            filler_cands: List[Tuple[Tuple[int, float, int], int, str, int]] = []
            for slot_idx, raw_ck in enumerate(shop[:5]):
                if slot_idx in bought_slots_planned:
                    continue
                ck = normalize_champ_key(raw_ck or "")
                if not ck or ck in buy_interest_set:
                    continue
                if _is_shop_slot_cooled(slot_idx, ck):
                    continue
                if not _clear_mind_can_buy(ck, False, False):
                    continue
                cost = self._champ_cost(ck)
                if cost <= 2 and gold >= cost:
                    if (
                        gold_known
                        and eco_cap > 0
                        and breaks_interest(gold, cost, eco_cap)
                        and not need_units_for_empty_board
                        and hp > 35
                    ):
                        continue
                    c1, _ = self._copy_count(state_dict, ck)
                    is_pair = 1 if c1 >= 1 else 0
                    syn_delta = self._trait_synergy_delta(board, ck, comp_traits, directives=directives)
                    filler_cands.append(((is_pair, syn_delta, -cost), slot_idx, ck, cost))
            if filler_cands:
                filler_cands.sort(key=lambda x: x[0], reverse=True)
                needed = max(1, max_board - (used_board_slots + len(bench) + len(bought_slots_planned)))
                for (is_pair, syn_delta, _), slot_idx, ck, cost in filler_cands[:needed]:
                    bought_slots_planned.add(slot_idx)
                    reason_f = (
                        "Mua giữ cặp đầu trận cho đủ tướng ra sân"
                        if is_pair
                        else (f"Kích mốc tộc/hệ (+{syn_delta:.0f}đ) cho đủ đội hình" if syn_delta > 0 else "Mua tướng rẻ 1-2v giữ máu đầu trận")
                    )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=86,
                            label=f"Mua tạm {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason=reason_f,
                        )
                    )

        # Cluttered Mind (P0-3 / L12): in planning or combat, fill bench to 9/9 with cheapest 1-cost shop units (+3 XP/round > +1g!)
        # At Lv7+ when no 1-cost filler is available in shop, fall back to 2-cost filler respecting the gold floor.
        # Priority 87 (> Free Roll 86) so Free Roll never rolls away Cluttered Mind filler!
        if (
            directives.bench_mode == "cluttered"
            and active_phase in ("planning", "combat")
            and (len(bench) + len(bought_slots_planned)) < 9
            and not bench_full_hint
            and gold >= 1
            and not (gold_known and sg_hold_gold >= 85 and gold >= 70 and hp >= 40 and (gold >= 75 or gold - 1 < sg_hold_gold))
        ):
            slots_needed_clut = 9 - (len(bench) + len(bought_slots_planned))
            clut_cands_1: List[Tuple[Tuple[int, int, int], int, str, int]] = []
            clut_cands_2: List[Tuple[Tuple[int, int, int], int, str, int]] = []
            for slot_idx, raw_ck in enumerate(shop[:5]):
                if slot_idx in bought_slots_planned:
                    continue
                ck = normalize_champ_key(raw_ck or "")
                if not ck:
                    continue
                if _is_shop_slot_cooled(slot_idx, ck):
                    continue
                cost = self._champ_cost(ck)
                if cost not in (1, 2) or gold < cost:
                    continue
                if cost == 2 and level < 7:
                    continue
                if cost == 2 and gold_known and sg_hold_gold >= 85 and gold >= 70 and hp >= 40 and (gold >= 75 or gold - cost < sg_hold_gold):
                    continue
                # Allow breaking interest when 1-3 units away from 9/9 (+3 XP > +1g interest!)
                if (
                    slots_needed_clut > 3
                    and gold_known
                    and eco_cap > 0
                    and breaks_interest(gold, cost, eco_cap)
                    and hp > 35
                ):
                    continue
                c1_cl, _ = self._copy_count(state_dict, ck)
                entry_cl = ((cost, 0 if c1_cl >= 1 else 1, slot_idx), slot_idx, ck, cost)
                if cost == 1:
                    clut_cands_1.append(entry_cl)
                else:
                    clut_cands_2.append(entry_cl)
            clut_cands = clut_cands_1 if clut_cands_1 else (clut_cands_2 if level >= 7 else [])
            clut_cands.sort(key=lambda x: x[0])
            rem_gold_clut = gold
            for _rk_cl, slot_idx, ck, cost in clut_cands[:slots_needed_clut]:
                if rem_gold_clut < cost:
                    break
                if (
                    slots_needed_clut > 3
                    and gold_known
                    and eco_cap > 0
                    and breaks_interest(rem_gold_clut, cost, eco_cap)
                    and hp > 35
                ):
                    continue
                bought_slots_planned.add(slot_idx)
                rem_gold_clut -= cost
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.BUY_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=87,
                        label=f"Mua {self._champ_name(ck)} lấp đầy Bừa Bộn (ô {slot_idx + 1})",
                        reason="Lõi Bừa Bộn — lấp đầy 9/9 hàng chờ nhận +3 XP mỗi vòng",
                    )
                )

        # ===================================================================
        # D) PLANNING-ONLY TACTICAL ACTIONS (Orbs #1 Priority -> Anvils -> Board -> Items -> Consumables)
        # ===================================================================
        emitted_d3_swap_in = False
        emitted_remover = False
        if active_phase == "planning":
            # D1) Loot Orbs — TOP PLANNING PRIORITY (95): always collect dropped item/gold/champ orbs FIRST
            # before opening anvils, crafting/slamming items, buying/rolling shop, deploying, or selling!
            orb_bl = orb_blacklist or []
            cand_orbs: List[Tuple[int, int, str]] = []
            for item in (loot_orbs_xy or []):
                if not item or len(item) < 2:
                    continue
                ox, oy = int(item[0]), int(item[1])
                otier = str(item[2] or "blue") if len(item) >= 3 else "blue"
                if any(math.hypot(ox - int(bx), oy - int(by)) <= 65.0 for bx, by in orb_bl):
                    continue
                cand_orbs.append((ox, oy, otier))

            ordered_orbs = BoardVisionScanner.order_orbs_nearest_neighbor(
                cand_orbs,
                start_xy=tactician_xy,
                max_orbs=6,
            )
            tier_label_map = {
                "prismatic": "Hộp Kim Cương",
                "gold": "Hộp Vàng / Xu",
                "blue": "Hộp Trang Bị",
                "silver": "Hộp Báu Vật",
            }
            board_hexes_map = win.get("board_hexes") or {}
            occ_hex_pts: List[Tuple[int, int]] = []
            for rc_str_o in board.keys():
                try:
                    ro, co = map(int, rc_str_o.split(","))
                    hpt = board_hexes_map.get((ro, co))
                    if hpt:
                        occ_hex_pts.append((int(hpt[0]), int(hpt[1])))
                except (TypeError, ValueError):
                    continue
            walk_target_fn = getattr(BoardVisionScanner, "compute_orb_walk_target", None)
            sc_orb_p = max(0.35, float(win.get("scale") or 1.0))

            prev_pt: Optional[Tuple[int, int]] = (
                (int(tactician_xy[0]), int(tactician_xy[1])) if tactician_xy is not None else None
            )
            for orb_idx, (ox, oy, otier) in enumerate(ordered_orbs):
                fail_cnt = 0
                if orb_fail_counts:
                    fail_cnt = int(
                        orb_fail_counts.get(
                            (ox // 48, oy // 48),
                            orb_fail_counts.get((ox, oy), 0),
                        )
                        or 0
                    )
                if callable(walk_target_fn):
                    raw_cxy, raw_near = walk_target_fn(
                        (ox, oy),
                        prev_pt,
                        unit_bars_xy,
                        occ_hex_pts,
                        win,
                        attempt=fail_cnt,
                    )
                    click_xy = (int(round(raw_cxy[0])), int(round(raw_cxy[1])))
                    near_unit = bool(raw_near)
                else:
                    near_rad = 62.0 * sc_orb_p
                    near_unit = False
                    for bar in (unit_bars_xy or []):
                        if len(bar) >= 2 and math.hypot(ox - float(bar[0]), oy - (float(bar[1]) + 48.0 * sc_orb_p)) <= near_rad:
                            near_unit = True
                            break
                    if not near_unit:
                        for hx, hy in occ_hex_pts:
                            if math.hypot(ox - hx, oy - hy) <= near_rad:
                                near_unit = True
                                break
                    if near_unit or fail_cnt >= 1:
                        if prev_pt is not None and math.hypot(ox - prev_pt[0], oy - prev_pt[1]) >= 12.0 * sc_orb_p:
                            base_ang = math.atan2(oy - prev_pt[1], ox - prev_pt[0])
                        else:
                            base_ang = 0.0
                        ang = base_ang + (fail_cnt * 1.31)
                        overshoot = 64.0 * sc_orb_p
                        cx_w = int(round(ox + math.cos(ang) * overshoot))
                        cy_w = int(round(oy + math.sin(ang) * overshoot))
                        orect = win.get("orb_scan_rect")
                        if orect and len(orect) == 4:
                            cx_w = max(int(orect[0]) + 16, min(int(orect[0]) + int(orect[2]) - 16, cx_w))
                            cy_w = max(int(orect[1]) + 16, min(int(orect[1]) + int(orect[3]) - 16, cy_w))
                        click_xy = (cx_w, cy_w)
                    else:
                        click_xy = (ox, oy)

                orb_params: Dict[str, Any] = {
                    "xy": (ox, oy),
                    "click_xy": click_xy,
                    "near_unit": near_unit,
                    "orb_attempt": fail_cnt,
                    "orb_idx": orb_idx,
                    "orb_tier": otier,
                }
                if prev_pt is not None:
                    orb_params["walk_dist_px"] = int(round(math.hypot(click_xy[0] - prev_pt[0], click_xy[1] - prev_pt[1])))
                    if orb_idx == 0 and tactician_xy is not None:
                        orb_params["tactician_xy"] = (int(tactician_xy[0]), int(tactician_xy[1]))
                t_name = tier_label_map.get(otier, "Hộp Báu Vật")
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.PICKUP_ORB,
                        params=orb_params,
                        priority=95,
                        label=f"Nhặt {t_name} #{orb_idx + 1}",
                        reason="Ưu tiên nhặt hết gói đồ/vàng rơi trên sàn trước khi ghép đồ & mua tướng",
                    )
                )
                prev_pt = click_xy

            # Helper: pick Main Carry (or strongest board target / Main Tank) for targeted consumables (Lucky Item Chest, Masterwork Upgrade)
            def _pick_board_consumable_target(require_craftable_item: bool = False) -> Optional[Tuple[Tuple[int, int], str]]:
                comp_items_keys = {
                    normalize_champ_key(k)
                    for k, v in ((target_comp.items if target_comp else {}) or {}).items()
                    if normalize_champ_key(k) and v
                }
                best_cand: Optional[Tuple[Tuple[int, int, int, int, int, int], Tuple[int, int], str]] = None
                for rc_str_c, u_c in board.items():
                    uk_c = normalize_champ_key(u_c.get("key", ""))
                    if not uk_c or uk_c == "unknown" or u_c.get("identity_verified", True) is False:
                        continue
                    u_it_c = [normalize_item_key(x) for x in (u_c.get("items") or []) if normalize_item_key(x)]
                    if require_craftable_item:
                        has_upg = any(
                            x in ITEM_TO_RECIPE
                            and "radiant" not in x
                            and "emblem" not in x
                            and x not in TACTICIAN_ITEMS
                            and x not in _ORNN_ARTIFACT_KEYS_FSM
                            for x in u_it_c
                        )
                        if not has_upg:
                            continue
                    r_c, col_c = map(int, rc_str_c.split(","))
                    ch_c = self.db.champions.get(uk_c)
                    u_role_c = ch_c.role if ch_c else ""
                    is_carry_role = 1 if u_role_c in ("ad", "ap", "bruiser") else 0
                    in_comp_items = 1 if uk_c in comp_items_keys else 0
                    in_tgt = 1 if uk_c in (target_set | star_targets) else 0
                    star_c = int(u_c.get("star", 1))
                    cost_c = self._champ_cost(uk_c)
                    slot_metric = len(u_it_c) if require_craftable_item else (1 if len(u_it_c) < 3 else 0)
                    rk_c = (in_comp_items, in_tgt, is_carry_role, star_c, cost_c, slot_metric)
                    if best_cand is None or rk_c > best_cand[0]:
                        best_cand = (rk_c, (r_c, col_c), uk_c)
                return (best_cand[1], best_cand[2]) if best_cand is not None else None

            # D2) Open Anvils / Tome of Traits (arena-center) & Lucky Item Chests (target Main Carry!)
            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
                ik = normalize_item_key(it.get("key", ""))
                if any(k in ik for k in ("anvil", "tomeoftraits")):
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.OPEN_ANVIL,
                            params={"slot_idx": phys_slot, "item_key": ik},
                            priority=93,
                            label=f"Mở Gói Trang Bị (ô {phys_slot + 1})",
                            reason="Kéo gói đồ/búa rèn ra giữa sân để chọn trang bị",
                        )
                    )
                    break
                if "luckyitemchest" in ik:
                    carry_pick = _pick_board_consumable_target(require_craftable_item=False)
                    if carry_pick is not None:
                        carry_rc, carry_ck = carry_pick
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.OPEN_ANVIL,
                                params={
                                    "slot_idx": phys_slot,
                                    "item_key": ik,
                                    "zone": "board",
                                    "loc": carry_rc,
                                    "champ_key": carry_ck,
                                },
                                priority=93,
                                label=f"Mở Rương May Mắn → {self._champ_name(carry_ck)} (ô {phys_slot + 1})",
                                reason="Kéo Rương Trang Bị May Mắn lên Carry chính để mở Lò Rèn đồ chuẩn hệ",
                            )
                        )
                        break

            # Step-aligned MetaComp proxy for Stage 2-4 positioning when step_guide.step_positioning is provided
            pos_comp_eff = (
                _build_step_pos_comp(target_comp, sg_step_pos, sg_active_board)
                if (step_guide is not None and stage_num <= 4 and sg_step_pos)
                else target_comp
            )

            # Desired MetaTFT positioning map (used as fallback when PositioningEngine is unavailable)
            board_items_map: Dict[str, List[str]] = {}
            for bu in board.values():
                buk_bi = normalize_champ_key(bu.get("key", ""))
                if buk_bi and buk_bi != "unknown":
                    b_it_bi = [normalize_item_key(x) for x in (bu.get("items") or []) if normalize_item_key(x)]
                    if buk_bi not in board_items_map or len(b_it_bi) > len(board_items_map[buk_bi]):
                        board_items_map[buk_bi] = b_it_bi
            desired_pos: Dict[Tuple[int, int], str] = {}
            if self.pos_engine is None and stage_num <= 4 and sg_step_pos:
                for (sr_p, sc_p), ck_p in sg_step_pos.items():
                    dst_c_p = (6 - sc_p) if mirror_side else sc_p
                    desired_pos[(sr_p, dst_c_p)] = ck_p
            elif self.pos_engine is None and pos_comp_eff is not None:
                try:
                    desired_pos = build_counter_positioning(
                        pos_comp_eff,
                        self.db,
                        mirror_side=mirror_side,
                        enemy_side=enemy_side,
                        directives=directives,
                        board_items=board_items_map,
                    )
                except TypeError:
                    desired_pos = build_counter_positioning(
                        pos_comp_eff,
                        self.db,
                        mirror_side=mirror_side,
                        enemy_side=enemy_side,
                    )
            champ_to_desired_hex: Dict[str, Tuple[int, int]] = {
                normalize_champ_key(ck): rc for rc, ck in desired_pos.items() if normalize_champ_key(ck)
            }
            unit_occupied_rc: Set[Tuple[int, int]] = {
                (int(k.split(",")[0]), int(k.split(",")[1])) for k in board.keys()
            }
            occupied_rc: Set[Tuple[int, int]] = unit_occupied_rc | dummy_hexes_rc
            empty_hexes: Set[Tuple[int, int]] = {
                (r, c) for r in range(4) for c in range(7) if (r, c) not in occupied_rc
            }
            board_for_pos: Dict[str, Dict[str, Any]] = dict(board)
            for _dr_d, _dc_d in dummy_hexes_rc:
                _dk_s = f"{_dr_d},{_dc_d}"
                if _dk_s not in board_for_pos:
                    board_for_pos[_dk_s] = {
                        "key": "unknown",
                        "star": 1,
                        "items": [],
                        "identity_verified": False,
                    }

            # D3) Deploy Bench -> Board (Direct-to-Optimal PositioningEngine + 2-Slot Units + Role-Aware Swap-In + Double Trouble + No Scout No Pivot)
            is_golden_dragon = bool(getattr(directives, "golden_dragon", False))
            if bench:
                board_max_star_by_key: Dict[str, int] = {}
                board_min_star_by_key: Dict[str, int] = {}
                board_copy_counts: Counter[str] = Counter()
                for bu in board.values():
                    bk = normalize_champ_key(bu.get("key", ""))
                    if bk and bk != "unknown":
                        bst = max(1, int(bu.get("star", 1)))
                        board_max_star_by_key[bk] = max(board_max_star_by_key.get(bk, 0), bst)
                        board_min_star_by_key[bk] = min(board_min_star_by_key.get(bk, 99), bst)
                        board_copy_counts[bk] += 1
                board_keys: Set[str] = set(board_max_star_by_key.keys())

                bench_candidates: List[Tuple[Tuple[int, int, int, float, int], int, Dict[str, Any]]] = []
                for b_str, u in bench.items():
                    b_idx_cand = int(b_str)
                    uk = normalize_champ_key(u.get("key", ""))
                    if uk in llm_sell_set:
                        continue
                    # Double Trouble: skip deploying a 3rd copy of a unit already having >=2 copies on board!
                    if directives.double_trouble and uk and uk != "unknown" and board_copy_counts[uk] >= 2:
                        continue
                    # No Scout No Pivot: only deploy target/star units unless board is completely empty!
                    if directives.lock_board_units and bool(board):
                        if not uk or uk == "unknown" or uk not in (target_set | star_targets):
                            continue
                    is_known = 1 if (uk and uk != "unknown") else 0
                    allow_dt_dup = bool(
                        directives.double_trouble
                        and is_known
                        and uk in (target_set | star_targets)
                        and board_copy_counts[uk] == 1
                    )
                    # Fix unknown deploy priority: unknown gets already_on_board=0, and is_known ranks BEFORE already_on_board!
                    already_on_board = 0 if not is_known else (1 if (allow_dt_dup or uk not in board_keys) else 0)
                    not_llm_out = 0 if (is_known and uk in llm_out_set) else 1
                    c_score = self._unit_combat_score(
                        u,
                        board,
                        target_set,
                        llm_in_set,
                        comp_traits,
                        directives,
                        step_active_targets=sg_active_board,
                        unlock_bridge_champs=sg_unlock_bridge,
                    )
                    if allow_dt_dup:
                        c_score += 18.0
                    # Pandora's Bench rescue: prioritize pulling target/star carries out of rightmost reroll slots (6..8)!
                    in_pandora_danger = bool(
                        b_idx_cand >= protected_bench_min
                        and is_known
                        and uk in (target_set | star_targets)
                    )
                    if in_pandora_danger:
                        c_score += 8.0
                    bench_candidates.append(((not_llm_out, is_known, already_on_board, c_score, 1 if in_pandora_danger else 0), b_idx_cand, u))
                bench_candidates.sort(key=lambda x: x[0], reverse=True)

                deploy_fit = (
                    next(
                        (
                            (b_idx_c, cand_u)
                            for _, b_idx_c, cand_u in bench_candidates
                            if used_board_slots + self._unit_team_slots(cand_u, directives) <= max_board
                        ),
                        None,
                    )
                    if used_board_slots < max_board
                    else None
                )

                if deploy_fit is not None and empty_hexes:
                    b_idx, best_u = deploy_fit
                    uk = normalize_champ_key(best_u.get("key", ""))
                    u_items_dep = best_u.get("items") or []
                    u_is_front = self._is_frontline_unit(uk, u_items_dep)
                    dst_rc: Optional[Tuple[int, int]] = None
                    if self.pos_engine is not None:
                        try:
                            cand_rc = self.pos_engine.pick_deploy_hex(
                                board_for_pos,
                                best_u,
                                pos_comp_eff,
                                directives=directives,
                                live_players=live_players,
                                visual_enemy_side=enemy_side,
                                mirror_side=mirror_side,
                            )
                            if (
                                isinstance(cand_rc, (tuple, list))
                                and len(cand_rc) == 2
                                and 0 <= int(cand_rc[0]) <= 3
                                and 0 <= int(cand_rc[1]) <= 6
                                and (int(cand_rc[0]), int(cand_rc[1])) in empty_hexes
                            ):
                                dst_rc = (int(cand_rc[0]), int(cand_rc[1]))
                        except Exception:
                            dst_rc = None
                    if dst_rc is None:
                        exact_rc = champ_to_desired_hex.get(uk) if uk and uk != "unknown" else None
                        if exact_rc is not None:
                            row_ok_dst = ((exact_rc[0] <= 1) if u_is_front else (exact_rc[0] >= 2)) and self._is_row_compatible(
                                uk, exact_rc[0], u_items_dep
                            )
                            if exact_rc in empty_hexes and row_ok_dst:
                                dst_rc = exact_rc
                    if dst_rc is None:
                        free_desired = [
                            rc for rc in desired_pos.keys()
                            if rc in empty_hexes
                            and ((rc[0] <= 1) if u_is_front else (rc[0] >= 2))
                            and self._is_row_compatible(uk, rc[0], u_items_dep)
                        ]
                        if free_desired:
                            dst_rc = free_desired[0]
                        else:
                            pref_rows = (0, 1, 2, 3) if u_is_front else (3, 2, 1, 0)
                            pref_cols = (
                                (3, 2, 4, 1, 5, 0, 6)
                                if u_is_front
                                else ((6, 0, 5, 1, 4, 2, 3) if mirror_side else (0, 6, 1, 5, 2, 4, 3))
                            )
                            dst_rc = next(
                                ((r, c) for r in pref_rows for c in pref_cols if (r, c) in empty_hexes),
                                next(iter(sorted(empty_hexes))),
                            )
                    deploy_reason = (
                        f"Cứu tướng mục tiêu khỏi ô xoay Pandora (#{b_idx + 1}) & bổ sung sân ({used_board_slots}/{max_board})"
                        if (b_idx >= protected_bench_min and uk in (target_set | star_targets))
                        else f"Đang thiếu tướng trên sân ({used_board_slots}/{max_board})"
                    )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.DEPLOY_BENCH_TO_BOARD,
                            params={
                                "bench_idx": b_idx,
                                "row": dst_rc[0],
                                "col": dst_rc[1],
                                "champ_key": uk,
                                "lock_board_units": bool(directives.lock_board_units),
                                "golden_dragon": is_golden_dragon,
                            },
                            priority=87,
                            label=f"Đưa {self._champ_name(uk)} (#{b_idx + 1}) → ({dst_rc[0]},{dst_rc[1]})",
                            reason=deploy_reason,
                        )
                    )
                elif bench_candidates and board and not directives.lock_board_units:
                    # Precompute urgent field_trait_count missions completable by fielding 1 owned pure_bridge_set bench unit (bridge_deficit == 1)
                    urgent_bridge_trait_pools: Dict[str, List[Set[str]]] = {}
                    if step_guide is not None and pure_bridge_set:
                        for _m_d3 in _sg_missions_list(step_guide):
                            if _sg_mission_is_completed(_m_d3) or not _sg_mission_is_urgent(_m_d3):
                                continue
                            if _sg_mission_kind(_m_d3) != "field_trait_count":
                                continue
                            _raw_br_d3 = (
                                _m_d3.get("bridge_champs")
                                if isinstance(_m_d3, dict)
                                else getattr(_m_d3, "bridge_champs", None)
                            ) or []
                            _raw_tr_d3 = (
                                (_m_d3.get("target_trait_champs") or _m_d3.get("pool_champs") or _m_d3.get("trait_champs"))
                                if isinstance(_m_d3, dict)
                                else (
                                    getattr(_m_d3, "target_trait_champs", None)
                                    or getattr(_m_d3, "pool_champs", None)
                                    or getattr(_m_d3, "trait_champs", None)
                                )
                            ) or []
                            _br_set_d3 = {
                                normalize_champ_key(str(x or ""))
                                for x in _raw_br_d3
                                if normalize_champ_key(str(x or ""))
                            }
                            _pool_d3 = {
                                normalize_champ_key(str(x or ""))
                                for x in _raw_tr_d3
                                if normalize_champ_key(str(x or ""))
                            } | _br_set_d3
                            if not _pool_d3:
                                continue
                            _raw_bd_d3 = (
                                _m_d3.get("bridge_deficit")
                                if isinstance(_m_d3, dict)
                                else getattr(_m_d3, "bridge_deficit", None)
                            )
                            if _raw_bd_d3 is None:
                                _raw_bd_d3 = (
                                    _m_d3.get("deficit")
                                    if isinstance(_m_d3, dict)
                                    else getattr(_m_d3, "deficit", None)
                                )
                            _prog_d3 = str(
                                (_m_d3.get("progress_text") if isinstance(_m_d3, dict) else getattr(_m_d3, "progress_text", ""))
                                or ""
                            )
                            _req_d3_raw = (
                                (_m_d3.get("min_unique") or _m_d3.get("min_count"))
                                if isinstance(_m_d3, dict)
                                else (getattr(_m_d3, "min_unique", None) or getattr(_m_d3, "min_count", None))
                            )
                            _req_d3: Optional[int] = int(_req_d3_raw) if _req_d3_raw else None
                            _pm_d3 = re.search(r"(\d+)\s*/\s*(\d+)", _prog_d3)
                            if _pm_d3 and _req_d3 is None:
                                _req_d3 = int(_pm_d3.group(2))
                            _fielded_d3 = len(board_keys & _pool_d3)
                            if _req_d3 is not None:
                                _completes_with_one = (_req_d3 - _fielded_d3) == 1
                            elif _raw_bd_d3 is not None:
                                _completes_with_one = int(_raw_bd_d3) == 1
                            else:
                                _completes_with_one = False
                            if _completes_with_one:
                                for _pb_d3 in (pure_bridge_set & _pool_d3):
                                    if _pb_d3 not in board_keys:
                                        urgent_bridge_trait_pools.setdefault(_pb_d3, []).append(_pool_d3)

                    # Unified Combat Power Swap: account for 2-slot units, protect itemized holders (unless retired BIS transfer!), symmetric Double Trouble, prefer role/row compatibility within 2.0 pts!
                    swap_in_cands: List[Tuple[float, int, int, int, int, Dict[str, Any], str, Dict[str, Any], str]] = []
                    for _, b_idx, bench_u in bench_candidates:
                        bk = normalize_champ_key(bench_u.get("key", ""))
                        if not bk or bk == "unknown" or bench_u.get("identity_verified", True) is False:
                            continue
                        # Finding #1: NEVER swap a retired unit (`bk in sg_retire_units`) back onto a full board!
                        if step_guide is not None and bk in sg_retire_units and (len(board) >= max_board or used_board_slots >= max_board):
                            continue
                        b_star = max(1, int(bench_u.get("star", 1)))
                        b_slots = self._unit_team_slots(bench_u, directives)
                        b_items = bench_u.get("items") or []
                        b_comp_items = self._count_completed_items(b_items)
                        is_dup_on_board = bk in board_max_star_by_key
                        dt_second_copy = bool(
                            directives.double_trouble
                            and bk in (target_set | star_targets)
                            and board_copy_counts[bk] == 1
                        )
                        min_board_star = board_min_star_by_key.get(bk, board_max_star_by_key.get(bk, 0))
                        if is_dup_on_board and b_star <= min_board_star and not dt_second_copy:
                            continue  # Never swap in duplicate unless strictly higher star than lowest board copy (or Double Trouble 2nd copy)!
                        b_ch = self.db.champions.get(bk)
                        b_front = self._is_frontline_unit(bk, b_items)

                        for rc_str, board_u in board.items():
                            rc_parts_d3 = rc_str.split(",")
                            if len(rc_parts_d3) == 2 and (int(rc_parts_d3[0]), int(rc_parts_d3[1])) in dummy_hexes_rc:
                                continue
                            uk = normalize_champ_key(board_u.get("key", ""))
                            u_star = max(1, int(board_u.get("star", 1)))
                            u_items = board_u.get("items") or []
                            if not uk or uk == "unknown" or board_u.get("identity_verified", True) is False or u_star >= 3:
                                continue
                            # Finding #1: NEVER let a retired bench unit replace an active_board_targets / target_set unit!
                            if step_guide is not None and bk in sg_retire_units and uk in (sg_active_board | target_set):
                                continue
                            u_slots = self._unit_team_slots(board_u, directives)
                            if used_board_slots - u_slots + b_slots > max_board:
                                continue
                            # Check retired item-holder transition deadlock break (no Magnetic Remover + final carry ready to receive BIS!)
                            retire_bis_cnt = 0
                            retire_carries: Set[str] = set()
                            is_retire_item_swap = False
                            if u_items and not has_remover_any and step_guide is not None and uk in sg_retire_units and bk != uk:
                                retire_bis_cnt, retire_carries = _retired_holder_bis_matches(board_u)
                                n_ret_sell_d3 = _returned_slots_on_sell(u_items)
                                if (
                                    retire_bis_cnt >= 1
                                    and retire_carries
                                    and len(item_bench) + n_ret_sell_d3 <= 10
                                    and bk not in sg_retire_units
                                    and (bk in retire_carries or bk in target_set or bk in sg_active_board or bk in sg_cap_targets)
                                ):
                                    is_retire_item_swap = True
                            # Protect itemized units (incl. non-target item holders with >=2 completed items or >=1 completed vs 0-item bench unit!)
                            if u_items and not is_retire_item_swap:
                                if b_star <= 1 or uk in target_set:
                                    continue
                                u_comp_items = self._count_completed_items(u_items)
                                if u_comp_items >= 2 or (u_comp_items >= 1 and b_comp_items == 0):
                                    continue
                            # If bench unit is a higher-star duplicate of a board copy (not Double Trouble 2nd copy), only replace that lower-star copy!
                            if is_dup_on_board and not dt_second_copy and (uk != bk or u_star >= b_star):
                                continue
                            if dt_second_copy and uk == bk:
                                continue
                            board_without = {k: v for k, v in board.items() if k != rc_str}
                            cur_sc = self._unit_combat_score(
                                board_u,
                                board_without,
                                target_set,
                                llm_in_set,
                                comp_traits,
                                directives,
                                step_active_targets=sg_active_board,
                                unlock_bridge_champs=sg_unlock_bridge,
                            )
                            new_sc = self._unit_combat_score(
                                bench_u,
                                board_without,
                                target_set,
                                llm_in_set,
                                comp_traits,
                                directives,
                                step_active_targets=sg_active_board,
                                unlock_bridge_champs=sg_unlock_bridge,
                            )
                            # Symmetric Double Trouble +18.0 on cur_sc when breaking an active 2-copy pair (unless upgrading same key)
                            if directives.double_trouble and board_copy_counts[uk] == 2 and bk != uk:
                                cur_sc += 18.0
                            if dt_second_copy:
                                new_sc += 18.0
                            # Pandora's Bench rescue swap: rescue target carry from slots 6..8 while pushing non-target fodder into Pandora slot!
                            if b_idx >= protected_bench_min and bk in (target_set | star_targets) and uk not in (target_set | star_targets):
                                new_sc += 8.0
                            # D3 1-Round Bridge Unlock Swap: +12.0 temporary bonus when fielding 1 pure_bridge_set unit completes an urgent field_trait_count mission!
                            # Never swap out a unique already-fielded pool member of that same urgent mission (would stay at 4/5 instead of hitting 5/5)!
                            if bk in urgent_bridge_trait_pools and board_copy_counts[uk] <= 1:
                                if all(uk in _mp_d3 for _mp_d3 in urgent_bridge_trait_pools[bk]):
                                    continue
                            is_bridge_1rnd_unlock = False
                            if bk in urgent_bridge_trait_pools and not u_items and u_star < 3:
                                if any(uk not in _mp_d3 for _mp_d3 in urgent_bridge_trait_pools[bk]):
                                    new_sc += 12.0
                                    is_bridge_1rnd_unlock = True
                            gain = new_sc - cur_sc
                            if (
                                is_bridge_1rnd_unlock
                                and u_star == 1
                                and uk not in sg_mandatory_3stars
                                and uk not in star_targets
                                and gain > -6.0
                            ):
                                gain = max(gain, 6.5)
                            swap_note = ""
                            if is_retire_item_swap:
                                gain = max(gain, 26.0 if bk in retire_carries else 16.0)
                                swap_note = f"Đẩy tướng giữ đồ nghỉ hưu {self._champ_name(uk)} về Bench để bán trả {retire_bis_cnt} đồ BIS cho Carry!"
                            elif is_bridge_1rnd_unlock:
                                swap_note = f"[MỞ KHÓA] Kẹp tạm {self._champ_name(bk)} 1 vòng để kích đủ mốc mở khóa tướng!"
                            if gain >= 6.0:
                                r0 = int(rc_str.split(",")[0])
                                u_ch = self.db.champions.get(uk)
                                row_compat = 1 if self._is_row_compatible(bk, r0, b_items) else 0
                                same_band = 1 if (b_front == self._is_frontline_unit(uk, u_items)) else 0
                                same_role = 1 if (b_ch and u_ch and b_ch.role == u_ch.role) else 0
                                swap_in_cands.append((gain, row_compat, same_band, same_role, b_idx, bench_u, rc_str, board_u, swap_note))

                    if swap_in_cands:
                        max_gain = max(c[0] for c in swap_in_cands)
                        near_best = [c for c in swap_in_cands if c[0] >= max_gain - 2.0]
                        best_swap = max(near_best, key=lambda c: (c[1], c[2], c[3], c[0]))
                        gain, row_compat, _sb, _sr, b_idx, bench_u, rc_str, board_u, swap_note = best_swap
                        bk = normalize_champ_key(bench_u.get("key", ""))
                        uk = normalize_champ_key(board_u.get("key", ""))
                        r0, c0 = map(int, rc_str.split(","))
                        swap_params: Dict[str, Any] = {
                            "bench_idx": b_idx,
                            "row": r0,
                            "col": c0,
                            "champ_key": bk,
                            "swap_out": uk,
                            "lock_board_units": bool(directives.lock_board_units),
                            "golden_dragon": is_golden_dragon,
                        }
                        if swap_note:
                            if not row_compat:
                                swap_params["needs_reposition"] = True
                            swap_reason = swap_note
                        elif not row_compat:
                            swap_params["needs_reposition"] = True
                            swap_reason = f"Tăng sức mạnh đội hình (+{gain:.0f}đ • lệch hàng, sẽ tự xếp lại ngay)"
                        else:
                            swap_reason = f"Tăng sức mạnh đội hình (+{gain:.0f}đ)"
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.DEPLOY_BENCH_TO_BOARD,
                                params=swap_params,
                                priority=84,
                                label=f"Thay {self._champ_name(bk)} vào chỗ {self._champ_name(uk)}",
                                reason=swap_reason,
                            )
                        )
                        emitted_d3_swap_in = True

            # D4) Bench from Board (guarded: NEVER bench 3★, 2-3 item units, or with no replacement on bench!)
            has_bench_replacement = any(
                normalize_champ_key(bu.get("key", "")) not in ("", "unknown")
                and normalize_champ_key(bu.get("key", "")) not in (llm_out_set | llm_sell_set)
                for bu in bench.values()
            )
            if llm_out_set and free_bench_slots and has_bench_replacement and not directives.lock_board_units:
                for rc_str, u in board.items():
                    uk_out = normalize_champ_key(u.get("key", ""))
                    if uk_out not in llm_out_set:
                        continue
                    if int(u.get("star", 1)) >= 3 or len(u.get("items") or []) >= 2:
                        continue
                    r0, c0 = map(int, rc_str.split(","))
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BENCH_FROM_BOARD,
                            params={
                                "row": r0,
                                "col": c0,
                                "bench_idx": free_bench_slots[0],
                                "champ_key": uk_out,
                                "lock_board_units": bool(directives.lock_board_units),
                            },
                            priority=82,
                            label=f"Rút {self._champ_name(uk_out)} về Bench #{free_bench_slots[0] + 1}",
                            reason="Theo kế hoạch xoay bài AI",
                        )
                    )
                    break

            # D5) Consumables: Champion Duplicators (7-cost support + strict 2★/3★ discipline!)
            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
                ik = normalize_item_key(it.get("key", ""))
                if "duplicator" not in ik:
                    continue
                max_cost = 2 if "small" in ik else (3 if "lesser" in ik else 10)
                dup_eligible_set = target_set | star_targets | sg_active_board
                best_dup_target: Optional[Tuple[int, str, Any, str, int]] = None
                for zone, mapping in (("board", board), ("bench", bench)):
                    for loc_k, u in mapping.items():
                        # C7: Never waste a Duplicator on an unverified board hex
                        if zone == "board" and u.get("identity_verified", True) is False:
                            continue
                        uk = normalize_champ_key(u.get("key", ""))
                        if not uk or uk == "unknown" or uk not in dup_eligible_set or self._has_three_star(state_dict, uk):
                            continue
                        cost = self._champ_cost(uk)
                        if cost > max_cost:
                            continue
                        c1, c2 = self._copy_count(state_dict, uk)
                        hits_3 = (c2 == 2 and c1 == 2)
                        allow_dup_c2 = (c2 == 0) or bool(directives.double_trouble) or (uk in star_targets)
                        if max_cost >= 5:
                            cost_ok_2 = (cost >= 4) or (cost == 3 and (uk in star_targets or hp <= 30))
                        else:
                            cost_ok_2 = (cost >= 2)
                        hits_2 = (c1 == 2) and allow_dup_c2 and cost_ok_2
                        if hits_3 or hits_2:
                            score = (100 if hits_3 else 50) + cost * 5
                            loc_val = tuple(map(int, loc_k.split(","))) if zone == "board" else int(loc_k)
                            if best_dup_target is None or score > best_dup_target[0]:
                                best_dup_target = (score, zone, loc_val, uk, cost)
                if best_dup_target is not None:
                    _, zone, loc_val, uk, cost = best_dup_target
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.USE_DUPLICATOR,
                            params={
                                "slot_idx": phys_slot,
                                "duplicator_key": ik,
                                "zone": zone,
                                "loc": loc_val,
                                "unit_cost": cost,
                                "champ_key": uk,
                            },
                            priority=83,
                            label=f"Nhân bản {self._champ_name(uk)} ({ITEM_VI_NAMES.get(ik, 'Duplicator')})",
                            reason="Dùng Máy Nhân Bản chốt nâng sao tức thì",
                        )
                    )
                    break

            # D6) Consumables: Magnetic / Golden Remover & Reforger (C2: physical slot index + per-unit/per-champ cooldown + strict item safety!)
            emitted_reforger = False
            rem_cd = remover_cooldown_locs or set()
            has_remover_bench = has_remover_any
            artifact_roles_map = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}
            tactician_item_keys = TACTICIAN_ITEMS
            comp_tr_toks_d6, comp_tr_low_d6 = (
                self.item_planner._build_comp_trait_matchers(target_comp)
                if target_comp is not None
                else (set(), set())
            )

            def _is_strictly_wrong_role(i_role: str, u_role: str) -> bool:
                if not i_role or not u_role or i_role == "flex" or i_role == u_role:
                    return False
                if u_role == "tank":
                    return i_role in ("ad", "ap")
                if u_role == "ap":
                    return i_role in ("tank", "ad", "bruiser")
                if u_role == "ad":
                    return i_role in ("tank", "ap")
                if u_role == "bruiser":
                    return i_role == "ap"
                return False

            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
                ik = normalize_item_key(it.get("key", ""))
                if ik in _REMOVER_KEYS and not emitted_remover:
                    # Finding #13: Safely load Tier S blueprint emblem_holders / item_holders / bis_items for D6 transfers
                    bp_emblem_holders_d6: Dict[str, List[str]] = {}
                    bp_item_holders_d6: Dict[str, Set[str]] = {k: set(v) for k, v in sg_holder_map.items()}
                    bp_bis_items_d6: Dict[str, List[str]] = {}
                    try:
                        _bp_d6 = get_tier_s_blueprint(target_comp) if target_comp is not None else None
                        if isinstance(_bp_d6, dict):
                            if isinstance(_bp_d6.get("emblem_holders"), dict):
                                for _ek_r, _eh_r in _bp_d6["emblem_holders"].items():
                                    _ek_n = normalize_item_key(str(_ek_r or ""))
                                    _eh_list = [
                                        normalize_champ_key(str(h))
                                        for h in (_eh_r or [])
                                        if normalize_champ_key(str(h)) and normalize_champ_key(str(h)) != "unknown"
                                    ]
                                    if _ek_n and _eh_list:
                                        bp_emblem_holders_d6[_ek_n] = _eh_list
                                        bp_emblem_holders_d6.setdefault(_canon_emblem_key(_ek_n), _eh_list)
                            if isinstance(_bp_d6.get("item_holders"), dict):
                                for _ic_r, _ih_r in _bp_d6["item_holders"].items():
                                    _ic_n = normalize_champ_key(str(_ic_r or ""))
                                    _ih_set = {
                                        normalize_champ_key(str(h))
                                        for h in (_ih_r or [])
                                        if normalize_champ_key(str(h)) and normalize_champ_key(str(h)) != "unknown"
                                    }
                                    if _ic_n and _ih_set:
                                        bp_item_holders_d6.setdefault(_ic_n, set()).update(_ih_set)
                            if isinstance(_bp_d6.get("bis_items"), dict):
                                for _bc_r, _bi_r in _bp_d6["bis_items"].items():
                                    _bc_n = normalize_champ_key(str(_bc_r or ""))
                                    _bi_list = [
                                        normalize_item_key(str(x))
                                        for x in (_bi_r or [])
                                        if normalize_item_key(str(x))
                                    ]
                                    if _bc_n and _bi_list:
                                        bp_bis_items_d6[_bc_n] = _bi_list
                    except Exception:
                        pass
                    incompat_fn_d6 = getattr(self.db, "champ_has_incompatible_trait", None)
                    remover_total_cnt_d6 = sum(
                        max(1, int(x.get("count", 1) or 1))
                        for x in item_bench
                        if normalize_item_key(x.get("key", "")) in _REMOVER_KEYS
                    )
                    can_spend_remover_case2 = (
                        stage_num >= 3
                        or ik == "goldenitemremover"
                        or remover_total_cnt_d6 >= 2
                    )

                    # Collect on-board target units with free item slots + item count + star/cost + exact BIS & role
                    board_targets_open: List[Tuple[str, str, Set[str], int, int, int]] = []
                    for bu in board.values():
                        bk = normalize_champ_key(bu.get("key", ""))
                        b_nitems = len(bu.get("items") or [])
                        if bk and bk in target_set and b_nitems < 3:
                            ch_b = self.db.champions.get(bk)
                            b_role = ch_b.role if ch_b else ""
                            b_star = max(1, int(bu.get("star", 1)))
                            b_cost = self._champ_cost(bk)
                            bis_for_b = {
                                normalize_item_key(x)
                                for x in ((target_comp.items or {}).get(bk) or [])
                                if normalize_item_key(x)
                            } if target_comp else set()
                            board_targets_open.append((bk, b_role, bis_for_b, b_nitems, b_star, b_cost))

                    remover_target: Optional[Tuple[str, Any, Dict[str, Any]]] = None
                    remover_reason = "Chuyển trang bị sang Carry chính trong đội hình"
                    remover_priority = 79
                    # Priority 1: Strip verified retired item-holder (step_guide.retire_units) holding >=1 BIS item for an owned final carry!
                    if step_guide is not None and sg_retire_units and owned_final_carries_all:
                        for rc_str, u in board.items():
                            r0, c0 = map(int, rc_str.split(","))
                            uk = normalize_champ_key(u.get("key", ""))
                            if ("board", (r0, c0)) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                continue
                            if u.get("identity_verified", True) is False:
                                continue
                            held_raw = u.get("items") or []
                            n_ret_rem = ActionInvariantValidator._effective_returned_item_count(held_raw)
                            if not held_raw or n_ret_rem < 1 or len(item_bench) + n_ret_rem > 10:
                                continue
                            m_cnt_rem, _m_carries_rem = _retired_holder_bis_matches(u)
                            if m_cnt_rem >= 1:
                                remover_target = ("board", (r0, c0), u)
                                remover_reason = f"Ưu tiên gỡ {m_cnt_rem} đồ BIS từ tướng giữ đồ nghỉ hưu {self._champ_name(uk)} sang Carry chính!"
                                remover_priority = 85
                                break
                        if remover_target is None:
                            for b_str, u in bench.items():
                                loc_b = int(b_str)
                                uk = normalize_champ_key(u.get("key", ""))
                                if ("bench", loc_b) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                    continue
                                held_raw = u.get("items") or []
                                n_ret_rem = ActionInvariantValidator._effective_returned_item_count(held_raw)
                                if not held_raw or n_ret_rem < 1 or len(item_bench) + n_ret_rem > 10:
                                    continue
                                m_cnt_rem, _m_carries_rem = _retired_holder_bis_matches(u)
                                if m_cnt_rem >= 1:
                                    remover_target = ("bench", loc_b, u)
                                    remover_reason = f"Gỡ {m_cnt_rem} đồ BIS từ tướng giữ đồ nghỉ hưu {self._champ_name(uk)} (Bench) sang Carry chính!"
                                    remover_priority = 85
                                    break

                    # Finding #13 Case 1: Emblem transfer from non-preferred holder (e.g. CookingPot Bodyguard Emblem on temp sett 2★ -> vi/drmundo/zeri)
                    if remover_target is None and bp_emblem_holders_d6:
                        for _ezone, _emap in (("board", board), ("bench", bench)):
                            if remover_target is not None:
                                break
                            for _eloc_s, u in _emap.items():
                                _eloc: Any = tuple(map(int, _eloc_s.split(","))) if _ezone == "board" else int(_eloc_s)
                                uk = normalize_champ_key(u.get("key", ""))
                                if (_ezone, _eloc) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                    continue
                                if _ezone == "board" and u.get("identity_verified", True) is False:
                                    continue
                                if not uk or uk == "unknown":
                                    continue
                                held_raw = u.get("items") or []
                                n_ret_e = ActionInvariantValidator._effective_returned_item_count(held_raw)
                                if not held_raw or n_ret_e < 1 or len(item_bench) + n_ret_e > 10:
                                    continue
                                held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                                if any(x in ("thiefsgloves", "thiefsglovesradiant") or x in tactician_item_keys for x in held_norm):
                                    continue
                                matched_emb_transfer = False
                                for h_ik in held_norm:
                                    if "emblem" not in h_ik:
                                        continue
                                    h_canon = _canon_emblem_key(h_ik)
                                    pref_holders = bp_emblem_holders_d6.get(h_ik) or bp_emblem_holders_d6.get(h_canon) or []
                                    if not pref_holders or uk in pref_holders:
                                        continue
                                    # Verify a preferred holder IS currently on board with < 3 items & legally able to equip it
                                    pref_recip_ck = ""
                                    for p_ck in pref_holders:
                                        for bu in board.values():
                                            if bu.get("identity_verified", True) is False:
                                                continue
                                            if normalize_champ_key(bu.get("key", "")) != p_ck:
                                                continue
                                            p_items = [normalize_item_key(x) for x in (bu.get("items") or []) if normalize_item_key(x)]
                                            if len(p_items) >= 3:
                                                continue
                                            if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in p_items):
                                                continue
                                            if any(x == h_ik or _canon_emblem_key(x) == h_canon for x in p_items):
                                                continue
                                            if callable(incompat_fn_d6) and incompat_fn_d6(p_ck, h_ik):
                                                continue
                                            pref_recip_ck = p_ck
                                            break
                                        if pref_recip_ck:
                                            break
                                    if pref_recip_ck:
                                        remover_target = (_ezone, _eloc, u)
                                        remover_priority = 83
                                        remover_reason = f"Chuyển Ấn {ITEM_VI_NAMES.get(h_ik, h_ik)} từ {self._champ_name(uk)} sang {self._champ_name(pref_recip_ck)}!"
                                        matched_emb_transfer = True
                                        break
                                if matched_emb_transfer:
                                    break

                    if remover_target is None and board_targets_open:
                        def _bench_holder_items_wanted_by_target(held_raw: List[Any]) -> bool:
                            held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                            if not held_norm:
                                return False
                            tg_key = next((x for x in held_norm if x in ("thiefsgloves", "thiefsglovesradiant")), None)
                            real_held = [tg_key] if tg_key is not None else held_norm
                            for h_ik in real_held:
                                if h_ik in BASE_COMPONENTS_VI:
                                    continue
                                is_tg = h_ik in ("thiefsgloves", "thiefsglovesradiant")
                                base_h = ItemCraftPlanner._base_bis_key(h_ik)
                                h_role = ITEM_ROLE_MAP.get(base_h) or artifact_roles_map.get(h_ik) or ""
                                for _bk, b_role, bis_for_b, b_nitems, b_star, _b_cost in board_targets_open:
                                    if is_tg and b_nitems > 0:
                                        continue
                                    if h_ik in bis_for_b or base_h in bis_for_b:
                                        return True
                                    if h_role and h_role != "flex" and h_role == b_role:
                                        return True
                                    if h_role == "flex" and (bool(bis_for_b) or b_star >= 2):
                                        return True
                            return False

                        # Real BIS recipients on board for strict board-holder stripping
                        real_bis_recipients = [
                            t for t in board_targets_open if (bool(t[2]) or (t[4] >= 2 and t[5] >= 3))
                        ]

                        def _board_holder_strict_bis_transfer(
                            held_raw: List[Any],
                            holder_star: int,
                            holder_cost: int,
                        ) -> bool:
                            if not real_bis_recipients:
                                return False
                            held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                            if not held_norm:
                                return False
                            tg_key = next((x for x in held_norm if x in ("thiefsgloves", "thiefsglovesradiant")), None)
                            real_held = [tg_key] if tg_key is not None else held_norm
                            for h_ik in real_held:
                                if h_ik in BASE_COMPONENTS_VI:
                                    continue
                                is_tg = h_ik in ("thiefsgloves", "thiefsglovesradiant")
                                base_h = ItemCraftPlanner._base_bis_key(h_ik)
                                for _bk, _b_role, bis_for_b, b_nitems, b_star, b_cost in real_bis_recipients:
                                    if is_tg and b_nitems > 0:
                                        continue
                                    # Require EXACT BIS match — never strip a fighting unit for generic flex/role match!
                                    if not (h_ik in bis_for_b or base_h in bis_for_b):
                                        continue
                                    # Thief's Gloves protection on 2★+ board holders
                                    if is_tg and holder_star >= 2:
                                        if not (
                                            b_star >= 2
                                            and b_cost > holder_cost
                                            and b_nitems == 0
                                            and ("thiefsgloves" in bis_for_b or "thiefsglovesradiant" in bis_for_b)
                                        ):
                                            continue
                                    # Star protection: never gut a 2★+ fighting unit to feed a 1★ unit (except 4-5g 0-item carry)
                                    if holder_star >= 2 and not (b_star >= 2 or (b_cost >= 4 and b_nitems == 0)):
                                        continue
                                    return True
                            return False

                        # Prefer stripping benched non-target holders first (zero risk of re-equip ping-pong),
                        # ONLY when holding >=1 completed item wanted by an on-board target (matching Board & TG 0-item rules!)
                        for b_str, u in bench.items():
                            loc_b = int(b_str)
                            uk = normalize_champ_key(u.get("key", ""))
                            if ("bench", loc_b) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                continue
                            held_raw = u.get("items") or []
                            if (
                                uk not in target_set
                                and held_raw
                                and len(item_bench) + len(held_raw) <= 10
                                and _bench_holder_items_wanted_by_target(held_raw)
                            ):
                                remover_target = ("bench", loc_b, u)
                                break
                        # On-board non-target holders: strict Challenger protection (verified hex, exact BIS, star & TG guards!)
                        if remover_target is None and real_bis_recipients:
                            for rc_str, u in board.items():
                                r0, c0 = map(int, rc_str.split(","))
                                uk = normalize_champ_key(u.get("key", ""))
                                if ("board", (r0, c0)) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                    continue
                                if u.get("identity_verified", True) is False:
                                    continue
                                held_raw = u.get("items") or []
                                if not uk or uk == "unknown" or uk in target_set or not held_raw or len(item_bench) + len(held_raw) > 10:
                                    continue
                                holder_star = max(1, int(u.get("star", 1)))
                                holder_cost = self._champ_cost(uk)
                                if _board_holder_strict_bis_transfer(held_raw, holder_star, holder_cost):
                                    remover_target = ("board", (r0, c0), u)
                                    break

                    # Non-Pandora target_set board unit recovery:
                    # (a) All held items are strictly wrong-role AND off own BIS AND exact BIS for another open board target
                    # (b) Low-cost (<=2g, not star_target, not in target_comp.items) unit holding >=2 exact BIS for an active 4-5g Carry on board
                    if remover_target is None and board_targets_open:
                        comp_items_map_d6 = (
                            {
                                normalize_champ_key(k): {normalize_item_key(x) for x in (v or []) if normalize_item_key(x)}
                                for k, v in (target_comp.items or {}).items()
                                if normalize_champ_key(k) and v
                            }
                            if target_comp
                            else {}
                        )
                        high_carry_open_d6 = [t for t in board_targets_open if t[5] >= 4 and bool(t[2])]
                        for rc_str, u in board.items():
                            r0, c0 = map(int, rc_str.split(","))
                            uk = normalize_champ_key(u.get("key", ""))
                            if ("board", (r0, c0)) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                continue
                            if u.get("identity_verified", True) is False:
                                continue
                            if not uk or uk not in target_set:
                                continue
                            held_raw = u.get("items") or []
                            n_ret_u = ActionInvariantValidator._effective_returned_item_count(held_raw)
                            if not held_raw or n_ret_u < 1 or len(item_bench) + n_ret_u > 10:
                                continue
                            held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                            if not held_norm:
                                continue
                            if any(
                                x in BASE_COMPONENTS_VI
                                or x in ("thiefsgloves", "thiefsglovesradiant")
                                or x in tactician_item_keys
                                for x in held_norm
                            ):
                                continue
                            ch_u = self.db.champions.get(uk)
                            u_role = ch_u.role if ch_u else ""
                            if self._is_frontline_unit(uk, held_norm) and u_role == "ap":
                                u_role = "bruiser"
                            bis_for_u = comp_items_map_d6.get(uk, set())

                            if u_role:
                                other_open = [t for t in board_targets_open if t[0] != uk]
                                if other_open:
                                    all_wrong_and_wanted = True
                                    for h_ik in held_norm:
                                        base_h = ItemCraftPlanner._base_bis_key(h_ik)
                                        if h_ik in bis_for_u or base_h in bis_for_u or "emblem" in h_ik:
                                            all_wrong_and_wanted = False
                                            break
                                        h_role = ITEM_ROLE_MAP.get(base_h) or artifact_roles_map.get(h_ik) or ""
                                        if not _is_strictly_wrong_role(h_role, u_role):
                                            all_wrong_and_wanted = False
                                            break
                                        if not any((h_ik in t[2] or base_h in t[2]) for t in other_open):
                                            all_wrong_and_wanted = False
                                            break
                                    if all_wrong_and_wanted:
                                        remover_target = ("board", (r0, c0), u)
                                        remover_reason = "Tháo đồ lệch vai trò sang đúng tướng mục tiêu cầm BIS trên sân"
                                        break

                            u_cost = self._champ_cost(uk)
                            if (
                                high_carry_open_d6
                                and u_cost <= 2
                                and uk not in star_targets
                                and uk not in comp_items_map_d6
                            ):
                                for t_bk, _t_role, t_bis, _t_ni, _t_st, _t_co in high_carry_open_d6:
                                    if t_bk == uk:
                                        continue
                                    matched_for_carry = sum(
                                        1
                                        for h_ik in held_norm
                                        if h_ik in t_bis or ItemCraftPlanner._base_bis_key(h_ik) in t_bis
                                    )
                                    if matched_for_carry >= 2:
                                        remover_target = ("board", (r0, c0), u)
                                        remover_reason = f"Chuyển {matched_for_carry} món BIS từ {self._champ_name(uk)} sang Carry {self._champ_name(t_bk)}"
                                        break
                                if remover_target is not None:
                                    break

                    # Finding #13 Case 2: Stray unlock loose component & BIS item transfer on board
                    # (e.g. off-role AD bfsword on tank taric once ashe is unlocked & on board, or spearofshojin on ziggs once lulu is on board;
                    # NOT gated on cost >= 4 and allowing loose BIS component strip when keeping >= 1 spare if stacked or in Stage 3+!)
                    if remover_target is None and can_spend_remover_case2 and board:
                        carry_rem_bis_d6: Dict[str, Tuple[Set[str], Set[str], int, int]] = {}
                        for bu in board.values():
                            if bu.get("identity_verified", True) is False:
                                continue
                            bk = normalize_champ_key(bu.get("key", ""))
                            if not bk or bk == "unknown" or bk not in (target_set | sg_active_board | star_targets):
                                continue
                            b_items_n = [normalize_item_key(x) for x in (bu.get("items") or []) if normalize_item_key(x)]
                            if len(b_items_n) >= 3 or any(x in ("thiefsgloves", "thiefsglovesradiant") for x in b_items_n):
                                continue
                            raw_bis_list = (
                                list((target_comp.items or {}).get(bk) or [])
                                if (target_comp is not None and (target_comp.items or {}).get(bk))
                                else list(bp_bis_items_d6.get(bk) or [])
                            )
                            if not raw_bis_list and bk in comp_and_plan_bis:
                                raw_bis_list = list(comp_and_plan_bis[bk])
                            if not raw_bis_list:
                                continue
                            bis_need_cnt: Counter[str] = Counter(
                                ItemCraftPlanner._base_bis_key(normalize_item_key(x))
                                for x in raw_bis_list
                                if normalize_item_key(x)
                            )
                            for eq_x in b_items_n:
                                eq_b = ItemCraftPlanner._base_bis_key(eq_x)
                                if bis_need_cnt.get(eq_b, 0) > 0:
                                    bis_need_cnt[eq_b] -= 1
                            rem_done_c = {k_b for k_b, cnt_b in bis_need_cnt.items() if cnt_b > 0}
                            if not rem_done_c:
                                continue
                            rem_comp_c: Set[str] = set()
                            for k_b in rem_done_c:
                                rec_b = ITEM_TO_RECIPE.get(k_b)
                                if rec_b:
                                    rem_comp_c.update(rec_b)
                            b_st_c = max(1, int(bu.get("star", 1)))
                            b_co_c = self._champ_cost(bk)
                            if bk in carry_rem_bis_d6:
                                prev_d, prev_c, prev_st, prev_co = carry_rem_bis_d6[bk]
                                carry_rem_bis_d6[bk] = (prev_d | rem_done_c, prev_c | rem_comp_c, max(prev_st, b_st_c), max(prev_co, b_co_c))
                            else:
                                carry_rem_bis_d6[bk] = (rem_done_c, rem_comp_c, b_st_c, b_co_c)

                        if carry_rem_bis_d6:
                            for rc_str, u in board.items():
                                r0, c0 = map(int, rc_str.split(","))
                                uk = normalize_champ_key(u.get("key", ""))
                                if ("board", (r0, c0)) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                    continue
                                if u.get("identity_verified", True) is False:
                                    continue
                                if not uk or uk == "unknown":
                                    continue
                                held_raw = u.get("items") or []
                                n_ret_u = ActionInvariantValidator._effective_returned_item_count(held_raw)
                                if not held_raw or n_ret_u < 1 or len(item_bench) + n_ret_u > 10:
                                    continue
                                held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                                if not held_norm:
                                    continue
                                if any(x in ("thiefsgloves", "thiefsglovesradiant") or x in tactician_item_keys for x in held_norm):
                                    continue
                                ch_u = self.db.champions.get(uk)
                                u_role = ch_u.role if ch_u else ""
                                if self._is_frontline_unit(uk, held_norm) and u_role == "ap":
                                    u_role = "bruiser"
                                u_own_bis: Set[str] = set(comp_and_plan_bis.get(uk, set()))
                                if not u_own_bis and uk in bp_bis_items_d6:
                                    u_own_bis = {
                                        ItemCraftPlanner._base_bis_key(x)
                                        for x in bp_bis_items_d6[uk]
                                        if x
                                    }
                                u_own_bis_comps: Set[str] = set()
                                for ub_k in u_own_bis:
                                    rec_u = ITEM_TO_RECIPE.get(ub_k)
                                    if rec_u:
                                        u_own_bis_comps.update(rec_u)
                                own_bis_held = sum(
                                    1
                                    for x in held_norm
                                    if x not in BASE_COMPONENTS_VI
                                    and (x in u_own_bis or ItemCraftPlanner._base_bis_key(x) in u_own_bis)
                                )
                                for c_ck, (c_rem_done, c_rem_comps, c_star, c_cost) in carry_rem_bis_d6.items():
                                    if c_ck == uk:
                                        continue
                                    is_explicit_holder_c = uk in bp_item_holders_d6.get(c_ck, set())
                                    # (2a) Completed BIS item on holder / non-BIS unit -> owned board carry (any cost!)
                                    hit_completed_c = next(
                                        (
                                            h_ik
                                            for h_ik in held_norm
                                            if h_ik not in BASE_COMPONENTS_VI
                                            and "emblem" not in h_ik
                                            and (h_ik in c_rem_done or ItemCraftPlanner._base_bis_key(h_ik) in c_rem_done)
                                            and h_ik not in u_own_bis
                                            and ItemCraftPlanner._base_bis_key(h_ik) not in u_own_bis
                                            and (
                                                is_explicit_holder_c
                                                or (
                                                    not u_own_bis
                                                    and own_bis_held == 0
                                                    and (
                                                        c_star >= 2
                                                        or c_ck in (sg_mandatory_3stars | star_targets)
                                                        or c_cost >= 3
                                                        or uk not in target_set
                                                    )
                                                )
                                            )
                                        ),
                                        None,
                                    )
                                    if hit_completed_c is not None:
                                        remover_target = ("board", (r0, c0), u)
                                        remover_priority = 81
                                        remover_reason = f"Chuyển {ITEM_VI_NAMES.get(hit_completed_c, hit_completed_c)} (BIS) từ {self._champ_name(uk)} sang {self._champ_name(c_ck)}!"
                                        break
                                    # (2b) Off-role stray loose component (e.g. AD bfsword on tank taric while ashe is unlocked & on board!)
                                    hit_loose_c = next(
                                        (
                                            h_ik
                                            for h_ik in held_norm
                                            if h_ik in BASE_COMPONENTS_VI
                                            and h_ik in c_rem_comps
                                            and h_ik not in u_own_bis_comps
                                            and u_role
                                            and _is_strictly_wrong_role(_COMPONENT_ROLE_MAP.get(h_ik, ""), u_role)
                                        ),
                                        None,
                                    )
                                    if hit_loose_c is not None:
                                        remover_target = ("board", (r0, c0), u)
                                        remover_priority = 81
                                        remover_reason = f"Gỡ mảnh lệch vai trò {BASE_COMPONENTS_VI.get(hit_loose_c, hit_loose_c)} trên {self._champ_name(uk)} sang Carry {self._champ_name(c_ck)}!"
                                        break
                                if remover_target is not None:
                                    break

                    # Pandora's Items + Magnetic Remover combo: strip target_set board unit holding ONLY completed items
                    # that are completely off-BIS AND strictly wrong-role (e.g. Tank holding pure AP/AD Carousel item)
                    # back to item bench so Pandora rerolls them into true BIS!
                    if remover_target is None and eff_pandora:
                        for rc_str, u in board.items():
                            r0, c0 = map(int, rc_str.split(","))
                            uk = normalize_champ_key(u.get("key", ""))
                            if ("board", (r0, c0)) in rem_cd or (uk and ("champ", uk) in rem_cd):
                                continue
                            if u.get("identity_verified", True) is False:
                                continue
                            if not uk or uk not in target_set:
                                continue
                            held_raw = u.get("items") or []
                            if not held_raw or len(item_bench) + len(held_raw) > 10:
                                continue
                            held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                            if not held_norm:
                                continue
                            if any(
                                x in BASE_COMPONENTS_VI
                                or x in ("thiefsgloves", "thiefsglovesradiant")
                                or x in tactician_item_keys
                                for x in held_norm
                            ):
                                continue
                            ch_u = self.db.champions.get(uk)
                            u_role = ch_u.role if ch_u else ""
                            if not u_role:
                                continue
                            if self._is_frontline_unit(uk, held_norm) and u_role == "ap":
                                u_role = "bruiser"
                            bis_for_u = {
                                normalize_item_key(x)
                                for x in ((target_comp.items or {}).get(uk) or [])
                                if normalize_item_key(x)
                            } if target_comp else set()
                            all_wrong = True
                            for h_ik in held_norm:
                                base_h = ItemCraftPlanner._base_bis_key(h_ik)
                                if h_ik in bis_for_u or base_h in bis_for_u:
                                    all_wrong = False
                                    break
                                if "emblem" in h_ik:
                                    if target_comp is None or self.item_planner._matches_comp_emblem(h_ik, comp_tr_toks_d6, comp_tr_low_d6):
                                        all_wrong = False
                                        break
                                else:
                                    h_role = ITEM_ROLE_MAP.get(base_h) or artifact_roles_map.get(h_ik) or ""
                                    if not _is_strictly_wrong_role(h_role, u_role):
                                        all_wrong = False
                                        break
                            if all_wrong:
                                remover_target = ("board", (r0, c0), u)
                                remover_reason = "Tháo đồ lệch BIS & vai trò về khay cho Pandora xoay lại BIS chuẩn"
                                break

                    if remover_target is not None:
                        r_zone, r_loc, u = remover_target
                        held = u.get("items") or []
                        rem_ck = normalize_champ_key(u.get("key", ""))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.USE_MAGNETIC_REMOVER,
                                params={
                                    "slot_idx": phys_slot,
                                    "item_key": ik,
                                    "zone": r_zone,
                                    "loc": r_loc,
                                    "champ_key": rem_ck,
                                },
                                priority=remover_priority,
                                label=f"Nam Châm gỡ {len(held)} đồ từ {self._champ_name(rem_ck)}",
                                reason=remover_reason,
                            )
                        )
                        emitted_remover = True
                elif ik == "reforger" and not emitted_reforger:
                    # Disable USE_REFORGER when both Pandora's Items and Magnetic/Golden Remover are available
                    # (stripping to bench for deterministic per-round Pandora reroll strictly beats 1-shot random Reforger!)
                    if eff_pandora and has_remover_bench:
                        continue
                    bis_all: Set[str] = set()
                    if target_comp:
                        for lst in (target_comp.items or {}).values():
                            for x in lst:
                                nx = normalize_item_key(x)
                                if nx:
                                    bis_all.add(nx)
                                    bis_all.add(ItemCraftPlanner._base_bis_key(nx))
                    for rc_str, u in board.items():
                        r0, c0 = map(int, rc_str.split(","))
                        uk = normalize_champ_key(u.get("key", ""))
                        if not uk or uk == "unknown":
                            continue
                        if ("board", (r0, c0)) in rem_cd or ("champ", uk) in rem_cd:
                            continue
                        if u.get("identity_verified", True) is False:
                            continue
                        ch_u = self.db.champions.get(uk)
                        u_role = ch_u.role if ch_u else ""
                        if not u_role:
                            continue
                        raw_held_ref = u.get("items") or []
                        held = [normalize_item_key(x) for x in raw_held_ref if normalize_item_key(x)]
                        if self._is_frontline_unit(uk, held) and u_role == "ap":
                            u_role = "bruiser"
                        if not held or not bis_all or len(item_bench) + len(held) > 10:
                            continue
                        # Never burn Reforger on components, TG, Tactician, Radiant, Ornn Artifacts, CANT_REFORGE_ITEMS or special items!
                        if any(is_non_equippable_special_item(str(rx)) for rx in raw_held_ref):
                            continue
                        if any(
                            x in BASE_COMPONENTS_VI
                            or x in ("thiefsgloves", "thiefsglovesradiant")
                            or x in tactician_item_keys
                            or x in CANT_REFORGE_ITEMS
                            or is_non_equippable_special_item(x)
                            or "radiant" in x
                            or x in artifact_roles_map
                            for x in held
                        ):
                            continue
                        # Never Reforge if any held item (or its base BIS key) is in comp BIS
                        if any(x in bis_all or ItemCraftPlanner._base_bis_key(x) in bis_all for x in held):
                            continue
                        # Require EVERY held item to be either a dead off-comp Emblem OR strictly wrong role for this unit
                        all_bad_for_unit = True
                        for h_ik in held:
                            if "emblem" in h_ik:
                                if target_comp is None or self.item_planner._matches_comp_emblem(
                                    h_ik, comp_tr_toks_d6, comp_tr_low_d6
                                ):
                                    all_bad_for_unit = False
                                    break
                            else:
                                base_h = ItemCraftPlanner._base_bis_key(h_ik)
                                h_role = ITEM_ROLE_MAP.get(base_h) or ""
                                if not _is_strictly_wrong_role(h_role, u_role):
                                    all_bad_for_unit = False
                                    break
                        if all_bad_for_unit:
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.USE_REFORGER,
                                    params={"slot_idx": phys_slot, "zone": "board", "loc": (r0, c0), "champ_key": uk},
                                    priority=68,
                                    label=f"Búa Rèn đổi đồ trên {self._champ_name(uk)}",
                                    reason="Trang bị hiện tại sai vai trò / Ấn chết không khớp đội hình",
                                )
                            )
                            emitted_reforger = True
                            break

            # D6b) Masterwork Upgrade: upgrade a craftable completed item on Main Carry (or Main Tank) to Radiant!
            if len(item_bench) <= 9 and board:
                mw_slot = next(
                    (
                        int(it.get("slot", i))
                        for i, it in enumerate(item_bench)
                        if normalize_item_key(it.get("key", "")) == "masterworkupgrade"
                    ),
                    None,
                )
                if mw_slot is not None:
                    mw_pick = _pick_board_consumable_target(require_craftable_item=True)
                    if mw_pick is not None:
                        mw_rc, mw_ck = mw_pick
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.OPEN_ANVIL,
                                params={
                                    "slot_idx": mw_slot,
                                    "item_key": "masterworkupgrade",
                                    "zone": "board",
                                    "loc": mw_rc,
                                    "champ_key": mw_ck,
                                },
                                priority=85,
                                label=f"Nâng Cấp Tuyệt Phẩm → {self._champ_name(mw_ck)}",
                                reason="Nâng cấp trang bị hoàn chỉnh trên Carry/Tank chính lên Ánh Sáng",
                            )
                        )

            # D7) Craft BIS Pairs & Equip Completed Items (C2 physical slots + H5 loose-component collision guard + Pandora/role discipline + Tier S Unlock/Holder rules)
            owned_board_champs = [u.get("key", "") for u in board.values()]
            try:
                craft_advice = self.item_planner.get_item_craft_advice(
                    item_bench,
                    target_comp,
                    owned_board_champs,
                    state.equipped_counts,
                    pandora_items=eff_pandora,
                    hp=hp,
                    stage=stage,
                    board_units=board,
                    thief_gloves_priority=bool(getattr(directives, "thief_gloves_priority", False)),
                    slam_all_items=bool(directives.slam_all_items),
                    comp_item_plan=comp_item_plan,
                    step_guide=step_guide,
                    directives=directives,
                )
            except TypeError:
                try:
                    craft_advice = self.item_planner.get_item_craft_advice(
                        item_bench,
                        target_comp,
                        owned_board_champs,
                        state.equipped_counts,
                        pandora_items=eff_pandora,
                        hp=hp,
                        stage=stage,
                        board_units=board,
                        thief_gloves_priority=bool(getattr(directives, "thief_gloves_priority", False)),
                        slam_all_items=bool(directives.slam_all_items),
                        comp_item_plan=comp_item_plan,
                        step_guide=step_guide,
                    )
                except TypeError:
                    try:
                        craft_advice = self.item_planner.get_item_craft_advice(
                            item_bench,
                            target_comp,
                            owned_board_champs,
                            state.equipped_counts,
                            pandora_items=eff_pandora,
                            hp=hp,
                            stage=stage,
                            board_units=board,
                            thief_gloves_priority=bool(getattr(directives, "thief_gloves_priority", False)),
                            slam_all_items=bool(directives.slam_all_items),
                            comp_item_plan=comp_item_plan,
                        )
                    except TypeError:
                        try:
                            craft_advice = self.item_planner.get_item_craft_advice(
                                item_bench,
                                target_comp,
                                owned_board_champs,
                                state.equipped_counts,
                                pandora_items=eff_pandora,
                                hp=hp,
                                stage=stage,
                                board_units=board,
                                thief_gloves_priority=bool(getattr(directives, "thief_gloves_priority", False)),
                                slam_all_items=bool(directives.slam_all_items),
                            )
                        except TypeError:
                            craft_advice = self.item_planner.get_item_craft_advice(
                                item_bench,
                                target_comp,
                                owned_board_champs,
                                state.equipped_counts,
                                pandora_items=eff_pandora,
                                hp=hp,
                                stage=stage,
                            )
            for adv in craft_advice:
                adv_tag = str(adv.get("tag") or "")
                is_unlock_item = (adv_tag == "MỞ KHÓA") or (strip_accents(adv_tag).upper() == "MO KHOA")
                if (adv_tag in ("PANDORA", "GIỮ MẢNH") and not is_unlock_item) or not adv.get("item_key"):
                    continue
                if not is_unlock_item:
                    if eff_pandora and adv_tag == "GIỮ MÁU" and hp > PANDORA_PANIC_HP:
                        continue
                    if eff_pandora and adv_tag == "LẮP ĐỒ" and hp > PANDORA_PANIC_HP and not adv.get("pandora_approved"):
                        continue

                adv_ck_norm = normalize_champ_key(str(adv.get("champ_key") or ""))
                eff_adv_ck = adv_ck_norm
                is_temp_hold = adv_tag in ("GIỮ ĐỒ", "TẠM GIỮ")
                is_explicit_step_holder = False
                if is_temp_hold and step_guide is not None and sg_is_early_holder_phase and not sg_is_retire_phase:
                    if adv_ck_norm and adv_ck_norm in sg_item_holders and adv_ck_norm not in sg_retire_units:
                        is_explicit_step_holder = True
                    elif adv_ck_norm and adv_ck_norm in sg_holder_map:
                        board_ck_now = {normalize_champ_key(u.get("key", "")) for u in board.values()}
                        if adv_ck_norm not in board_ck_now:
                            mapped_h = next(
                                (h for h in sg_holder_map[adv_ck_norm] if h in board_ck_now and h not in sg_retire_units),
                                "",
                            )
                            if mapped_h:
                                eff_adv_ck = mapped_h
                                is_explicit_step_holder = True
                # Finding #1: NEVER equip "GIỮ ĐỒ" / "TẠM GIỮ" onto a unit already in sg_retire_units!
                if is_temp_hold and eff_adv_ck and eff_adv_ck in sg_retire_units:
                    eff_adv_ck = ""
                    is_explicit_step_holder = False
                temp_hold_exclude = (sg_retire_units if (is_temp_hold and sg_retire_units) else None)

                if is_unlock_item:
                    # Set 19 Unlock mission item (Ashe 2-item Beach Pop / Kobuko Ziggs 2★ 1-item):
                    # equip directly onto the specified unit (even a single loose component, bypassing strict_bis_only!).
                    allow_fb = not bool(eff_adv_ck)
                    non_target_fb_only = False
                    max_fb_star = 3
                elif is_temp_hold:
                    if is_explicit_step_holder:
                        holder_on_board = any(
                            normalize_champ_key(bu.get("key", "")) == eff_adv_ck
                            and bu.get("identity_verified", True) is not False
                            and int(bu.get("star", 1)) <= 2
                            for bu in board.values()
                        )
                        if holder_on_board:
                            # Explicitly designated Stage 2/3 item holder from step_guide.item_holder_map: allow 2★ slam!
                            allow_fb = False
                            non_target_fb_only = False
                            max_fb_star = 2
                        else:
                            allow_fb = True
                            non_target_fb_only = True
                            max_fb_star = 2 if (has_remover_bench and hp <= 55) else 1
                    else:
                        # NEVER permanently slam unowned carry BIS onto a core comp unit / Tank!
                        # Only allow temporary holding on non-target 1★ fodder (or non-target <=2★ when Magnetic Remover is ready & HP <= 55).
                        allow_fb = True
                        non_target_fb_only = True
                        max_fb_star = 2 if (has_remover_bench and hp <= 55) else 1
                elif adv_tag == "GHÉP BIS":
                    # Never blanket-bypass exact recipient on "GHÉP BIS" at Stage 4+ — only fallback on <=25 HP panic!
                    allow_fb = (hp <= 25)
                    non_target_fb_only = False
                    max_fb_star = 3
                elif eff_pandora:
                    allow_fb = (adv_tag == "LẮP ĐỒ") or (hp <= PANDORA_PANIC_HP) or bool(directives.slam_all_items)
                    non_target_fb_only = False
                    max_fb_star = 3
                else:
                    allow_fb = (adv_tag == "LẮP ĐỒ") or (hp <= 25) or bool(directives.slam_all_items)
                    non_target_fb_only = False
                    max_fb_star = 3

                adv_ik_norm = normalize_item_key(str(adv.get("item_key") or ""))
                adv_unlock_id = str(adv.get("unlock_mission") or "").strip().lower()
                adv_min_star = int(adv.get("min_star") or 0)
                if is_unlock_item and adv_min_star < 2 and ("ziggs2" in adv_unlock_id or "kobuko" in adv_unlock_id):
                    adv_min_star = 2
                allow_unique_unlock_unv = bool(is_unlock_item and eff_adv_ck and adv_min_star >= 2)
                prefer_non_carry_adv = bool(adv.get("prefer_non_carry")) or (adv_ik_norm in TACTICIAN_ITEMS)
                allow_emerg_bruiser_adv = (hp <= 25 or stage_num >= 5)
                bypass_role_adv = (
                    is_unlock_item
                    or (adv_tag == "HẠ ĐO VÁN +2XP")
                    or (bool(directives.slam_all_items) and adv_ik_norm in BASE_COMPONENTS_VI)
                )
                comps = adv.get("components") or []
                if len(comps) == 2:
                    c1, c2 = normalize_item_key(comps[0]), normalize_item_key(comps[1])
                    target_rc = self._find_best_unit_for_item(
                        board,
                        eff_adv_ck,
                        target_set,
                        allowed_loose={c1, c2},
                        forbid_unrelated_loose=True,
                        allow_fallback=allow_fb,
                        item_key=adv.get("item_key", ""),
                        non_target_holder_only=non_target_fb_only,
                        max_fallback_star=max_fb_star,
                        target_comp=target_comp,
                        prefer_non_carry=prefer_non_carry_adv,
                        item_cooldown_locs=item_cooldown_locs,
                        comp_item_plan=comp_item_plan,
                        allow_emergency_bruiser_on_tank=allow_emerg_bruiser_adv,
                        bypass_role_guard=bypass_role_adv,
                        min_star=adv_min_star,
                        allow_unique_unverified=allow_unique_unlock_unv,
                        exclude_champs=temp_hold_exclude,
                    )
                    if target_rc is None:
                        continue
                    target_u = board.get(f"{target_rc[0]},{target_rc[1]}") or {}
                    if is_temp_hold and normalize_champ_key(target_u.get("key", "")) in sg_retire_units:
                        continue
                    if adv_min_star > 0 and int(target_u.get("star", 1)) < adv_min_star:
                        continue
                    u_key = target_u.get("key", eff_adv_ck or adv.get("champ_key", ""))
                    held_norm = [normalize_item_key(x) for x in (target_u.get("items") or []) if normalize_item_key(x)]
                    loose_held = [x for x in held_norm if x in BASE_COMPONENTS_VI]

                    # H5: If unit already holds c1 or c2, emit single EQUIP_ITEM for partner instead of dragging both!
                    if c1 in loose_held or c2 in loose_held:
                        partner = c2 if c1 in loose_held else c1
                        p_slot = next(
                            (int(it.get("slot", i)) for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == partner),
                            None,
                        )
                        if p_slot is not None:
                            eq_p_prio = 86 if is_unlock_item else (78 if adv_tag == "GHÉP BIS" else 73)
                            eq_p_params: Dict[str, Any] = {
                                "slot_idx": p_slot,
                                "zone": "board",
                                "loc": target_rc,
                                "item_key": partner,
                                "item_name": ITEM_VI_NAMES.get(partner, partner),
                                "champ_key": u_key,
                            }
                            if is_unlock_item:
                                eq_p_params["unlock_mission"] = adv_unlock_id or "mo_khoa"
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.EQUIP_ITEM,
                                    params=eq_p_params,
                                    priority=eq_p_prio,
                                    label=f"Hoàn thiện {adv['item_name']} → {self._champ_name(u_key)}",
                                    reason=(
                                        f"[MỞ KHÓA] Hoàn thiện trang bị nhiệm vụ trên {self._champ_name(u_key)}"
                                        if is_unlock_item
                                        else f"Tướng đã cầm sẵn mảnh ghép — chỉ kéo ô #{p_slot + 1}"
                                    ),
                                )
                            )
                            break
                        continue

                    # H5: Skip unit holding an unrelated loose base component
                    if loose_held:
                        continue

                    idx1 = next((i for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == c1), None)
                    idx2 = next(
                        (i for i, it in enumerate(item_bench) if i != idx1 and normalize_item_key(it.get("key", "")) == c2),
                        None,
                    )
                    if idx1 is not None and idx2 is not None:
                        s1 = int(item_bench[idx1].get("slot", idx1))
                        s2 = int(item_bench[idx2].get("slot", idx2))
                        if s1 != s2:
                            cr_prio = 86 if is_unlock_item else (77 if adv_tag == "GHÉP BIS" else 72)
                            cr_params: Dict[str, Any] = {
                                "slot_a": s1,
                                "slot_b": s2,
                                "zone": "board",
                                "loc": target_rc,
                                "item_key": adv["item_key"],
                                "item_name": adv["item_name"],
                                "champ_key": u_key,
                            }
                            if is_unlock_item:
                                cr_params["unlock_mission"] = adv_unlock_id or "mo_khoa"
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.CRAFT_BIS_PAIR,
                                    params=cr_params,
                                    priority=cr_prio,
                                    label=f"Ghép {adv['item_name']} → {self._champ_name(u_key)}",
                                    reason=f"[{adv_tag or 'BIS'}] Kéo ô #{max(s1, s2) + 1} rồi #{min(s1, s2) + 1}",
                                )
                            )
                            break
                else:
                    is_loose_unlock = is_unlock_item and adv_ik_norm in BASE_COMPONENTS_VI
                    target_rc = self._find_best_unit_for_item(
                        board,
                        eff_adv_ck,
                        target_set,
                        forbid_unrelated_loose=is_loose_unlock,
                        allow_fallback=allow_fb,
                        item_key=adv.get("item_key", ""),
                        non_target_holder_only=non_target_fb_only,
                        max_fallback_star=max_fb_star,
                        target_comp=target_comp,
                        prefer_non_carry=prefer_non_carry_adv,
                        item_cooldown_locs=item_cooldown_locs,
                        comp_item_plan=comp_item_plan,
                        allow_emergency_bruiser_on_tank=allow_emerg_bruiser_adv,
                        bypass_role_guard=bypass_role_adv,
                        min_star=adv_min_star,
                        allow_unique_unverified=allow_unique_unlock_unv,
                        exclude_champs=temp_hold_exclude,
                    )
                    if target_rc is None and is_loose_unlock:
                        target_rc = self._find_best_unit_for_item(
                            board,
                            eff_adv_ck,
                            target_set,
                            forbid_unrelated_loose=False,
                            allow_fallback=allow_fb,
                            item_key=adv.get("item_key", ""),
                            non_target_holder_only=non_target_fb_only,
                            max_fallback_star=max_fb_star,
                            target_comp=target_comp,
                            prefer_non_carry=prefer_non_carry_adv,
                            item_cooldown_locs=item_cooldown_locs,
                            comp_item_plan=comp_item_plan,
                            allow_emergency_bruiser_on_tank=allow_emerg_bruiser_adv,
                            bypass_role_guard=bypass_role_adv,
                            min_star=adv_min_star,
                            allow_unique_unverified=allow_unique_unlock_unv,
                            exclude_champs=temp_hold_exclude,
                        )
                    if target_rc is None:
                        continue
                    target_u_eq = board.get(f"{target_rc[0]},{target_rc[1]}") or {}
                    if is_temp_hold and normalize_champ_key(target_u_eq.get("key", "")) in sg_retire_units:
                        continue
                    if adv_min_star > 0 and int(target_u_eq.get("star", 1)) < adv_min_star:
                        continue
                    s_idx = next(
                        (
                            int(it.get("slot", i))
                            for i, it in enumerate(item_bench)
                            if normalize_item_key(it.get("key", "")) == adv_ik_norm
                        ),
                        None,
                    )
                    if s_idx is not None:
                        u_key = target_u_eq.get("key", eff_adv_ck or adv.get("champ_key", ""))
                        eq_prio = 86 if is_unlock_item else (78 if adv.get("priority", 74) >= 90 else 74)
                        eq_item_name = str(adv.get("item_name") or ITEM_VI_NAMES.get(adv_ik_norm) or BASE_COMPONENTS_VI.get(adv_ik_norm) or adv_ik_norm)
                        eq_params: Dict[str, Any] = {
                            "slot_idx": s_idx,
                            "zone": "board",
                            "loc": target_rc,
                            "item_key": adv_ik_norm or adv["item_key"],
                            "item_name": eq_item_name,
                            "champ_key": u_key,
                        }
                        if is_unlock_item:
                            eq_params["unlock_mission"] = adv_unlock_id or "mo_khoa"
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.EQUIP_ITEM,
                                params=eq_params,
                                priority=eq_prio,
                                label=f"Lắp {eq_item_name} → {self._champ_name(u_key)}",
                                reason=(
                                    f"[MỞ KHÓA] Đeo đồ mở khóa Mùa 19 lên {self._champ_name(u_key)}"
                                    if is_unlock_item
                                    else f"[{adv_tag or 'BIS'}] Lắp trang bị hoàn chỉnh ngay"
                                ),
                            )
                        )
                        break

            # D8) Cycle-Aware Zero-PingPong Positioning Swap / Mirror Board (honors No Scout No Pivot, <=2s guard, per-round cap, verified hexes & champ cooldowns)
            is_its_me_baby = bool(getattr(directives, "its_me_baby", False))
            timer_too_low_to_swap = (round_timer_s is not None and round_timer_s <= 2)
            if (
                llm.get("mirror_side")
                and round_mirrors_done < 1
                and len(unit_occupied_rc) >= 2
                and not directives.lock_board_units
                and not timer_too_low_to_swap
            ):
                asym = [
                    rc for rc in sorted(unit_occupied_rc)
                    if rc[1] != 3
                    and rc not in dummy_hexes_rc
                    and (rc[0], 6 - rc[1]) not in dummy_hexes_rc
                    and not (is_its_me_baby and rc == (3, 6))
                ]
                if asym:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.MIRROR_BOARD,
                            params={"occupied_hexes": asym},
                            priority=71,
                            label=f"Lật cánh toàn bộ sân ({len(asym)} tướng)",
                            reason="Né Carry/khống chế cánh đối thủ",
                        )
                    )
            elif board and round_swaps_done < 3 and not directives.lock_board_units and not timer_too_low_to_swap:
                cd_pairs: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set(swap_cooldown_pairs or set()) | set(
                    swap_cooldowns or set()
                )
                cd_champs = {normalize_champ_key(c) for c in (swap_cooldown_champs or set()) if c}
                if self.pos_engine is not None:
                    try:
                        pos_plan = self.pos_engine.solve_board(
                            board_for_pos,
                            target_comp=pos_comp_eff,
                            directives=directives,
                            live_players=live_players,
                            visual_enemy_side=enemy_side,
                            mirror_side=mirror_side,
                            anti_aoe_spread=True,
                            stability_weight=1.8,
                        )
                        blocked_rcs: Set[Tuple[int, int]] = set(dummy_hexes_rc)
                        for rc_b_str, u_b in board.items():
                            rc_b = tuple(map(int, rc_b_str.split(",")))
                            uk_b = normalize_champ_key(u_b.get("key", ""))
                            if u_b.get("identity_verified", True) is False or (uk_b and uk_b in cd_champs):
                                blocked_rcs.add(rc_b)
                        eff_cd_pairs: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set(cd_pairs)
                        if blocked_rcs:
                            plan_rcs = set((pos_plan.assignments or {}).keys()) | set(occupied_rc)
                            for b_rc in blocked_rcs:
                                for t_rc in plan_rcs:
                                    if t_rc != b_rc:
                                        eff_cd_pairs.add((b_rc, t_rc))
                        swap_spec = self.pos_engine.plan_next_swap(
                            board_for_pos,
                            pos_plan,
                            swap_cooldown_pairs=eff_cd_pairs,
                            min_gain_threshold=10.0,
                        )
                    except Exception:
                        pos_plan = None
                        swap_spec = None
                    emitted_d8_swap = False
                    if swap_spec is not None:
                        src_rc = (int(swap_spec["src_rc"][0]), int(swap_spec["src_rc"][1]))
                        dst_rc = (int(swap_spec["dst_rc"][0]), int(swap_spec["dst_rc"][1]))
                        src_u = board.get(f"{src_rc[0]},{src_rc[1]}") or {}
                        dst_u = board.get(f"{dst_rc[0]},{dst_rc[1]}")
                        src_key = normalize_champ_key(str(swap_spec.get("src_key") or src_u.get("key", "")))
                        dst_key = normalize_champ_key(str(swap_spec.get("dst_key") or (dst_u.get("key", "") if dst_u else "")))
                        is_viol = bool(swap_spec.get("is_violation", False))
                        active_pos_rules = list(getattr(pos_plan, "active_rules", ()) or ()) if pos_plan is not None else []
                        src_items_d8 = src_u.get("items") or []
                        dst_items_d8 = (dst_u.get("items") or []) if dst_u is not None else []
                        src_is_front = self._is_frontline_unit(src_key, src_items_d8)
                        allow_swap_spec = True

                        # Hard anti-loop / unverified / cooldown / dummy-hex / row-sanity guards
                        if src_rc in dummy_hexes_rc or dst_rc in dummy_hexes_rc:
                            allow_swap_spec = False
                        elif not src_key or src_key == "unknown" or src_key in cd_champs or (dst_key and dst_key in cd_champs):
                            allow_swap_spec = False
                        elif src_u.get("identity_verified", True) is False:
                            allow_swap_spec = False
                        elif dst_u is not None and (
                            dst_u.get("identity_verified", True) is False
                            or not dst_key
                            or dst_key == "unknown"
                        ):
                            allow_swap_spec = False
                        elif not self._is_row_compatible(src_key, dst_rc[0], src_items_d8):
                            allow_swap_spec = False
                        elif dst_u is not None and dst_key and not self._is_row_compatible(dst_key, src_rc[0], dst_items_d8):
                            allow_swap_spec = False
                        elif not is_viol and not active_pos_rules:
                            # Guard non-Double-Trouble lower-star duplicate from displacing/shuffling when stronger copy already holds frontline
                            if not directives.double_trouble:
                                src_rank_d8 = (int(src_u.get("star", 1)), len(src_items_d8))
                                has_better_dup = any(
                                    k_o != f"{src_rc[0]},{src_rc[1]}"
                                    and normalize_champ_key(u_o.get("key", "")) == src_key
                                    and (int(u_o.get("star", 1)), len(u_o.get("items") or [])) > src_rank_d8
                                    for k_o, u_o in board.items()
                                )
                                if has_better_dup:
                                    allow_swap_spec = False
                            # Guard pointless same-row horizontal flip/shuffle when no items, augments, threats, or explicit target preference apply
                            if allow_swap_spec and src_rc[0] == dst_rc[0] and enemy_side == "center" and not live_players and not mirror_side:
                                comp_pos_map = (getattr(pos_comp_eff, "positioning", None) or {}) if pos_comp_eff is not None else {}
                                comp_w_map = (getattr(pos_comp_eff, "positioning_weights", None) or {}) if pos_comp_eff is not None else {}
                                dst_explicit_for_src = (
                                    dst_rc in (comp_pos_map.get(src_key) or [])
                                    or dst_rc in (comp_w_map.get(src_key) or {})
                                )
                                if (
                                    dst_u is None
                                    and len(board) == 1
                                    and not src_items_d8
                                    and src_rc in ((3, 0), (3, 6))
                                    and dst_rc in ((3, 0), (3, 6))
                                    and not dst_explicit_for_src
                                ):
                                    allow_swap_spec = False
                                elif (
                                    dst_u is not None
                                    and src_rc[0] == 0
                                    and src_is_front
                                    and self._is_frontline_unit(dst_key, dst_items_d8)
                                    and len(src_items_d8) == 0
                                    and len(dst_items_d8) == 0
                                    and dst_key not in comp_pos_map
                                    and dst_key not in comp_w_map
                                ):
                                    allow_swap_spec = False

                        if allow_swap_spec:
                            gain_v = float(swap_spec.get("gain") or 0.0)
                            swap_rsn = str(
                                swap_spec.get("reason")
                                or ("Sửa sai hàng vị trí" if is_viol else "Tối ưu đội hình MetaTFT")
                            )
                            if not is_viol and 0.0 < gain_v < 1000.0 and "+" not in swap_rsn:
                                swap_rsn = f"{swap_rsn} (+{gain_v:.0f}đ)"
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.SWAP_BOARD_UNITS,
                                    params={
                                        "src_row": src_rc[0],
                                        "src_col": src_rc[1],
                                        "dst_row": dst_rc[0],
                                        "dst_col": dst_rc[1],
                                        "champ_key": src_key,
                                    },
                                    priority=75 if is_viol else 70,
                                    label=f"Xếp {self._champ_name(src_key)} ({src_rc[0]},{src_rc[1]}) → ({dst_rc[0]},{dst_rc[1]})",
                                    reason=swap_rsn,
                                )
                            )
                            emitted_d8_swap = True

                    # Finding #11: Empty-hex row-violation rescue fallback!
                    # If plan_next_swap proposed a violation swap whose dst_u was rejected (row-incompatible /
                    # unverified / on cooldown) OR returned None because a teammate at the desired hex is on
                    # swap cooldown, rescue any verified non-cooled-down row-illegal unit to the nearest empty legal hex!
                    if not emitted_d8_swap:
                        rescue_cands: List[Tuple[Tuple[int, int, int, int], Tuple[int, int], Tuple[int, int], str]] = []
                        for rc_r_str, u_r in board.items():
                            if u_r.get("identity_verified", True) is False:
                                continue
                            uk_r = normalize_champ_key(u_r.get("key", ""))
                            if not uk_r or uk_r == "unknown" or uk_r in cd_champs:
                                continue
                            cur_rc_r = tuple(map(int, rc_r_str.split(",")))
                            if cur_rc_r in dummy_hexes_rc or (is_its_me_baby and cur_rc_r == (3, 6)):
                                continue
                            u_items_r = u_r.get("items") or []
                            u_front_r = self._is_frontline_unit(uk_r, u_items_r)
                            is_illegal_row = (
                                (not self._is_row_compatible(uk_r, cur_rc_r[0], u_items_r))
                                or (u_front_r and cur_rc_r[0] >= 3)
                                or ((not u_front_r) and cur_rc_r[0] <= 0)
                            )
                            if not is_illegal_row:
                                continue
                            legal_rows_r = (0, 1) if u_front_r else (3, 2)
                            empty_legal_r = [
                                (r_e, c_e)
                                for r_e in legal_rows_r
                                for c_e in range(7)
                                if (r_e, c_e) in empty_hexes
                                and self._is_row_compatible(uk_r, r_e, u_items_r)
                                and (cur_rc_r, (r_e, c_e)) not in cd_pairs
                                and ((r_e, c_e), cur_rc_r) not in cd_pairs
                            ]
                            if not empty_legal_r:
                                continue
                            pref_row_r = 0 if u_front_r else 3
                            was_rej_viol = (
                                swap_spec is not None
                                and bool(swap_spec.get("is_violation", False))
                                and (int(swap_spec["src_rc"][0]), int(swap_spec["src_rc"][1])) == cur_rc_r
                            )
                            ref_col_r = int(swap_spec["dst_rc"][1]) if was_rej_viol else cur_rc_r[1]
                            empty_legal_r.sort(
                                key=lambda rc_e: (
                                    0 if rc_e[0] == pref_row_r else 1,
                                    abs(rc_e[1] - ref_col_r),
                                    abs(rc_e[1] - cur_rc_r[1]),
                                    abs(rc_e[0] - cur_rc_r[0]),
                                )
                            )
                            rescue_cands.append((
                                (1 if was_rej_viol else 0, len(u_items_r), int(u_r.get("star", 1)), self._champ_cost(uk_r)),
                                cur_rc_r,
                                empty_legal_r[0],
                                uk_r,
                            ))
                        if rescue_cands:
                            rescue_cands.sort(key=lambda x: x[0], reverse=True)
                            _, r_src, r_dst, r_key = rescue_cands[0]
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.SWAP_BOARD_UNITS,
                                    params={
                                        "src_row": r_src[0],
                                        "src_col": r_src[1],
                                        "dst_row": r_dst[0],
                                        "dst_col": r_dst[1],
                                        "champ_key": r_key,
                                    },
                                    priority=75,
                                    label=f"Xếp {self._champ_name(r_key)} ({r_src[0]},{r_src[1]}) → ({r_dst[0]},{r_dst[1]})",
                                    reason="Sửa tướng sai hàng sang ô trống hợp lệ gần nhất",
                                )
                            )
                            emitted_d8_swap = True
                else:
                    swap_cands: List[Tuple[Tuple[int, int, int, int, int, int], Tuple[int, int], Tuple[int, int], str, bool]] = []
                    for rc_str, u in board.items():
                        if u.get("identity_verified", True) is False:
                            continue
                        uk = normalize_champ_key(u.get("key", ""))
                        if not uk or uk == "unknown" or uk in cd_champs:
                            continue
                        cur_rc = tuple(map(int, rc_str.split(",")))
                        if cur_rc in dummy_hexes_rc:
                            continue
                        u_items_d8 = u.get("items") or []
                        u_is_front = self._is_frontline_unit(uk, u_items_d8)
                        is_wrong_row = (u_is_front and cur_rc[0] >= 2) or (not u_is_front and cur_rc[0] <= 1)

                        want_rc = champ_to_desired_hex.get(uk)
                        if want_rc is not None and want_rc in dummy_hexes_rc:
                            want_rc = None
                        if want_rc is not None:
                            if (u_is_front and want_rc[0] >= 2) or (not u_is_front and want_rc[0] == 0):
                                continue
                            if want_rc == cur_rc:
                                continue
                            if directives.double_trouble:
                                dst_dup_chk = board.get(f"{want_rc[0]},{want_rc[1]}")
                                if dst_dup_chk is not None and normalize_champ_key(dst_dup_chk.get("key", "")) == uk:
                                    cur_r_chk = (int(u.get("star", 1)), len(u_items_d8))
                                    dst_r_chk = (int(dst_dup_chk.get("star", 1)), len(dst_dup_chk.get("items") or []))
                                    if dst_r_chk >= cur_r_chk:
                                        want_rc = None

                        if want_rc is None:
                            # Fix wrong-row units even when non-target or 2nd Double Trouble copy (`want_rc is None`)!
                            if not is_wrong_row:
                                continue
                            valid_rows = (0, 1) if u_is_front else (3, 2)
                            empty_cands = [
                                (r, c)
                                for r in valid_rows
                                for c in range(7)
                                if (r, c) in empty_hexes
                                and (cur_rc, (r, c)) not in cd_pairs
                                and ((r, c), cur_rc) not in cd_pairs
                            ]
                            if not empty_cands:
                                continue
                            pref_row = 0 if u_is_front else 3
                            empty_cands.sort(key=lambda rc: (0 if rc[0] == pref_row else 1, abs(rc[1] - cur_rc[1]), abs(rc[0] - cur_rc[0])))
                            want_rc = empty_cands[0]

                        if want_rc == cur_rc or want_rc in dummy_hexes_rc or (cur_rc, want_rc) in cd_pairs or (want_rc, cur_rc) in cd_pairs:
                            continue
                        is_corner_carry_move = (not u_is_front) and (want_rc in ((3, 0), (3, 6)))
                        dst_u = board.get(f"{want_rc[0]},{want_rc[1]}")
                        if dst_u is not None:
                            dst_uk = normalize_champ_key(dst_u.get("key", ""))
                            dst_items_d8 = dst_u.get("items") or []
                            if dst_uk == uk:
                                cur_rank = (int(u.get("star", 1)), len(u_items_d8))
                                dst_rank = (int(dst_u.get("star", 1)), len(dst_items_d8))
                                if dst_rank >= cur_rank:
                                    continue
                            else:
                                # NEVER swap onto an occupied unverified or unknown hex!
                                if dst_u.get("identity_verified", True) is False or not dst_uk or dst_uk == "unknown":
                                    continue
                                # Don't kick another unit out of its own desired hex
                                if dst_uk and champ_to_desired_hex.get(dst_uk) == want_rc:
                                    continue
                                # Protect corner carry with more items from being displaced by a 0-item unit!
                                if want_rc in ((3, 0), (3, 6)) and len(dst_items_d8) > len(u_items_d8) and len(u_items_d8) == 0:
                                    continue
                                # Allow horizontal Row 0 swap to place an itemized Main Tank into center front (0, 2..4)!
                                is_main_tank_center_move = (
                                    u_is_front
                                    and cur_rc[0] == 0
                                    and want_rc[0] == 0
                                    and want_rc[1] in (2, 3, 4)
                                    and cur_rc[1] not in (2, 3, 4)
                                    and len(u_items_d8) >= 1
                                    and len(u_items_d8) > len(dst_items_d8)
                                )
                                # Skip pointless horizontal musical-chairs shuffling on the same row
                                if cur_rc[0] == want_rc[0] and not is_corner_carry_move and not is_main_tank_center_move:
                                    dst_row_ok = bool(dst_uk and dst_uk != "unknown") and (
                                        self._is_frontline_unit(dst_uk, dst_items_d8) == (cur_rc[0] <= 1)
                                    )
                                    if dst_row_ok:
                                        continue
                        rank_key = (
                            1 if is_wrong_row else 0,
                            1 if is_corner_carry_move else 0,
                            len(u_items_d8),
                            int(u.get("star", 1)),
                            self._champ_cost(uk),
                            1 if dst_u is None else 0,
                        )
                        swap_cands.append((rank_key, cur_rc, want_rc, uk, is_wrong_row))

                    if swap_cands:
                        swap_cands.sort(key=lambda item: item[0], reverse=True)
                        _, cur_rc, want_rc, uk, is_wrong_row = swap_cands[0]
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.SWAP_BOARD_UNITS,
                                params={
                                    "src_row": cur_rc[0],
                                    "src_col": cur_rc[1],
                                    "dst_row": want_rc[0],
                                    "dst_col": want_rc[1],
                                    "champ_key": uk,
                                },
                                priority=75 if is_wrong_row else 70,
                                label=f"Xếp {self._champ_name(uk)} ({cur_rc[0]},{cur_rc[1]}) → ({want_rc[0]},{want_rc[1]})",
                                reason="Sửa hàng trước/sau bị lệch" if is_wrong_row else "Khớp vị trí chuẩn MetaTFT",
                            )
                        )

            # D9) Inspect Untracked Board Units
            if uninspected_hexes:
                for rc in uninspected_hexes:
                    if (int(rc[0]), int(rc[1])) in dummy_hexes_rc:
                        continue
                    if f"{rc[0]},{rc[1]}" not in board:
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.INSPECT_UNIT,
                                params={"zone": "board", "loc": rc},
                                priority=60,
                                label=f"Soi thông tin ô ({rc[0]},{rc[1]})",
                                reason="Đọc tên, sao và trang bị tướng chưa rõ",
                            )
                        )
                        break

        # D9b) Bug #2B: Inspect Unidentified ('unknown') Bench Units in planning or combat (orb / carousel drops)
        if active_phase in ("planning", "combat") and bench:
            raw_uninsp_bench = state_dict.get("uninspectable_bench_slots") or []
            skip_bench_inspect: Set[int] = set()
            for _ub in list(raw_uninsp_bench) + list(uninspectable_bench_slots or ()):
                try:
                    skip_bench_inspect.add(int(_ub))
                except (TypeError, ValueError):
                    pass
            for b_str_ins, u_ins in sorted(bench.items(), key=lambda kv: int(kv[0])):
                try:
                    b_idx_ins = int(b_str_ins)
                except (TypeError, ValueError):
                    continue
                if not (0 <= b_idx_ins <= 8) or b_idx_ins in skip_bench_inspect:
                    continue
                uk_ins = normalize_champ_key(str(u_ins.get("key") or ""))
                if not uk_ins or uk_ins == "unknown":
                    ins_prio = 88 if (len(bench) >= 7 or bench_full_hint) else 61
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.INSPECT_UNIT,
                            params={"zone": "bench", "loc": int(b_idx_ins)},
                            priority=ins_prio,
                            label=f"Soi tướng chưa rõ (Bench #{b_idx_ins + 1})",
                            reason="Chuột phải đọc tên & sao tướng từ bóng đồ/đi chợ để ghép, ra sân hoặc bán",
                        )
                    )
                    break

        # ===================================================================
        # E) BENCH ITEM-HOLDER TRANSFER / OVERFLOW / CLEAR & CLUTTERED MIND / INTEREST-BRACKET SELL [C5 / Track 4B]
        # ===================================================================
        emitted_sell_bench = False
        has_remover = has_remover_any
        active_carry_board_set = (target_set | sg_active_board) - sg_retire_units
        carry_needs_items = any(
            normalize_champ_key(u.get("key", "")) in active_carry_board_set and len(u.get("items") or []) < 3
            for u in board.values()
        )

        def _target_board_can_equip_holder_items(raw_items: List[Any]) -> bool:
            norm_list = [normalize_item_key(str(x)) for x in (raw_items or []) if normalize_item_key(str(x))]
            if not norm_list:
                return False
            has_tg = any(x in ("thiefsgloves", "thiefsglovesradiant") for x in norm_list)
            for bu in board.values():
                bk = normalize_champ_key(bu.get("key", ""))
                if not bk or bk not in active_carry_board_set:
                    continue
                b_items = [normalize_item_key(str(x)) for x in (bu.get("items") or []) if normalize_item_key(str(x))]
                if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in b_items):
                    continue
                if has_tg and not directives.salvage_bin:
                    if len(b_items) == 0:
                        return True
                elif len(b_items) < 3:
                    return True
            return False

        if not has_remover and bench and (carry_needs_items or (step_guide is not None and sg_retire_units and owned_final_carries_all)):
            for b_str, u in bench.items():
                uk = normalize_champ_key(u.get("key", ""))
                u_star = int(u.get("star", 1))
                u_cost = self._champ_cost(uk)
                u_items = u.get("items") or []
                n_return_slots = _returned_slots_on_sell(u_items)
                if not uk or uk == "unknown" or u_star >= 3 or not u_items or len(item_bench) + n_return_slots > 10:
                    continue
                retire_cnt_b, _retire_carries_b = _retired_holder_bis_matches(u)
                is_retired_holder_sell = bool(
                    retire_cnt_b >= 1
                    and uk in sg_retire_units
                    and uk not in star_targets
                    and uk not in sg_active_board
                )
                is_generic_holder_sell = bool(
                    carry_needs_items
                    and u_star <= 2
                    and u_cost <= 3
                    and uk not in target_set
                    and uk not in star_targets
                    and uk not in sg_protected_bench
                    and not (uk in pure_bridge_set and int(b_str) == pure_bridge_keep_bench_idx.get(uk, -1))
                    and _target_board_can_equip_holder_items(u_items)
                )
                if is_retired_holder_sell or is_generic_holder_sell:
                    b_idx = int(b_str)
                    is_retired_prio = bool(is_retired_holder_sell or (uk in sg_retire_units and uk not in star_targets and uk not in sg_active_board))
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.SELL_BENCH,
                            params={
                                "bench_idx": b_idx,
                                "champ_key": uk,
                                "cost": u_cost,
                                "star": u_star,
                                "allow_item_holder": True,
                            },
                            priority=85 if is_retired_prio else 78,
                            label=f"Bán {self._champ_name(uk)} thu hồi {len(u_items)} đồ (Bench #{b_idx + 1})",
                            reason=(
                                f"Chuyển {retire_cnt_b or len(u_items)} đồ BIS từ tướng giữ đồ nghỉ hưu {self._champ_name(uk)} sang Carry chính!"
                                if is_retired_prio
                                else f"Không có Nam Châm — bán tướng giữ đồ {u_star}★ trên Bench để chuyển đồ cho Carry!"
                            ),
                        )
                    )
                    emitted_sell_bench = True
                    break

        # Fallback SELL_BOARD for verified retired holder on board when final carry is ALREADY on board,
        # no Magnetic Remover exists, and no bench swap-in was available to push it to bench first.
        if (
            not has_remover
            and not emitted_sell_bench
            and not emitted_d3_swap_in
            and not emitted_remover
            and active_phase == "planning"
            and not directives.lock_board_units
            and step_guide is not None
            and sg_retire_units
            and owned_final_carries_board
            and len(board) >= 2
        ):
            for rc_str, u in board.items():
                if u.get("identity_verified", True) is False:
                    continue
                uk = normalize_champ_key(u.get("key", ""))
                u_star = int(u.get("star", 1))
                u_items = u.get("items") or []
                n_return_slots = _returned_slots_on_sell(u_items)
                if (
                    not uk
                    or uk == "unknown"
                    or u_star >= 3
                    or uk not in sg_retire_units
                    or uk in star_targets
                    or not u_items
                    or len(item_bench) + n_return_slots > 10
                ):
                    continue
                retire_cnt_bd, _retire_carries_bd = _retired_holder_bis_matches(u, require_board_carry=True)
                if retire_cnt_bd >= 1:
                    r0, c0 = map(int, rc_str.split(","))
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.SELL_BOARD,
                            params={
                                "row": r0,
                                "col": c0,
                                "champ_key": uk,
                                "cost": self._champ_cost(uk),
                                "star": u_star,
                                "allow_item_holder": True,
                                "lock_board_units": bool(directives.lock_board_units),
                            },
                            priority=76,
                            label=f"Bán {self._champ_name(uk)} ({r0},{c0}) trả {len(u_items)} đồ BIS",
                            reason=f"Không có Nam Châm & Carry đã lên sân — bán tướng giữ đồ nghỉ hưu {self._champ_name(uk)} trả {retire_cnt_bd} đồ BIS!",
                        )
                    )
                    break

        # Slow-Roll 3★ & Pandora's Bench protection: protect rightmost slots (6..8) holding same-cost reroll fodder!
        pandora_wanted_costs: Set[int] = set()
        if protected_bench_min < 9:
            if is_slow_roll:
                roll_cost_sr = max(1, min(3, slow_roll_lvl - 4))
                pandora_wanted_costs.add(roll_cost_sr)
                for sck in star_targets:
                    if not self._has_three_star(state_dict, sck):
                        pandora_wanted_costs.add(self._champ_cost(sck))
            else:
                for tck in target_set:
                    tc_cost = self._champ_cost(tck)
                    if tc_cost >= 4:
                        _c1_t, c2_t = self._copy_count(state_dict, tck)
                        if c2_t == 0 and not self._has_three_star(state_dict, tck):
                            pandora_wanted_costs.add(tc_cost)
                if not pandora_wanted_costs:
                    pandora_wanted_costs = {4, 5} if "9" in ps_low else {4}

        # Dynamic 4th 3★ bench-overflow release (431005 Lillia/Kennen & optional 3★ targets):
        # When bench >= 8/9 and both Lillia & Kennen (or an optional 3★) are held, protect mandatory_3stars
        # and allow releasing the lagging optional 3★ ONLY if <= 2 copies!
        sg_dynamic_release_keys: Set[str] = set()
        sg_dynamic_release_copies: Dict[str, int] = {}
        if step_guide is not None and len(bench) >= 8:
            def _total_copies(ck_q: str) -> int:
                q1, q2 = self._copy_count(state_dict, ck_q)
                return q1 + q2 * 3

            lillia_c = _total_copies("lillia")
            kennen_c = _total_copies("kennen")
            if lillia_c >= 1 and kennen_c >= 1:
                if "lillia" in sg_mandatory_3stars and "kennen" not in sg_mandatory_3stars and kennen_c <= 2:
                    sg_dynamic_release_keys.add("kennen")
                    sg_dynamic_release_copies["kennen"] = kennen_c
                elif "kennen" in sg_mandatory_3stars and "lillia" not in sg_mandatory_3stars and lillia_c <= 2:
                    sg_dynamic_release_keys.add("lillia")
                    sg_dynamic_release_copies["lillia"] = lillia_c
            if sg_mandatory_3stars and sg_optional_3stars:
                has_held_mandatory = any(_total_copies(mck) >= 1 for mck in sg_mandatory_3stars)
                if has_held_mandatory:
                    for ock in (sg_optional_3stars - sg_mandatory_3stars):
                        oc = _total_copies(ock)
                        if 1 <= oc <= 2:
                            sg_dynamic_release_keys.add(ock)
                            sg_dynamic_release_copies[ock] = oc

        has_bench_dynamic_release = bool(
            sg_dynamic_release_keys
            and any(
                normalize_champ_key(u.get("key", "")) in sg_dynamic_release_keys
                and int(u.get("star", 1)) == 1
                and not (u.get("items") or [])
                for u in bench.values()
            )
        )

        has_pure_bridge_surplus = bool(
            pure_bridge_set
            and any(
                normalize_champ_key(u.get("key", "")) in pure_bridge_set
                and int(u.get("star", 1)) < 3
                and not (u.get("items") or [])
                and int(b_str) != pure_bridge_keep_bench_idx.get(normalize_champ_key(u.get("key", "")), -1)
                for b_str, u in bench.items()
            )
        )

        bench_overflow_limit = 9 if is_slow_roll else 8
        if directives.bench_mode == "cluttered":
            # Cluttered Mind: disable bench overflow sell; only sell 1 lowest-priority trash if 9/9 (or bench_full_hint) and unbought target in shop
            need_sell_bench = ((len(bench) >= 9 or (bench_full_hint and len(bench) >= 1)) and has_unbought_target) or bool(llm_sell_set)
        else:
            need_sell_bench = (
                directives.bench_mode == "clear"
                or len(bench) >= bench_overflow_limit
                or (len(bench) >= 8 and has_bench_dynamic_release)
                or has_pure_bridge_surplus
                or (bench_full_hint and len(bench) >= 1)
                or bool(llm_sell_set)
            )
        # Allow overriding 1★ non-star target protection at 9/9 (or bench_full_hint >= 1) for Slow Roll too (2★ & star_targets stay protected!)
        can_override_target_protection = (len(bench) >= 9) or (bench_full_hint and len(bench) >= 1)
        urgent_full_sell = bool((len(bench) >= 9 or bench_full_hint) and has_unbought_target)
        unlocked_set_sell: Set[str] = {
            normalize_champ_key(str(c or ""))
            for c in (state_dict.get("unlocked_champs") or ())
            if normalize_champ_key(str(c or ""))
        }
        lulu_still_locked = bool(
            "lulu" not in unlocked_set_sell
            and _copies_owned_total("lulu") == 0
            and sg_missions_incomplete
        )
        has_near_3star_deadlock = bool(
            len(bench) >= 9
            and any(
                (not self._has_three_star(state_dict, _sck_dl))
                and (self._copy_count(state_dict, _sck_dl)[0] + self._copy_count(state_dict, _sck_dl)[1] * 3) >= 7
                for _sck_dl in (sg_mandatory_3stars | star_targets)
            )
        )
        allow_sell_phase = (
            (active_phase == "planning")
            or (len(bench) >= 9)
            or (bench_full_hint and len(bench) >= 1)
            or (directives.bench_mode == "clear")
            or (
                active_phase == "combat"
                and (
                    len(bench) >= bench_overflow_limit
                    or (bench_full_hint and len(bench) >= 1)
                    or has_pure_bridge_surplus
                    or has_bench_dynamic_release
                )
            )
        )
        if not emitted_sell_bench and need_sell_bench and allow_sell_phase and bench:
            sell_cands: List[Tuple[Tuple[int, int, int, int, int, int], int, Dict[str, Any], bool, bool]] = []
            for b_str, u in bench.items():
                b_idx_int = int(b_str)
                uk = normalize_champ_key(u.get("key", ""))
                star = int(u.get("star", 1))
                # Hard law: NEVER sell unidentified ('unknown'), 3★, or itemized bench units!
                if not uk or uk == "unknown" or star >= 3 or (u.get("items") or []):
                    continue
                u_cost = self._champ_cost(uk)
                in_pandora_slot = b_idx_int >= protected_bench_min
                # Pandora's Bench: strictly protect same-cost reroll fodder in slots 6..8 (unless Clear Mind demands empty bench)!
                if directives.bench_mode != "clear" and in_pandora_slot:
                    if u_cost in pandora_wanted_costs or (len(bench) < 9 and not bench_full_hint and uk not in llm_sell_set):
                        continue
                # Bug #1B: Protect step_guide.bench_hold_targets & core unlock bridges EXCEPT dynamic optional 3★ release
                # or 9/9 / bench_full_hint duplicate non-3★ support release (e.g. duplicate 1★ syndra when <4..5 copies)!
                is_dyn_release = bool(uk in sg_dynamic_release_keys and star == 1 and uk not in sg_mandatory_3stars)
                allow_sg_dup_release = bool(
                    can_override_target_protection
                    and star == 1
                    and uk not in star_targets
                    and uk not in sg_mandatory_3stars
                    and uk not in core_unlock_bridge
                    and _copies_owned_total(uk) >= 2
                )
                if (
                    directives.bench_mode != "clear"
                    and uk in sg_protected_bench
                    and uk not in llm_sell_set
                    and not is_dyn_release
                    and not allow_sg_dup_release
                ):
                    continue
                # Bug #1A & #1B: Protect sole pure_bridge_set copy below 9/9, while on 9/9 or bench_full_hint allow selling
                # generic pure_bridge_set units (olaf, zoe, gragas) strictly BEFORE comp targets (keep sole kobuko while lulu is locked)!
                is_pure_bridge_surplus = False
                is_pure_bridge_single = False
                if uk in pure_bridge_set:
                    is_kept_single_copy = (b_idx_int == pure_bridge_keep_bench_idx.get(uk, -1))
                    if is_kept_single_copy:
                        is_kobuko_guard = (uk == "kobuko" and lulu_still_locked)
                        if (
                            directives.bench_mode != "clear"
                            and uk not in llm_sell_set
                            and sg_missions_incomplete
                            and (not can_override_target_protection or is_kobuko_guard)
                        ):
                            continue
                        is_pure_bridge_single = True
                    else:
                        is_pure_bridge_surplus = True
                # Finding #7B: Protect at least 1 copy of owned active_cap_buy_all units in S5_CAPOUT / Lv8+
                # (unless 9/9 deadlock for a 7/9 or 8/9 3★ merge!) so BUY_SHOP & SELL_BENCH never churn leona/braum/graves!
                is_kept_cap_copy = (
                    uk in active_cap_buy_all
                    and b_idx_int == active_cap_keep_bench_idx.get(uk, -1)
                )
                if (
                    directives.bench_mode != "clear"
                    and uk not in llm_sell_set
                    and is_kept_cap_copy
                    and not has_near_3star_deadlock
                ):
                    continue
                is_star_carry = uk in star_targets
                is_target = 1 if (uk in target_set or uk in sg_active_board or uk in active_cap_buy_all or is_star_carry) else 0
                # Never sell 2★ target carries, mandatory 3★s, or protected Slow-Roll 3★ star_targets
                # (except lagging <=2-copy optional 3★ release at >=8/9, or Clear Mind bench-clear [C6])!
                if directives.bench_mode != "clear" and is_target and (star >= 2 or (is_star_carry and not is_dyn_release)):
                    continue
                is_llm_sell = 0 if uk in llm_sell_set else 1
                if (
                    directives.bench_mode != "clear"
                    and is_target
                    and is_llm_sell == 1
                    and not can_override_target_protection
                    and not is_dyn_release
                ):
                    continue
                c1_u, _ = self._copy_count(state_dict, uk)
                pair_protect = 0 if (is_pure_bridge_surplus or is_pure_bridge_single) else (1 if c1_u >= 2 else 0)
                # Strict sell tier: 0 = non-target trash / surplus 2nd+ bridge -> 1 = single pure_bridge_set (olaf/zoe) -> 2 = dyn_release -> 3 = comp target!
                if is_target:
                    sell_tier_rank = 2 if is_dyn_release else 3
                elif is_pure_bridge_single:
                    sell_tier_rank = 1
                else:
                    sell_tier_rank = 0
                sell_cands.append((
                    (is_llm_sell, sell_tier_rank, 1 if in_pandora_slot else 0, pair_protect, star, u_cost),
                    b_idx_int,
                    u,
                    is_dyn_release,
                    is_pure_bridge_surplus,
                ))
            if sell_cands:
                sell_cands.sort(key=lambda x: x[0])
                _, b_idx, su, was_dyn_rel, was_pb_surplus = sell_cands[0]
                su_key = normalize_champ_key(su.get("key", ""))
                if directives.bench_mode == "clear":
                    reason = "Lõi Thông Thoáng (giữ hàng chờ trống nhận +3 XP)"
                elif was_pb_surplus:
                    reason = f"Dư bản sao tướng cầu nối {self._champ_name(su_key)} (chỉ giữ tối đa 1 bản)"
                elif was_dyn_rel:
                    lag_c = sg_dynamic_release_copies.get(su_key, 1)
                    reason = f"Hàng chờ {len(bench)}/9 — nhả tướng 3★ phụ đang tụt bản sao ({lag_c} bản) để giữ slot cho tướng 3★ bắt buộc!"
                elif len(bench) >= 8 or bench_full_hint:
                    reason = "Dọn hàng chờ đầy"
                else:
                    reason = "Bán theo kế hoạch AI"
                sell_prio = 86 if urgent_full_sell else (66 if directives.bench_mode == "clear" else 64)
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.SELL_BENCH,
                        params={
                            "bench_idx": b_idx,
                            "champ_key": su_key,
                            "cost": self._champ_cost(su_key),
                            "star": int(su.get("star", 1)),
                        },
                        priority=sell_prio,
                        label=f"Bán {self._champ_name(su_key)} (Bench #{b_idx + 1})",
                        reason=reason,
                    )
                )
                emitted_sell_bench = True
            elif len(bench) >= 9 or (bench_full_hint and len(bench) >= 1):
                # Fallback deadlock breaker (M8): break 9/9 bench freeze (Slow Roll & full-bench 2★/multi-target deadlocks)
                comp_item_holders_e = {
                    normalize_champ_key(k)
                    for k, v in ((target_comp.items if target_comp else {}) or {}).items()
                    if normalize_champ_key(k) and v
                }
                primary_star = ""
                star_copies_e: Dict[str, int] = {}
                if is_slow_roll and star_targets:
                    for sck in star_targets:
                        sc1, sc2 = self._copy_count(state_dict, sck)
                        star_copies_e[sck] = sc1 + sc2 * 3
                    primary_star = max(
                        star_targets,
                        key=lambda sck: (
                            1 if sck in sg_mandatory_3stars else 0,
                            star_copies_e.get(sck, 0),
                            1 if sck in comp_item_holders_e else 0,
                            self._champ_cost(sck),
                        ),
                    )
                    if star_copies_e.get(primary_star, 0) >= 7:
                        sec_cands: List[Tuple[Tuple[int, int, int, int, int, int, int, int], int, Dict[str, Any]]] = []
                        for b_str, u in bench.items():
                            b_idx_int = int(b_str)
                            uk = normalize_champ_key(u.get("key", ""))
                            star = int(u.get("star", 1))
                            tot_copies_sec = _copies_owned_total(uk) if uk else 0
                            if (
                                not uk
                                or uk == "unknown"
                                or star != 1
                                or (u.get("items") or [])
                                or uk == primary_star
                                or (uk == "kobuko" and tot_copies_sec <= 1 and lulu_still_locked)
                            ):
                                continue
                            # Non-targets -> pure_bridge_set (zoe, olaf) -> duplicate non-3★ supports (syndra 1★) -> star_targets (taric, ashe, lulu)!
                            is_non_target_sec = (
                                uk not in sg_mandatory_3stars
                                and uk not in star_targets
                                and uk not in (target_set | sg_active_board)
                                and uk not in pure_bridge_set
                                and uk not in active_cap_buy_all
                            )
                            sec_cands.append((
                                (
                                    1 if uk in sg_mandatory_3stars else 0,
                                    1 if uk in star_targets else 0,
                                    1 if uk in (target_set | sg_active_board) else 0,
                                    -1 if is_non_target_sec else (0 if uk in pure_bridge_set else 1),
                                    tot_copies_sec,
                                    1 if uk in comp_item_holders_e else 0,
                                    self._champ_cost(uk),
                                    b_idx_int,
                                ),
                                b_idx_int,
                                u,
                            ))
                        if sec_cands:
                            sec_cands.sort(key=lambda x: x[0])
                            _, b_idx, su = sec_cands[0]
                            su_key = normalize_champ_key(su.get("key", ""))
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.SELL_BENCH,
                                    params={
                                        "bench_idx": b_idx,
                                        "champ_key": su_key,
                                        "cost": self._champ_cost(su_key),
                                        "star": 1,
                                    },
                                    priority=86 if urgent_full_sell else 64,
                                    label=f"Bán {self._champ_name(su_key)} gỡ kẹt 9/9 (Bench #{b_idx + 1})",
                                    reason=f"Kẹt 9/9 Slow Roll — bán 1 bản phụ để chốt 3★ {self._champ_name(primary_star)} ({star_copies_e[primary_star]}/9)",
                                )
                            )
                            emitted_sell_bench = True
                # M8 Last-resort 9/9 anti-deadlock fallback: non-targets -> pure_bridge_set -> non-3★ comp -> star_targets -> sole kobuko -> mandatory_3stars!
                if not emitted_sell_bench:
                    lr_cands: List[Tuple[Tuple[int, ...], int, Dict[str, Any]]] = []
                    lr_backup_cands: List[Tuple[Tuple[int, ...], int, Dict[str, Any]]] = []
                    for b_str, u in bench.items():
                        b_idx_int = int(b_str)
                        uk = normalize_champ_key(u.get("key", ""))
                        star = int(u.get("star", 1))
                        if not uk or uk == "unknown" or star >= 3 or (u.get("items") or []):
                            continue
                        tot_copies = _copies_owned_total(uk)
                        is_sole_protected = bool(tot_copies <= 1 and uk == "kobuko" and lulu_still_locked)
                        is_non_target_lr = (
                            uk not in sg_mandatory_3stars
                            and uk not in star_targets
                            and uk not in (target_set | sg_active_board)
                            and uk not in pure_bridge_set
                            and uk not in active_cap_buy_all
                            and not is_sole_protected
                        )
                        sort_k = (
                            1 if uk in sg_mandatory_3stars else 0,
                            1 if is_sole_protected else 0,
                            1 if (star >= 2 and uk in (target_set | sg_active_board | star_targets)) else 0,
                            1 if uk in star_targets else 0,
                            1 if uk in (target_set | sg_active_board) else 0,
                            -1 if is_non_target_lr else (0 if uk in pure_bridge_set else 1),
                            0 if star == 1 else 1,
                            tot_copies,
                            1 if uk in comp_item_holders_e else 0,
                            self._champ_cost(uk),
                            b_idx_int,
                        )
                        if uk == primary_star:
                            lr_backup_cands.append((
                                (1, *sort_k),
                                b_idx_int,
                                u,
                            ))
                        else:
                            lr_cands.append((sort_k, b_idx_int, u))
                    chosen_lr: Optional[Tuple[int, Dict[str, Any]]] = None
                    if lr_cands:
                        lr_cands.sort(key=lambda x: x[0])
                        _, b_idx_lr, su_lr = lr_cands[0]
                        chosen_lr = (b_idx_lr, su_lr)
                    elif lr_backup_cands:
                        lr_backup_cands.sort(key=lambda x: x[0])
                        _, b_idx_lr, su_lr = lr_backup_cands[0]
                        chosen_lr = (b_idx_lr, su_lr)
                    if chosen_lr is not None:
                        b_idx, su = chosen_lr
                        su_key = normalize_champ_key(su.get("key", ""))
                        su_star = int(su.get("star", 1))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.SELL_BENCH,
                                params={
                                    "bench_idx": b_idx,
                                    "champ_key": su_key,
                                    "cost": self._champ_cost(su_key),
                                    "star": su_star,
                                },
                                priority=86 if urgent_full_sell else 64,
                                label=f"Bán {self._champ_name(su_key)} {su_star}★ gỡ kẹt 9/9 (Bench #{b_idx + 1})",
                                reason=(
                                    f"Gỡ kẹt hàng chờ 9/9 (không còn ô trống để Roll) — bán {self._champ_name(su_key)} {su_star}★ ưu tiên thấp nhất"
                                ),
                            )
                        )
                        emitted_sell_bench = True

        # Track 4B: Pre-Combat / Combat Interest-Bracket Junk Selling (disabled under Cluttered Mind; respects effective_eco_cap!)
        cap = eco_cap
        interest_gap = (10 - (gold % 10)) % 10
        if (
            not emitted_sell_bench
            and directives.bench_mode != "cluttered"
            and active_phase in ("planning", "combat")
            and gold_known
            and cap > 0
            and gold < cap
            and used_board_slots >= max_board
            and 1 <= interest_gap <= 4
            and bench
        ):
            disposable: List[Tuple[int, int, int, str]] = []
            for b_str, u in bench.items():
                b_idx_int = int(b_str)
                uk = normalize_champ_key(u.get("key", ""))
                star = int(u.get("star", 1))
                if (
                    star != 1
                    or (u.get("items") or [])
                    or not uk
                    or uk == "unknown"
                    or uk in target_set
                    or uk in star_targets
                    or uk in llm_in_set
                    or uk in sg_protected_bench
                    or (uk in pure_bridge_set and b_idx_int == pure_bridge_keep_bench_idx.get(uk, -1))
                    or (uk in active_cap_buy_all and b_idx_int == active_cap_keep_bench_idx.get(uk, -1))
                    or uk in sg_active_board
                    or (stage_num <= 3 and uk in early_interest_set)
                    or (is_slow_roll and uk in early_interest_set)
                ):
                    continue
                u_cost = self._champ_cost(uk)
                in_pandora_slot = b_idx_int >= protected_bench_min
                if in_pandora_slot and directives.bench_mode != "clear" and u_cost in pandora_wanted_costs:
                    continue  # Protect Pandora's Bench fodder matching target reroll cost!
                c1, c2 = self._copy_count(state_dict, uk)
                if (c1 > 1 or c2 > 0) and uk not in pure_bridge_set:
                    continue  # Protect pairs / copies of 2★ units (surplus pure bridge copies remain sellable!)
                disposable.append((u_cost, 1 if in_pandora_slot else 0, b_idx_int, uk))
            if disposable and sum(c for c, _, _, _ in disposable) >= interest_gap:
                # Prefer non-Pandora slots first, then exact-gap unit or cheapest disposable unit to cross the 10g bracket cleanly
                disposable.sort(key=lambda item: (item[1], 0 if item[0] == interest_gap else 1, item[0]))
                u_cost, _p_flag, b_idx, su_key = disposable[0]
                next_bracket = (gold // 10 + 1) * 10
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.SELL_BENCH,
                        params={"bench_idx": b_idx, "champ_key": su_key, "cost": u_cost, "star": 1},
                        priority=65,
                        label=f"Bán {self._champ_name(su_key)} lấy mốc lãi {next_bracket}g",
                        reason=f"Thiếu {interest_gap}g để lên mốc lợi tức {next_bracket}g",
                    )
                )

        # ===================================================================
        # F) ECONOMY: FREE ROLL, BUY XP ('F') & ROLL SHOP ('D') [Combat Guards + Track 4C + H3 gold_known Gate + Set 19 Unlock Rolls]
        # ===================================================================
        try:
            board_stabilized = is_board_stabilized(
                state_dict,
                target_comp,
                self.db,
                overall_win_chance=overall_win_chance,
                play_style_override=play_style_override,
                target_champs=list(target_list),
                step_guide=step_guide,
            )
        except TypeError:
            board_stabilized = is_board_stabilized(
                state_dict,
                target_comp,
                self.db,
                overall_win_chance=overall_win_chance,
                play_style_override=play_style_override,
                target_champs=list(target_list),
            )
        can_buy_xp = bool(getattr(directives, "can_buy_xp", True))
        xp_cost_eff = max(1, int(getattr(directives, "xp_cost", 4) or 4))
        xp_gain_eff = 4 + max(0, int(getattr(directives, "xp_bonus_per_buy", 0) or 0))
        timer_too_low_to_roll = (active_phase == "planning" and round_timer_s is not None and round_timer_s <= 3)
        seraphine_unlock_roll_active = bool(sg_pending_rolls > 0 and stage_num == 2 and round_num <= 3)
        combat_clear_mind_block = (active_phase == "combat" and directives.bench_mode == "clear")
        combat_bench_full = (
            active_phase == "combat"
            and ((len(bench) >= 8) or (bench_full_hint and len(bench) >= 1))
        )

        # Free Roll Each Round / Multi-Free-Roll (P1-5 / M11: Trade Sector / Commerce Core / Prismatic Ticket — planning or combat, allowed even when gold < 2!)
        eff_free_rolls = max(0, int(free_rolls_remaining or 0))
        if (
            eff_free_rolls == 0
            and bool(getattr(directives, "free_roll_each_round", False))
            and str(free_roll_used_stage or "") != stage
        ):
            eff_free_rolls = 1
        is_prismatic_ticket = bool(getattr(directives, "prismatic_ticket", False)) or any(
            "prismaticticket" in re.sub(r"[^a-z0-9]", "", strip_accents(str(a or "")).lower())
            for a in augs_picked
        )
        emitted_free_roll = False
        if (
            active_phase in ("planning", "combat")
            and not combat_clear_mind_block
            and not combat_bench_full
            and eff_free_rolls > 0
            and not has_unbought_target
            and not shop_locked
            and not should_lock_shop
            and not timer_too_low_to_roll
        ):
            fr_params: Dict[str, Any] = {"free_roll": True, "gold": gold}
            if is_prismatic_ticket:
                fr_params["prismatic_ticket"] = True
            fr_suffix = f" (còn {eff_free_rolls})" if eff_free_rolls > 1 else ""
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.ROLL_SHOP,
                    params=fr_params,
                    priority=86,
                    label=f"Đổi Shop miễn phí [D]{fr_suffix}",
                    reason="Sử dụng lượt đổi Shop miễn phí mỗi vòng (Khu Giao Dịch / Thương Mại)",
                )
            )
            emitted_free_roll = True

        if gold_known:
            if can_buy_xp and not (max_xp == 0 and level >= 10):
                try:
                    do_xp, xp_reason = LevelingPlanner.should_buy_xp(
                        stage,
                        level,
                        gold,
                        hp,
                        play_style,
                        directives,
                        cur_xp=cur_xp,
                        max_xp=max_xp,
                        board_stabilized=board_stabilized,
                        streak=int(state_dict.get("streak") or 0),
                        step_guide=step_guide,
                        target_comp=target_comp,
                    )
                except TypeError:
                    try:
                        do_xp, xp_reason = LevelingPlanner.should_buy_xp(
                            stage,
                            level,
                            gold,
                            hp,
                            play_style,
                            directives,
                            cur_xp=cur_xp,
                            max_xp=max_xp,
                            board_stabilized=board_stabilized,
                            streak=int(state_dict.get("streak") or 0),
                            step_guide=step_guide,
                        )
                    except TypeError:
                        do_xp, xp_reason = LevelingPlanner.should_buy_xp(
                            stage,
                            level,
                            gold,
                            hp,
                            play_style,
                            directives,
                            cur_xp=cur_xp,
                            max_xp=max_xp,
                            board_stabilized=board_stabilized,
                            streak=int(state_dict.get("streak") or 0),
                        )
                # Combat guard (P0-2): during combat, ONLY allow BUY_XP if it finishes a level-up cleanly without breaking eco_cap!
                if do_xp and active_phase != "planning":
                    can_combat_prelevel = (
                        max_xp > 0
                        and 0 < (max_xp - cur_xp) <= xp_gain_eff
                        and (eco_cap == 0 or not breaks_interest(gold, xp_cost_eff, eco_cap))
                    )
                    if not can_combat_prelevel:
                        do_xp, xp_reason = False, ""
                # Gate Qwen3 LLM level override to planning + can_buy_xp + eco_cap (if hp > 35) + partial-XP guard!
                if (
                    not do_xp
                    and active_phase == "planning"
                    and can_buy_xp
                    and not seraphine_unlock_roll_active
                    and not (is_slow_roll and level >= slow_roll_lvl and not board_stabilized)
                    and not (is_slow_roll and slow_roll_lvl == 5 and level < 5 and gold < eco_cap + xp_cost_eff)
                    and (llm_action == "level" or llm_economy == "buy_xp")
                    and gold >= xp_cost_eff
                    and level < 10
                ):
                    llm_breaks_eco = (eco_cap > 0 and hp > 35 and breaks_interest(gold, xp_cost_eff, eco_cap))
                    llm_partial_waste = False
                    if max_xp > 0 and (max_xp - cur_xp) > xp_gain_eff and eco_cap > 0 and hp > 40:
                        buys_to_lvl_llm = (max_xp - cur_xp + xp_gain_eff - 1) // xp_gain_eff
                        if gold < buys_to_lvl_llm * xp_cost_eff and breaks_interest(gold, xp_cost_eff, eco_cap):
                            llm_partial_waste = True
                    if not llm_breaks_eco and not llm_partial_waste:
                        do_xp, xp_reason = True, "AI đề xuất lên cấp"
                # Finding #3b: Respect Pyke 85g hold_gold_target — do NOT spend XP gold that drops below sg_hold_gold!
                if do_xp and sg_hold_gold >= 85 and hp >= 40 and level >= 8 and (gold - xp_cost_eff) < sg_hold_gold:
                    do_xp, xp_reason = False, ""
                if do_xp:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_XP,
                            params={
                                "level": level,
                                "gold": gold,
                                "xp_cost": xp_cost_eff,
                                "xp_bonus": directives.xp_bonus_per_buy,
                                "can_buy_xp": can_buy_xp,
                            },
                            priority=54,
                            label=f"Mua XP [F] → Lv{level + 1}",
                            reason=xp_reason,
                        )
                    )

            # Safe Combat Rolling: allow ROLL_SHOP during planning & combat with strict Clear Mind + 8/9 bench-space + eco guards!
            if (
                active_phase in ("planning", "combat")
                and not combat_clear_mind_block
                and not combat_bench_full
                and not emitted_free_roll
                and not shop_locked
                and not should_lock_shop
            ):
                is_bench_full = (
                    (len(bench) >= (8 if active_phase == "combat" else 9))
                    or (bench_full_hint and len(bench) >= 1)
                )
                if timer_too_low_to_roll:
                    do_roll, roll_reason = False, "Sắp hết giờ chuẩn bị (<=3s)"
                else:
                    try:
                        do_roll, roll_reason = RollPlanner.should_roll(
                            stage,
                            level,
                            gold,
                            hp,
                            play_style,
                            has_unbought_target,
                            directives,
                            bench_full=is_bench_full,
                            board_stabilized=board_stabilized,
                            step_guide=step_guide,
                            target_comp=target_comp,
                            has_free_roll=bool(eff_free_rolls > 0),
                        )
                    except TypeError:
                        try:
                            do_roll, roll_reason = RollPlanner.should_roll(
                                stage,
                                level,
                                gold,
                                hp,
                                play_style,
                                has_unbought_target,
                                directives,
                                bench_full=is_bench_full,
                                board_stabilized=board_stabilized,
                                step_guide=step_guide,
                            )
                        except TypeError:
                            do_roll, roll_reason = RollPlanner.should_roll(
                                stage,
                                level,
                                gold,
                                hp,
                                play_style,
                                has_unbought_target,
                                directives,
                                bench_full=is_bench_full,
                                board_stabilized=board_stabilized,
                            )
                # Seraphine Stage 2 Unlock (2-1..2-3): guarantee 4 shop rolls before 2-4 Carousel at priority 82 (> BUY_XP 54!)
                if (
                    not do_roll
                    and seraphine_unlock_roll_active
                    and not timer_too_low_to_roll
                    and not has_unbought_target
                    and not is_bench_full
                    and gold >= 2
                ):
                    do_roll = True
                    roll_reason = f"[MỞ KHÓA] Đổi shop mở Seraphine trước chợ 2-4 (còn {sg_pending_rolls} lượt)"
                if (
                    not do_roll
                    and not timer_too_low_to_roll
                    and not has_unbought_target
                    and not (board_stabilized and level < 9 and hp > 32)
                    and (not is_bench_full or hp <= 25)
                    and (llm_action == "roll" or llm_economy == "roll")
                    and gold >= 2
                    and (eco_cap == 0 or hp <= 35 or not breaks_interest(gold, 2, eco_cap))
                ):
                    do_roll, roll_reason = True, "AI đề xuất roll tìm bài"
                # Finding #3b: Respect Pyke 85g hold_gold_target — do NOT spend roll gold that drops below sg_hold_gold!
                if (
                    do_roll
                    and not seraphine_unlock_roll_active
                    and sg_hold_gold >= 85
                    and hp >= 40
                    and (gold - 2) < sg_hold_gold
                ):
                    do_roll, roll_reason = False, ""
                if do_roll:
                    roll_prio = 82 if seraphine_unlock_roll_active else 48
                    roll_params: Dict[str, Any] = {"gold": gold}
                    if is_prismatic_ticket:
                        roll_params["prismatic_ticket"] = True
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.ROLL_SHOP,
                            params=roll_params,
                            priority=roll_prio,
                            label=(
                                f"Đổi Shop Mở Khóa [D] (còn {sg_pending_rolls} lượt)"
                                if seraphine_unlock_roll_active
                                else f"Đổi Shop [D] ({gold}g)"
                            ),
                            reason=roll_reason,
                        )
                    )

        # ===================================================================
        # G) COMBAT SCOUTING (C1: Only if not camera_away and >= 4s since last scout)
        # ===================================================================
        if (
            active_phase == "combat"
            and allow_scout_in_combat
            and not camera_away
            and (time.time() - float(last_scout_ts or 0.0)) >= 4.0
            and not raw_actions
        ):
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.SCOUT_NEXT_BOARD,
                    params={},
                    priority=35,
                    label="Scout nhà đối thủ [3]",
                    reason="Tranh thủ lúc giao tranh soi cánh Carry lobby",
                )
            )

        return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

    def _finalize(
        self,
        raw_actions: List[AgentAction],
        phase: str,
        state_dict: Dict[str, Any],
        max_board: int,
        win: Dict[str, Any],
    ) -> List[AgentAction]:
        valid: List[AgentAction] = []
        seen_sigs: Set[str] = set()
        for act in sorted(raw_actions, key=lambda a: a.priority, reverse=True):
            if act.signature in seen_sigs:
                continue
            ok, _reason = ActionInvariantValidator.validate(act, phase, state_dict, max_board)
            if (
                not ok
                and act.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR)
                and bool(act.params.get("unlock_mission"))
                and str(act.params.get("zone", "board")) == "board"
            ):
                loc = act.params.get("loc")
                board_d = state_dict.get("board") or {}
                if isinstance(loc, (list, tuple)) and len(loc) == 2 and isinstance(board_d, dict):
                    try:
                        rc_key = f"{int(loc[0])},{int(loc[1])}"
                    except (TypeError, ValueError):
                        rc_key = ""
                    u_t = board_d.get(rc_key)
                    if isinstance(u_t, dict) and u_t.get("identity_verified", True) is False:
                        uk_t = normalize_champ_key(str(u_t.get("key") or ""))
                        st_t = int(u_t.get("star", 1))
                        if uk_t and uk_t != "unknown" and st_t >= 2:
                            same_star_cnt = sum(
                                1
                                for bu in board_d.values()
                                if normalize_champ_key(str(bu.get("key") or "")) == uk_t
                                and int(bu.get("star", 1)) >= 2
                            )
                            if same_star_cnt == 1:
                                patched_board = dict(board_d)
                                patched_board[rc_key] = {**u_t, "identity_verified": True}
                                patched_state = {**state_dict, "board": patched_board}
                                ok, _reason = ActionInvariantValidator.validate(act, phase, patched_state, max_board)
            if not ok:
                continue
            self.grounder.attach_coordinates(win, act)
            if act.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) and act.params.get("xy"):
                act.dst_xy = (int(act.params["xy"][0]), int(act.params["xy"][1]))
            seen_sigs.add(act.signature)
            valid.append(act)
            if len(valid) >= 8:
                break
        return valid
