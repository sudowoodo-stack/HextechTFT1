"""Tactical & Strategic Planners: Augments, Directives, Leveling, Items, Armory, Duplicator, Roll, Carousel, Scout7, Flex Comp, Artifacts, MetaTFT Positioning."""

from __future__ import annotations

import difflib
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ..data import game_constants as _gc
from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    CRAFT_RECIPES,
    ITEM_ROLE_MAP,
    ITEM_TO_RECIPE,
    ITEM_VI_NAMES,
    ORNN_ARTIFACTS,
    REMOVED_LEGACY_ARTIFACTS,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from ..data.metatft_sync import AugmentInfo, MetaComp, MetaTFTDatabase, assign_unique_board_slots

try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except Exception:
    get_tier_s_blueprint = None  # type: ignore[assignment]

try:
    from ..data.augment_data import (
        _normalize_ocr_text as _aug_normalize_ocr_text,
        normalize_tier_name as _aug_normalize_tier_name,
    )
except Exception:
    _aug_normalize_ocr_text = None  # type: ignore[assignment]
    _aug_normalize_tier_name = None  # type: ignore[assignment]


def _sg_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read an attribute or dict key from a step_guide / mission object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _lookup_tier_s_blueprint(comp_or_key: Any) -> Optional[Dict[str, Any]]:
    """Safely resolve a Tier S blueprint dict via tier_s_plans.get_tier_s_blueprint when available."""
    if comp_or_key is None or not callable(get_tier_s_blueprint):
        return None
    try:
        bp = get_tier_s_blueprint(comp_or_key)
        if isinstance(bp, dict) and bp:
            return bp
    except Exception:
        pass
    return None


def _comp_cluster_key(target_comp: Optional[MetaComp], step_guide: Optional[Any] = None) -> str:
    """Resolve canonical cluster key (e.g. '431000', '431005', '431010') from target_comp / blueprint / step_guide."""
    if target_comp is not None:
        for fld in ("cluster_key", "cluster_id"):
            val = str(getattr(target_comp, fld, "") or "").strip()
            if val in ("431000", "431005", "431010"):
                return val
        bp = _lookup_tier_s_blueprint(target_comp)
        if bp and str(bp.get("cluster_key") or "").strip():
            return str(bp["cluster_key"]).strip()
        ck = str(getattr(target_comp, "cluster_key", "") or getattr(target_comp, "cluster_id", "") or "").strip()
        if ck:
            return ck
    if step_guide is not None:
        for fld in ("cluster_key", "comp_id"):
            val = str(_sg_attr(step_guide, fld, "") or "").strip()
            if val:
                return val
    return ""


def _canon_item_match_key(ik: str) -> str:
    """Canonical base key for trap/emblem matching (maps Radiant->base and *19emblem->*emblem)."""
    nk = normalize_item_key(str(ik or ""))
    if not nk:
        return ""
    if nk.endswith("radiant") and len(nk) > 7:
        base = normalize_item_key(nk[:-7])
        if base:
            nk = base
    if nk.endswith("emblem"):
        nk = re.sub(r"\d+emblem$", "emblem", nk)
    return nk


def _normalize_fallback_augments(raw_fb: Any) -> Dict[str, str]:
    """Normalize Tier S blueprint fallback_augments ({'S': [...], 'A': [...]} or {'DA_...': 'S'}) -> {id: grade}."""
    out: Dict[str, str] = {}
    if isinstance(raw_fb, dict):
        for k, v in raw_fb.items():
            ku = str(k or "").strip().upper()
            if ku in ("S+", "S", "A", "B", "C", "D") and isinstance(v, (list, tuple, set)):
                for aid in v:
                    aid_s = str(aid or "").strip()
                    if aid_s and aid_s not in out:
                        out[aid_s] = ku
            elif isinstance(v, str):
                aid_s = str(k or "").strip()
                gu = v.strip().upper()
                if aid_s and gu:
                    out[aid_s] = gu
            elif isinstance(v, dict):
                aid_s = str(k or "").strip()
                gu = str(v.get("tier") or v.get("grade") or "").strip().upper()
                if aid_s and gu:
                    out[aid_s] = gu
    elif isinstance(raw_fb, (list, tuple, set)):
        for entry in raw_fb:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                aid_s = str(entry[0] or "").strip()
                gu = str(entry[1] or "A").strip().upper()
                if aid_s:
                    out[aid_s] = gu
            elif isinstance(entry, dict):
                aid_s = str(entry.get("api_name") or entry.get("name") or "").strip()
                gu = str(entry.get("tier") or entry.get("grade") or "A").strip().upper()
                if aid_s:
                    out[aid_s] = gu
            elif isinstance(entry, str) and entry.strip():
                out[entry.strip()] = "A"
    return out


def _parse_timing_value(val: Any) -> Optional[Tuple[int, int]]:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        try:
            s_i, r_i = int(val[0]), int(val[1])
            if s_i >= 1 and r_i >= 1:
                return (s_i, r_i)
        except (TypeError, ValueError):
            return None
    if isinstance(val, str):
        return parse_stage(val)
    if isinstance(val, dict):
        st = val.get("stage")
        rd = val.get("round")
        if st not in (None, "") and rd not in (None, ""):
            try:
                s_i, r_i = int(st), int(rd)
                if s_i >= 1 and r_i >= 1:
                    return (s_i, r_i)
            except (TypeError, ValueError):
                return None
    return None


def _extract_level_timings(
    step_guide: Optional[Any],
    target_comp: Optional[MetaComp],
) -> Dict[int, Tuple[int, int]]:
    """Extract empirical {level: (stage, round)} merging blueprint <- target_comp <- step_guide."""
    out: Dict[int, Tuple[int, int]] = {}
    bp = _lookup_tier_s_blueprint(target_comp)
    sources = (
        bp.get("level_timings") if isinstance(bp, dict) else None,
        getattr(target_comp, "level_timings", None) if target_comp is not None else None,
        _sg_attr(step_guide, "level_timings", None),
    )
    for src in sources:
        if isinstance(src, dict):
            for k, v in src.items():
                try:
                    lvl = int(str(k).strip())
                except (TypeError, ValueError):
                    continue
                parsed = _parse_timing_value(v)
                if 2 <= lvl <= 10 and parsed is not None:
                    out[lvl] = parsed
        elif isinstance(src, (list, tuple)):
            for entry in src:
                if not isinstance(entry, dict):
                    continue
                try:
                    lvl = int(entry.get("level"))
                except (TypeError, ValueError):
                    continue
                parsed = _parse_timing_value(entry)
                if 2 <= lvl <= 10 and parsed is not None:
                    out[lvl] = parsed
    return out


def _extract_mandatory_3star_from_unit_stats(
    target_comp: Optional[MetaComp],
    db: Optional[MetaTFTDatabase],
    cost_cap: int = 3,
    threshold: float = 0.65,
) -> List[str]:
    """Derive mandatory 3★ units (cost <= cost_cap, star3_rate >= threshold) from MetaComp.unit_stats."""
    if target_comp is None:
        return []
    raw_us = getattr(target_comp, "unit_stats", None)
    if not raw_us:
        return []

    def _unit_cost(ck: str) -> int:
        ch = db.champions.get(ck) if (db is not None and getattr(db, "champions", None)) else None
        return int(ch.cost) if ch else 1

    ranked: List[Tuple[float, str]] = []
    seen: Set[str] = set()

    if isinstance(raw_us, dict):
        items_iter: List[Tuple[str, Any]] = list(raw_us.items())
    elif isinstance(raw_us, (list, tuple)):
        items_iter = [
            (str(e.get("unit") or e.get("champ_key") or e.get("key") or ""), e)
            for e in raw_us
            if isinstance(e, dict)
        ]
    else:
        return []

    for raw_ck, stats in items_iter:
        ck = normalize_champ_key(str(raw_ck))
        if not ck or ck == "unknown" or ck in seen or _unit_cost(ck) > cost_cap:
            continue
        rate = 0.0
        if isinstance(stats, (int, float)):
            rate = float(stats)
        elif isinstance(stats, dict):
            raw_r = (
                stats.get("star3_rate")
                if stats.get("star3_rate") is not None
                else (
                    stats.get("star_3_rate")
                    if stats.get("star_3_rate") is not None
                    else stats.get("tier3_rate")
                )
            )
            if raw_r is not None:
                try:
                    rate = float(raw_r)
                except (TypeError, ValueError):
                    rate = 0.0
            elif isinstance(stats.get("tiers"), (list, tuple)):
                for t_row in stats["tiers"]:
                    if isinstance(t_row, dict):
                        try:
                            if int(t_row.get("tier") or 0) >= 3:
                                rate += float(t_row.get("pcnt") or 0.0)
                        except (TypeError, ValueError):
                            pass
        if rate >= threshold:
            seen.add(ck)
            ranked.append((rate, ck))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return [ck for _, ck in ranked]

UNIQUE_PER_CHAMP_ITEMS: Set[str] = {
    normalize_item_key(x)
    for x in getattr(
        _gc,
        "UNIQUE_PER_CHAMP_ITEMS",
        (
            "sunfirecape",
            "morellonomicon",
            "bluebuff",
            "guardianangel",
            "thiefsgloves",
            "quicksilver",
            "ionicspark",
            "spectralgauntlet",
            "lastwhisper",
            "voidstaff",
            "redbuff",
        ),
    )
    if normalize_item_key(x)
}


def _build_debuff_item_map(raw: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, str):
                nk = normalize_item_key(k)
                if nk:
                    out[nk] = v.lower().strip()
            else:
                grp = str(k).lower().strip()
                for item in (v or []):
                    nk = normalize_item_key(str(item))
                    if nk:
                        out[nk] = grp
    return out


_ITEM_TO_DEBUFF_GROUP: Dict[str, str] = _build_debuff_item_map(
    getattr(
        _gc,
        "BOARD_DEBUFF_GROUPS",
        {
            "burn": ("sunfirecape", "morellonomicon", "redbuff"),
            "shred": ("ionicspark", "voidstaff"),
            "sunder": ("spectralgauntlet", "lastwhisper"),
        },
    )
)
RANGE_EXTENDER_ITEMS: Set[str] = {
    normalize_item_key(x)
    for x in getattr(_gc, "RANGE_EXTENDER_ITEMS", ("snipersfocus", "rapidfirecannon", "fishbones"))
    if normalize_item_key(x)
}
TACTICIAN_ITEMS: Set[str] = {
    normalize_item_key(x)
    for x in getattr(_gc, "TACTICIAN_ITEMS", ("tacticianscrown", "tacticianscape", "tacticiansshield"))
    if normalize_item_key(x)
}
PANDORA_PANIC_HP: int = int(getattr(_gc, "PANDORA_PANIC_HP", 25))
CRAFTABLE_EMBLEM_RECIPES: Dict[Any, Any] = dict(getattr(_gc, "CRAFTABLE_EMBLEM_RECIPES", {}) or {})
is_non_equippable_special_item = getattr(_gc, "is_non_equippable_special_item", lambda _k: False)
_EXTRA_CONSUMABLE_KEYS: Set[str] = {"scissorsalvager", "luckyitemchest", "radiantluckyitemchest"}
_ALL_CONSUMABLE_KEYS: Set[str] = set(CONSUMABLE_KEYS) | _EXTRA_CONSUMABLE_KEYS

_EMBLEM_ASCII_KEYWORDS: Tuple[str, ...] = (
    "emblem",
    "crest",
    "crown",
    "circlet",
    "huy hieu",
    "vuong mien",
    "vong tron",
)
_VI_AN_EMBLEM_RE = re.compile(r"(?:^|\s)ấn(?:\s|$)")


def _is_emblem_augment(aug: AugmentInfo) -> bool:
    """Accurately detect Emblem/Crest/Crown/Circlet augments without Vietnamese unaccented 'an ' false positives."""
    comb_ascii = strip_accents(f"{aug.api_name} {aug.name} {aug.en_name}").lower()
    if (
        "cursedcrown" in comb_ascii
        or "vuong mien hac hoa" in comb_ascii
        or "tacticianscrown" in comb_ascii
        or "vuong mien chien thuat" in comb_ascii
    ):
        return False
    if bool(getattr(aug, "grants_emblem", False)):
        return True
    if any(k in comb_ascii for k in _EMBLEM_ASCII_KEYWORDS):
        return True
    if _VI_AN_EMBLEM_RE.search((aug.name or "").lower()):
        return True
    return False


def parse_stage(stage_str: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$", str(stage_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def clean_ocr_vi(raw: str) -> str:
    """Normalize Vietnamese OCR text and fix common digit-for-letter errors ('3'->'a', '0'->'o', '1'->'i')."""
    s = (raw or "").strip()
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])3(?=[A-Za-zÀ-ỹ\s]|$)", "a", s)
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])0(?=[A-Za-zÀ-ỹ\s]|$)", "o", s)
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])1(?=[A-Za-zÀ-ỹ\s]|$)", "i", s)
    return strip_accents(s).lower()


def breaks_interest(gold: int, spend: int, cap: int = 50) -> bool:
    """Return True if spending `spend` gold drops below a 10g interest threshold (up to `cap`)."""
    if cap <= 0 or spend <= 0:
        return False
    cur_bracket = min(cap, max(0, int(gold))) // 10
    after_bracket = min(cap, max(0, int(gold) - int(spend))) // 10
    return after_bracket < cur_bracket


def infer_play_style(
    champs: List[str],
    target_comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    override: str = "auto",
    hero_augment_champ: str = "",
) -> Tuple[str, List[str]]:
    """Infer effective play style ('lvl 5'|'lvl 6'|'lvl 7'|'Fast 8'|'Fast 9') and 3★ star_targets."""
    def _cost(ck: str) -> int:
        ch = db.champions.get(ck) if (db is not None and getattr(db, "champions", None)) else None
        return int(ch.cost) if ch else 1

    ov_clean = str(override or "").strip()
    is_forced_override = bool(ov_clean and ov_clean.lower() != "auto")
    hero_ck = normalize_champ_key(hero_augment_champ) if hero_augment_champ else ""
    if is_forced_override:
        effective_play_style = ov_clean
    else:
        comp_ps = (target_comp.play_style or "").strip() if target_comp is not None else ""
        if target_comp is not None and comp_ps.lower() not in ("", "custom", "auto"):
            effective_play_style = comp_ps
        else:
            raw_source = champs if champs else (target_comp.champs if target_comp else [])
            clean_champs: List[str] = []
            for c in (raw_source or []):
                nc = normalize_champ_key(c)
                if nc and nc not in clean_champs:
                    clean_champs.append(nc)
            if clean_champs:
                costs = [_cost(c) for c in clean_champs]
                c1 = sum(1 for x in costs if x == 1)
                c2 = sum(1 for x in costs if x == 2)
                c3 = sum(1 for x in costs if x == 3)
                c4 = sum(1 for x in costs if x == 4)
                c5 = sum(1 for x in costs if x >= 5)
                if c5 >= 3:
                    effective_play_style = "Fast 9"
                elif c1 >= 3 and (c4 + c5) <= 1:
                    effective_play_style = "lvl 5"
                elif c2 >= 2 and c5 == 0 and c4 <= 1:
                    effective_play_style = "lvl 6"
                elif c3 >= 2 and c5 == 0 and c4 <= 1:
                    effective_play_style = "lvl 7"
                else:
                    effective_play_style = "Fast 8"
            else:
                effective_play_style = "Fast 8"
        if hero_ck:
            h_cost = _cost(hero_ck)
            ps_cur_low = effective_play_style.lower()
            if h_cost == 1 and not ("lvl 5" in ps_cur_low or "lv5" in ps_cur_low or "lv 5" in ps_cur_low):
                effective_play_style = "lvl 5"
            elif h_cost == 2 and not ("lvl 6" in ps_cur_low or "lv6" in ps_cur_low or "lv 6" in ps_cur_low):
                effective_play_style = "lvl 6"

    ps_low = effective_play_style.lower()
    roll_cost = (
        1 if ("lvl 5" in ps_low or "lv5" in ps_low or "lv 5" in ps_low)
        else (
            2 if ("lvl 6" in ps_low or "lv6" in ps_low or "lv 6" in ps_low)
            else (3 if ("lvl 7" in ps_low or "lv7" in ps_low or "lv 7" in ps_low) else 0)
        )
    )

    raw_stars = (
        (getattr(target_comp, "star_targets", None) or getattr(target_comp, "stars", None) or [])
        if target_comp is not None
        else []
    )
    star_targets: List[str] = []
    for s in raw_stars:
        ns = normalize_champ_key(s)
        if ns and ns not in star_targets:
            star_targets.append(ns)

    if roll_cost in (1, 2, 3):
        star_targets = [s for s in star_targets if _cost(s) <= 3]
        has_roll_cost_star = any(_cost(s) == roll_cost for s in star_targets)
        if is_forced_override or not has_roll_cost_star:
            pool_champs: List[str] = []
            for src in (champs or [], (target_comp.champs if target_comp else []) or []):
                for c in src:
                    nc = normalize_champ_key(c)
                    if nc and nc not in pool_champs:
                        pool_champs.append(nc)
            comp_item_holders = {
                normalize_champ_key(k)
                for k, v in ((target_comp.items if target_comp else {}) or {}).items()
                if normalize_champ_key(k) and v
            }
            tier_cands = [ck for ck in pool_champs if _cost(ck) == roll_cost]
            tier_cands.sort(key=lambda ck: (1 if ck in comp_item_holders else 0), reverse=True)
            if is_forced_override and tier_cands:
                merged: List[str] = list(tier_cands[:3])
                for s in star_targets:
                    if s not in merged:
                        merged.append(s)
                star_targets = merged[:3] if not has_roll_cost_star else merged
            else:
                added = 0
                for ck in tier_cands:
                    if ck not in star_targets:
                        star_targets.append(ck)
                        added += 1
                        if added >= 3 or len(star_targets) >= 3:
                            break
            if not star_targets:
                le3 = [ck for ck in pool_champs if _cost(ck) <= 3]
                le3.sort(
                    key=lambda ck: (1 if ck in comp_item_holders else 0, -abs(_cost(ck) - roll_cost), _cost(ck)),
                    reverse=True,
                )
                star_targets = le3[:3]
        if hero_ck and _cost(hero_ck) <= 3:
            star_targets = [hero_ck] + [s for s in star_targets if s != hero_ck]

    return effective_play_style, star_targets


def is_board_stabilized(
    state_dict: Dict[str, Any],
    target_comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    overall_win_chance: float = 50.0,
    play_style_override: str = "auto",
    target_champs: Optional[List[str]] = None,
    step_guide: Optional[Any] = None,
) -> bool:
    """Detect whether the current board has stabilized enough to stop rolling and push the next level."""
    if not state_dict:
        return False
    ov_clean = str(play_style_override or "").strip()
    has_override = bool(ov_clean and ov_clean.lower() != "auto")
    if target_comp is None and not target_champs and not has_override:
        return False
    board = state_dict.get("board") or {}
    bench = state_dict.get("bench") or {}
    if not board:
        return False

    level = max(1, int(state_dict.get("level") or 1))
    hp = int(state_dict.get("hp") if state_dict.get("hp") is not None else 100)
    st_tuple = parse_stage(str(state_dict.get("stage") or "2-1")) or (2, 1)
    stage_num, _round_num = st_tuple
    eff_champs = (
        list(target_champs)
        if target_champs is not None
        else list((target_comp.champs if target_comp else []) or state_dict.get("target_champs") or [])
    )
    eff_ps, inferred_stars = infer_play_style(eff_champs, target_comp, db, override=play_style_override)
    ps = (eff_ps or "Fast 8").lower()

    def _cost(ck: str) -> int:
        ch = db.champions.get(ck) if (db is not None and getattr(db, "champions", None)) else None
        return int(ch.cost) if ch else 1

    # Collect max star, copy counts & 3★ total across board + bench
    board_units = list(board.values())
    board_max_star: Dict[str, int] = {}
    all_copies: Counter[str] = Counter()
    count_3star = 0
    for u in board_units:
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            st_u = max(1, int(u.get("star", 1) or 1))
            board_max_star[uk] = max(board_max_star.get(uk, 0), st_u)
            all_copies[uk] += (9 if st_u >= 3 else (3 if st_u == 2 else 1))
            if st_u >= 3:
                count_3star += 1

    all_max_star = dict(board_max_star)
    for u in bench.values():
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            st_u = max(1, int(u.get("star", 1) or 1))
            all_max_star[uk] = max(all_max_star.get(uk, 0), st_u)
            all_copies[uk] += (9 if st_u >= 3 else (3 if st_u == 2 else 1))
            if st_u >= 3:
                count_3star += 1

    bp = _lookup_tier_s_blueprint(target_comp) or {}
    ckey = _comp_cluster_key(target_comp, step_guide)
    dual_levels: Set[int] = set()
    raw_sg_dual = _sg_attr(step_guide, "dual_roll_levels", None)
    if isinstance(raw_sg_dual, (list, tuple, set)):
        for lv_x in raw_sg_dual:
            try:
                dual_levels.add(int(lv_x))
            except (TypeError, ValueError):
                pass
    elif bp.get("dual_roll_split") and isinstance(bp.get("roll_levels"), (list, tuple, set)):
        for lv_x in bp["roll_levels"]:
            try:
                dual_levels.add(int(lv_x))
            except (TypeError, ValueError):
                pass

    require_superstar = (
        ckey == "431005"
        or bool(bp.get("require_superstar_4x3star", False))
        or bool(_sg_attr(step_guide, "require_superstar_4x3star", False))
    )
    is_dual_6_7 = (ckey == "431010") or (6 in dual_levels and 7 in dual_levels)

    # Slow-roll comps (lvl 5 / 6 / 7): Tier S multi-3★ / dual-roll rules + MetaTFT unit_stats fallback
    is_slow_roll = (
        any(f"lvl {tl}" in ps or f"lv{tl}" in ps or f"lv {tl}" in ps for tl in (5, 6, 7))
        or require_superstar
        or is_dual_6_7
    )
    if is_slow_roll:
        # 1) Bodyguard Jax Superstar (431005 / require_superstar_4x3star): >=4 total 3★ + core trio (jax, seraphine, nasus)
        #    Respects step_guide overrides (e.g. missed-Seraphine Renata escape: 3× 3★ on jax/nasus/lillia).
        if require_superstar:
            if hp <= 28 and stage_num >= 5 and count_3star >= 3:
                return True
            sg_mand = _sg_attr(step_guide, "mandatory_3stars", None)
            raw_trio = (
                sg_mand
                if (isinstance(sg_mand, (list, tuple, set)) and len(sg_mand) > 0)
                else (bp.get("mandatory_3stars") or bp.get("mandatory_3star") or ("jax", "seraphine", "nasus"))
            )
            core_trio = [normalize_champ_key(c) for c in raw_trio if normalize_champ_key(c)] or [
                "jax",
                "seraphine",
                "nasus",
            ]
            sg_min = _sg_attr(step_guide, "min_3star_count", None)
            if sg_min is not None and int(sg_min or 0) > 0:
                min_3s = int(sg_min)
            else:
                min_3s = max(4, int(bp.get("min_3star_count", 4) or 4))
            return count_3star >= min_3s and all(all_max_star.get(ck, 0) >= 3 for ck in core_trio)

        # 2) Juggernaut Ashe (431000): ALL 3 mandatory 2-cost carries (ashe, annie, lulu) at 3★
        #    with Stage 4-5 (unowned/locked Lulu) & Stage 5-1 (Ashe 3★ + Annie 3★) escape valves!
        if ckey == "431000":
            if hp <= 28 and stage_num >= 5 and count_3star >= 2:
                return True
            ashe_annie_3 = all_max_star.get("ashe", 0) >= 3 and all_max_star.get("annie", 0) >= 3
            if st_tuple >= (5, 1) and ashe_annie_3:
                return True
            unlocked_or_owned_431 = set(all_max_star.keys()) | {
                normalize_champ_key(str(u))
                for u in (state_dict.get("unlocked_champs") or ())
                if normalize_champ_key(str(u))
            }
            if st_tuple >= (4, 5) and "lulu" not in unlocked_or_owned_431 and ashe_annie_3:
                return True
            raw_mand = bp.get("mandatory_3stars") or bp.get("mandatory_3star") or ("ashe", "annie", "lulu")
            mand_ashe = [normalize_champ_key(c) for c in raw_mand if normalize_champ_key(c)] or [
                "ashe",
                "annie",
                "lulu",
            ]
            return all(all_max_star.get(ck, 0) >= 3 for ck in mand_ashe)

        # 3) Renegade Qiyana (431010 — Dual-Level Lv6 -> Lv7 Reroll)
        if is_dual_6_7:
            raw_lv6 = bp.get("lvl6_3stars") or bp.get("lv6_mandatory_3star") or ("qiyana", "gragas")
            lv6_targets = [normalize_champ_key(c) for c in raw_lv6 if normalize_champ_key(c)] or ["qiyana", "gragas"]
            if level <= 6:
                if all(all_max_star.get(ck, 0) >= 3 for ck in lv6_targets):
                    return True
                return all_max_star.get(lv6_targets[0], 0) >= 3 and st_tuple >= (4, 5)
            # Lv7+ (Lv7 -> Lv8 push): require Evelynn 3★ (+ Ekko 3★ if >=6 copies held) OR Stage >= 5-5 / HP <= 30
            if st_tuple >= (5, 5) or hp <= 30:
                return True
            raw_lv7 = bp.get("lvl7_3stars") or bp.get("lv7_mandatory_3star") or ("evelynn", "ekko")
            lv7_list = [normalize_champ_key(c) for c in raw_lv7 if normalize_champ_key(c)] or ["evelynn", "ekko"]
            lv7_main = lv7_list[0]
            lv7_opt = lv7_list[1] if len(lv7_list) > 1 else "ekko"
            if all_max_star.get(lv7_main, 0) < 3:
                return False
            if lv7_opt and all_copies.get(lv7_opt, 0) >= 6 and all_max_star.get(lv7_opt, 0) < 3:
                return False
            return True

        # 4) General MetaTFT unit_stats fallback (star3_rate >= 0.65)
        us_mandatory = _extract_mandatory_3star_from_unit_stats(target_comp, db, cost_cap=3, threshold=0.65)
        if us_mandatory:
            if len(us_mandatory) >= 3 and hp <= 28 and stage_num >= 5 and count_3star >= len(us_mandatory) - 1:
                return True
            return all(all_max_star.get(ck, 0) >= 3 for ck in us_mandatory)

        primary_carries: List[str] = [
            normalize_champ_key(c)
            for c in inferred_stars
            if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
        ][:2]
        if not primary_carries and target_comp is not None:
            item_carries = [
                normalize_champ_key(k)
                for k in (target_comp.items or {}).keys()
                if normalize_champ_key(k) and _cost(normalize_champ_key(k)) <= 3
            ]
            primary_carries = item_carries[:2]
        if not primary_carries:
            low_champs = [
                normalize_champ_key(c)
                for c in eff_champs
                if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
            ]
            low_champs.sort(key=_cost, reverse=True)
            primary_carries = low_champs[:2]
        if not primary_carries:
            # If user/runner auto-removed completed 3★ low-cost carries from target_champs, check existing 3★ <=3g unit
            if target_champs is not None:
                return any(st >= 3 and _cost(ck) <= 3 for ck, st in all_max_star.items())
            return False
        return all(all_max_star.get(ck, 0) >= 3 for ck in primary_carries)

    # Fast 8 / Fast 9 / Standard comps: stabilized only at Lv8+
    if target_comp is None and not eff_champs:
        return False
    if level < 8:
        return False

    comp_champs_src = eff_champs or (list(target_comp.champs or []) if target_comp else [])
    item_carry_keys: List[str] = []
    if target_comp is not None:
        for k in (target_comp.items or {}).keys():
            nk = normalize_champ_key(k)
            if nk and nk not in item_carry_keys:
                item_carry_keys.append(nk)
        if level == 8 and "9" not in ps:
            item_carry_keys.sort(key=lambda ck: (1 if _cost(ck) <= 4 else 0, _cost(ck)), reverse=True)
        else:
            item_carry_keys.sort(key=_cost, reverse=True)
    core_carries: List[str] = item_carry_keys[:2]
    if len(core_carries) < 2:
        cand_le4 = [
            normalize_champ_key(c)
            for c in comp_champs_src
            if normalize_champ_key(c) and normalize_champ_key(c) not in core_carries and _cost(normalize_champ_key(c)) <= 4
        ]
        cand_le4.sort(key=_cost, reverse=True)
        for ck in cand_le4:
            core_carries.append(ck)
            if len(core_carries) >= 2:
                break
    if not core_carries:
        all_c = [normalize_champ_key(c) for c in comp_champs_src if normalize_champ_key(c)]
        all_c.sort(key=_cost, reverse=True)
        core_carries = all_c[:2]

    carries_2star = sum(1 for ck in core_carries if board_max_star.get(ck, 0) >= 2)
    board_2star_ratio = sum(1 for u in board_units if int(u.get("star", 1)) >= 2) / float(max(1, len(board_units)))
    target_set = {normalize_champ_key(c) for c in comp_champs_src if c}
    on_board_targets = len(set(board_max_star.keys()) & target_set)
    target_cov = on_board_targets / float(max(1, min(len(target_set), level)))

    hp_ok = (hp >= 42) or (hp >= 30 and float(overall_win_chance) >= 56.0)
    power_ok = (
        (carries_2star >= 2 and board_2star_ratio >= 0.625)
        or (carries_2star >= 1 and board_2star_ratio >= 0.625 and target_cov >= 0.70)
    )
    return bool(hp_ok and power_ok)


# ---------------------------------------------------------------------------
# 1. Augment Directives (Set 19 canonical tokens, Hero Augments & active rules)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _canonical_token_cached(raw_s: str) -> str:
    s = strip_accents(raw_s).lower().strip()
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


def _canonical_token(raw: str) -> str:
    """Normalize VI/EN/Riot DA_* / TFT19_Augment_* identifiers into a canonical matching token."""
    if not raw:
        return ""
    return _canonical_token_cached(raw if isinstance(raw, str) else str(raw))


def _stage_bucket(stage: str) -> str:
    st = parse_stage(stage) or (2, 1)
    if st[0] <= 2:
        return "2-1"
    if st[0] == 3:
        return "3-2"
    return "4-2"


SET19_HERO_AUGMENT_MAP: Dict[str, str] = {
    # Annie
    "annie19heroaugment": "annie",
    "tibbersicantseethestage": "annie",
    "tibberstoikhongthenhinthaysankhau": "annie",
    # Elise
    "elise19heroaugment": "elise",
    "bitemarks": "elise",
    "vetcan": "elise",
    # Kennen
    "kennen19heroaugment": "kennen",
    "heselectric": "kennen",
    "anhchangsamset": "kennen",
    # Lillia
    "lillia19heroaugment": "lillia",
    "dancinnprancin": "lillia",
    "nhaymuatungtang": "lillia",
    # Olaf
    "olaf19heroaugment": "olaf",
    "axecrescendo": "olaf",
    "riukhuctotdinh": "olaf",
    # Renekton
    "renekton19heroaugment": "renekton",
    "lifeguardonduty": "renekton",
    "cuuhosansang": "renekton",
    # Sett
    "sett19heroaugment": "sett",
    "punchline": "sett",
    "cuchot": "sett",
}


def _detect_hero_champ_from_tokens(tokens: Set[str], aug: Optional[AugmentInfo] = None) -> str:
    if aug is not None:
        hc = normalize_champ_key(str(getattr(aug, "hero_champ", "") or ""))
        if hc:
            return hc
    for tok in tokens:
        if tok in SET19_HERO_AUGMENT_MAP:
            return SET19_HERO_AUGMENT_MAP[tok]
        m = re.match(r"^([a-z]+)\d*heroaugment$", tok)
        if m:
            ck = normalize_champ_key(m.group(1))
            if ck:
                return ck
    return ""


def _resolve_augment_from_db(
    db: Optional[MetaTFTDatabase],
    raw: str,
    stage: str = "",
    rarity: str = "",
) -> Optional[AugmentInfo]:
    """Resolve VI/EN/Riot augment string to AugmentInfo using exact display-name check + Builder A's catalog."""
    text = str(raw or "").strip()
    if db is None or not text:
        return None
    augs = getattr(db, "augments", None) or []
    raw_low = strip_accents(text).lower().strip()
    st_b = _stage_bucket(stage) if stage else ""
    rar_low = rarity.strip().lower() if rarity else ""

    # Exact display-name match first for human-readable VI/EN strings (prevents 'Investment Strategy' -> DA_InvestmentStrategy II collision!)
    if not re.match(r"^(?:da_|tft\d*_)", raw_low):
        disp_hits = [
            a for a in augs
            if raw_low == strip_accents(a.name).lower().strip()
            or raw_low == strip_accents(a.en_name).lower().strip()
        ]
        if disp_hits:
            if len(disp_hits) == 1:
                return disp_hits[0]
            disp_hits.sort(
                key=lambda a: (
                    1 if (rar_low and a.tier.lower() == rar_low) else 0,
                    1 if (st_b and st_b in (getattr(a, "rounds", None) or [])) else 0,
                ),
                reverse=True,
            )
            return disp_hits[0]

    resolver = getattr(db, "resolve_augment", None)
    if callable(resolver):
        try:
            hit = resolver(text, stage=stage, rarity=rarity)
            if hit is not None:
                return hit
        except TypeError:
            try:
                hit = resolver(text)
                if hit is not None:
                    return hit
            except Exception:
                pass
        except Exception:
            pass
    catalog = getattr(db, "augment_catalog", None)
    if catalog is not None and callable(getattr(catalog, "resolve", None)):
        try:
            hit = catalog.resolve(text, stage=stage, tier=rarity)
            if hit is not None:
                return hit
        except TypeError:
            try:
                hit = catalog.resolve(text)
                if hit is not None:
                    return hit
            except Exception:
                pass
        except Exception:
            pass

    exact_hits: List[AugmentInfo] = []
    for a in augs:
        if (
            raw_low == strip_accents(a.api_name).lower().strip()
            or raw_low == strip_accents(a.name).lower().strip()
            or raw_low == strip_accents(a.en_name).lower().strip()
        ):
            exact_hits.append(a)
    if exact_hits:
        if len(exact_hits) == 1:
            return exact_hits[0]
        exact_hits.sort(
            key=lambda a: (
                1 if (rar_low and a.tier.lower() == rar_low) else 0,
                1 if (st_b and st_b in (getattr(a, "rounds", None) or [])) else 0,
            ),
            reverse=True,
        )
        return exact_hits[0]

    q_tok = _canonical_token(text)
    if not q_tok:
        return None
    tok_hits: List[AugmentInfo] = []
    for a in augs:
        a_toks = {_canonical_token(a.api_name), _canonical_token(a.name), _canonical_token(a.en_name)}
        if q_tok in a_toks:
            tok_hits.append(a)
    if tok_hits:
        tok_hits.sort(
            key=lambda a: (
                1 if (rar_low and a.tier.lower() == rar_low) else 0,
                1 if (st_b and st_b in (getattr(a, "rounds", None) or [])) else 0,
            ),
            reverse=True,
        )
        return tok_hits[0]
    return None


@dataclass
class AugmentDirectives:
    interest_cap: int = 50
    free_roll_gold_cap: int = 0          # 80 for DA_InvestedPlus / DA_InvestedPlusPlus
    bench_mode: str = "normal"           # 'normal' | 'clear' (Thông Thoáng) | 'cluttered' (Bừa Bộn)
    fast_level: bool = False
    can_buy_xp: bool = True              # False for March of Progress (Tiến Hóa Tự Nhiên)
    xp_cost: int = 4                     # 3 for DA_UpwardMobility
    xp_bonus_per_buy: int = 0            # 2 for DA_LevelUp
    free_roll_each_round: bool = False
    prismatic_ticket: bool = False       # DA_PrismaticTicket (45% free-roll proc after rolling, NOT guaranteed 1st free roll)
    lower_roll_floor: bool = False
    pandora_items: bool = False
    pandora_box: bool = False            # True for DA_PandorasBox (Supercombobulator / Bất Ngờ Siêu Cấp)
    protect_right_bench_slots: int = 0   # 3 for DA_PandorasBench
    slam_all_items: bool = False         # True for DA_Slammin / DA_SlamminPlus
    salvage_bin: bool = False            # True for DA_SalvageBin / DA_SalvageBinPlus
    lucky_gloves: bool = False
    thief_gloves_priority: bool = False  # True for DA_LuckyGloves*
    cooking_pot: bool = False            # True for DA_CookingPot (Nồi Nấu Ăn)
    lock_board_units: bool = False       # True for DA_NoScoutNoPivot
    double_trouble: bool = False         # True for DA_DoubleTrouble
    golden_egg_active: bool = False      # True for DA_GoldenEgg
    golden_dragon: bool = False          # True for The Golden Dragon
    solo_leveling: bool = False          # True for Solo Leveling (Tôi Thăng Cấp Một Mình)
    built_different: bool = False        # True for Built Different (Khác Biệt)
    twin_guardians: bool = False         # True for Twin Guardians
    its_me_baby: bool = False            # True for It's Me Baby
    group_hug: bool = False              # True for Group Hug / Unified Resistance
    exiles: bool = False                 # True for Exiles (Lưu Đày)
    bonus_team_size: int = 0
    hero_augment_champ: str = ""         # e.g. 'annie'|'elise'|'kennen'|'lillia'|'olaf'|'renekton'|'sett'
    granted_emblem_traits: List[str] = field(default_factory=list)
    # Set 19 Positioning directives
    pos_tags: Set[str] = field(default_factory=set)
    boxing_lessons: bool = False         # DA_BoxingLessons / Tập Chịu Đòn
    hold_the_line: bool = False          # DA_HoldTheLine / Giữ Vững Hàng Ngũ
    glass_cannon: bool = False           # DA_GlassCannon* / Lấy Công Bù Thủ
    strange_duet: bool = False           # DA_DangerousDuet* / Song Ca Kỳ Lạ
    solo_plate: bool = False             # DA_SoloPlate / Khiên Đơn Đấu
    submit_to_pit: bool = False          # DA_SubmitToThePit / Quy Phục Đấu Trường
    exiles_isolated: bool = False        # Legacy Exiles / Kẻ Lưu Đày (synced with exiles)

    def __post_init__(self) -> None:
        if self.exiles or self.exiles_isolated:
            self.exiles = True
            self.exiles_isolated = True

    @property
    def has_positioning_override(self) -> bool:
        """Return True if any Set 19 positioning augment directive or positioning tag is active."""
        return bool(
            self.pos_tags
            or self.boxing_lessons
            or self.hold_the_line
            or self.glass_cannon
            or self.group_hug
            or self.strange_duet
            or self.twin_guardians
            or self.solo_plate
            or self.its_me_baby
            or self.submit_to_pit
            or self.solo_leveling
            or self.exiles
            or self.exiles_isolated
            or self.cooking_pot
        )

    @classmethod
    def from_augments(
        cls,
        picked: List[str],
        equipped_items: Optional[Any] = None,
        db: Optional[MetaTFTDatabase] = None,
        item_bench: Optional[Sequence[Any]] = None,
    ) -> "AugmentDirectives":
        d = cls()
        # 1) Count equipped & bench Tactician's Crown / Cape / Shield (+1 team size each)
        tactician_keys = TACTICIAN_ITEMS
        equipped_crown_unmatched = 0
        if isinstance(equipped_items, dict):
            for k, cnt in equipped_items.items():
                nk = normalize_item_key(str(k))
                if nk in tactician_keys:
                    c = max(0, int(cnt or 0))
                    d.bonus_team_size += c
                    if nk == "tacticianscrown":
                        equipped_crown_unmatched += c
        elif equipped_items:
            for item in equipped_items:
                nk = normalize_item_key(str(item))
                if nk in tactician_keys:
                    d.bonus_team_size += 1
                    if nk == "tacticianscrown":
                        equipped_crown_unmatched += 1
        if item_bench:
            for entry in item_bench:
                raw_k = entry.get("key", "") if isinstance(entry, dict) else str(entry or "")
                nk = normalize_item_key(str(raw_k))
                if nk in tactician_keys:
                    d.bonus_team_size += 1
                    if nk == "tacticianscrown":
                        equipped_crown_unmatched += 1

        # 2) Deduplicate picked augments canonically so VI name + Riot API ID never double-count!
        seen_canon: Set[str] = set()
        no_interest = False
        max_interest = 50
        emblem_traits_seen: Set[str] = set()

        for raw in (picked or []):
            raw_s = str(raw or "").strip()
            if not raw_s:
                continue
            aug = _resolve_augment_from_db(db, raw_s)
            raw_low = raw_s.lower()
            api_low = (aug.api_name.lower() if aug and aug.api_name else "")
            uid_low = (str(getattr(aug, "uid", "") or "").lower() if aug is not None else "")
            toks: Set[str] = {t for t in (_canonical_token(raw_s),) if t}
            if aug is not None:
                for cand_s in (aug.api_name, aug.name, aug.en_name):
                    ct = _canonical_token(cand_s)
                    if ct:
                        toks.add(ct)
            dedup_id = uid_low or api_low or (min(toks) if toks else raw_low)
            if dedup_id in seen_canon:
                continue
            seen_canon.add(dedup_id)

            # Interest cap rules (strict Set 19 accuracy!)
            if toks & {"hedgefund", "quyphongho"}:
                max_interest = max(max_interest, 100)
            # ONLY Prismatic DA_InvestmentStrategy (Investment Strategy II / Chiến Thuật Đầu Tư II) raises interest cap to 70!
            # NEVER Gold DA_InvestmentStrategyI ("Investment Strategy"), NEVER Capital Gains ("Tăng Vốn")!
            is_prismatic_inv_strat = (
                raw_low in ("da_investmentstrategy", "tft19_augment_investmentstrategy")
                or api_low in ("da_investmentstrategy", "tft19_augment_investmentstrategy")
                or bool(toks & {"investmentstrategyii", "chienthuatdautuii", "richgetricher", "richgetricher+"})
            )
            if is_prismatic_inv_strat:
                max_interest = max(max_interest, 70)
            if toks & {"hustler", "songvoi", "goinglong", "thichmorong"}:
                no_interest = True

            # Invested+ / Invested++: free shop rerolls per 10g above 50 up to 80g (NOT interest cap 70!)
            if toks & {"invested+", "invested++", "dautu+", "dautu++"}:
                d.free_roll_gold_cap = 80

            # Bench rules
            if toks & {"clearmind", "thongthoang"}:
                d.bench_mode = "clear"
                d.fast_level = True
            elif toks & {"clutteredmind", "buabon"}:
                d.bench_mode = "cluttered"
                d.fast_level = True
            if any(t.startswith(("pandorasbench", "pandorabench", "hangchopandora")) for t in toks):
                d.protect_right_bench_slots = 3

            # XP / Leveling rules
            if toks & {"marchofprogress", "tienhoatunhien"}:
                d.can_buy_xp = False
            if toks & {"upwardmobility", "daynhanhtiendo"}:
                d.xp_cost = 3
                d.fast_level = True
            if toks & {"levelup", "thangcap"}:
                d.xp_bonus_per_buy = 2
                d.fast_level = True
            if toks & {
                "patientstudy", "kiennhanhoctap",
                "birthdaypresent", "quasinhnhat",
                "shoppingspree", "tindomuasam",
                "lategamespecialist", "huongdenhoiket",
                "epicroldown", "epicrolldown", "xucxachoanhtrang",
            }:
                d.fast_level = True

            # Roll rules
            if toks & {
                "tradesector", "tradesector+", "khugiaodich", "khugiaodich+",
                "commercecore", "trungtamthuongmai",
            }:
                d.free_roll_each_round = True
            if toks & {"prismaticticket", "vekimcuong", "goldenticket"}:
                d.prismatic_ticket = True
                d.lower_roll_floor = True

            # Item & Pandora rules
            if any(t.startswith(("pandorasitems", "pandoraitems", "trangbipandora", "hopdopandora")) for t in toks):
                d.pandora_items = True
            if any(t.startswith(("pandorasbox", "supercombobulator", "batngosieucap")) for t in toks):
                d.pandora_box = True
            if any(t.startswith(("slammin", "hadovan")) for t in toks):
                d.slam_all_items = True
            if any(t.startswith(("salvagebin", "nhamaytaiche")) for t in toks):
                d.salvage_bin = True
            if any(t.startswith(("luckygloves", "donidonggiay")) for t in toks):
                d.lucky_gloves = True
                d.thief_gloves_priority = True
            if any(t.startswith(("cookingpot", "noinauan")) for t in toks):
                d.cooking_pot = True

            # Board / Strategy / Positioning rules
            if toks & {"noscoutnopivot", "nhammatchoibua"}:
                d.lock_board_units = True
            if toks & {"doubletrouble", "capdoihoancanh"}:
                d.double_trouble = True
            if toks & {"goldenegg", "thegoldenegg", "rongdetrungvang"}:
                d.golden_egg_active = True
            if toks & {"thegoldendragon", "goldendragon", "kimlong"}:
                d.golden_dragon = True
            if toks & {
                "builtdifferent", "builtdifferenti", "builtdifferentii", "builtdifferentiii",
                "khacbiet", "khacbieti", "khacbietii", "khacbietiii",
            }:
                d.built_different = True

            # Set 19 Positioning tags & canonical rules
            if aug is not None:
                pt = str(getattr(aug, "positioning_tag", "") or "").strip().lower()
                if pt:
                    d.pos_tags.add(pt)
                for tag_s in (getattr(aug, "tags", None) or []):
                    if isinstance(tag_s, str) and tag_s.startswith("Augment.Category.Positioning."):
                        sub_pt = tag_s.split(".")[-1].strip().lower()
                        if sub_pt:
                            d.pos_tags.add(sub_pt)

            if any(t.startswith(("boxinglessons", "tapchiudon")) for t in toks):
                d.boxing_lessons = True
                d.pos_tags.add("line")
            if any(t.startswith(("holdtheline", "giuvunghangngu")) for t in toks):
                d.hold_the_line = True
                d.pos_tags.add("line")
            if any(t.startswith(("glasscannon", "laycongbuthu")) for t in toks):
                d.glass_cannon = True
                d.pos_tags.add("line")
            if any(
                t.startswith((
                    "chaliceofpower", "cocsucmanh",
                    "zekesherald", "tubaozeke",
                    "infinityprotection", "baohovotan",
                ))
                for t in toks
            ):
                d.pos_tags.add("line")
            if any(t.startswith(("randuinsomen", "khienbangranduin")) for t in toks):
                d.pos_tags.add("clump")
            if (
                toks & {
                    "grouphug", "grouphugi", "grouphugii",
                    "unifiedresistance", "unifiedresistancei", "unifiedresistanceii",
                }
                or any(t.startswith(("grouphug", "omtapthe", "unifiedresistance")) for t in toks)
            ):
                d.group_hug = True
                d.pos_tags.add("clump")
            if any(t.startswith(("dangerousduet", "strangeduet", "songcakyla")) for t in toks):
                d.strange_duet = True
                d.pos_tags.add("pair")
            if any(t.startswith(("twinguardian", "songve")) for t in toks):
                d.twin_guardians = True
            if any(t.startswith(("soloplate", "khiendondau")) for t in toks):
                d.solo_plate = True
            if any(t.startswith(("itsmebaby", "lataday")) for t in toks):
                d.its_me_baby = True
            if any(t.startswith(("submittothepit", "quyphucdautruong")) for t in toks):
                d.submit_to_pit = True
            if any(t.startswith(("sololeveling", "toithangcapmotminh")) for t in toks):
                d.solo_leveling = True
            if (
                toks & {"exile", "exiles", "exilesi", "exilesii", "luuday", "luudayi", "luudayii"}
                or any(t.startswith(("exiles", "keluuday", "luuday")) for t in toks)
            ):
                d.exiles = True
                d.exiles_isolated = True

            # Team size bonuses (NEVER triggered by esports lore text in descriptions!)
            if toks & {"cursedcrown", "vuongmienhachoa"}:
                d.bonus_team_size += 2
            if toks & {"newrecruit", "tanbinh"}:
                d.bonus_team_size += 1
            if toks & {"royalties", "tienbanquyen", "tacticianscrown", "vuongmienchienthuat"}:
                if equipped_crown_unmatched > 0:
                    equipped_crown_unmatched -= 1
                else:
                    d.bonus_team_size += 1

            # Set 19 Hero Augments
            hero_ck = _detect_hero_champ_from_tokens(toks, aug=aug)
            if hero_ck and not d.hero_augment_champ:
                d.hero_augment_champ = hero_ck

            # Granted emblem traits (strict emblem check without unaccented 'an ' false positives!)
            if aug is not None and aug.traits:
                is_emb = _is_emblem_augment(aug)
                if is_emb and not (toks & {"cursedcrown", "vuongmienhachoa", "tacticianscrown"}):
                    for tr in aug.traits:
                        if tr and tr not in emblem_traits_seen:
                            emblem_traits_seen.add(tr)
                            d.granted_emblem_traits.append(tr)

        d.exiles_isolated = bool(d.exiles_isolated or d.exiles)
        d.exiles = bool(d.exiles or d.exiles_isolated)
        d.interest_cap = 0 if no_interest else max_interest
        return d


def effective_eco_cap(directives: Optional[AugmentDirectives], hp: int = 100) -> int:
    """Return effective gold floor respecting Invested+/Invested++ (80g cap while healthy HP > 42)."""
    if directives is None:
        return 50
    cap = int(getattr(directives, "interest_cap", 50) or 0)
    free_roll_cap = int(getattr(directives, "free_roll_gold_cap", 0) or 0)
    if cap > 0 and int(hp) > 42:
        return max(cap, free_roll_cap)
    return cap


# ---------------------------------------------------------------------------
# 2. Challenger 5-Factor Augment Context & Augment Advisor (373 Set 19 augments)
# ---------------------------------------------------------------------------
@dataclass
class AugmentContext:
    stage: str = "2-1"
    hp: int = 100
    gold: int = 0
    level: int = 4
    streak: int = 0
    picked_augments: List[str] = field(default_factory=list)
    board_units: List[Dict[str, Any]] = field(default_factory=list)
    bench_units: List[Dict[str, Any]] = field(default_factory=list)
    item_bench: List[Dict[str, Any]] = field(default_factory=list)
    equipped_counts: Dict[str, int] = field(default_factory=dict)
    live_players: List[Any] = field(default_factory=list)
    overall_win_chance: float = 50.0
    contested_count: int = 0
    round_timer_s: Optional[int] = None
    allow_pivot: bool = True

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Optional[Dict[str, Any]],
        live_players: Optional[List[Any]] = None,
        overall_win_chance: float = 50.0,
        contested_count: int = 0,
        round_timer_s: Optional[int] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> "AugmentContext":
        sd = state_dict or {}
        raw_board = sd.get("board") or {}
        raw_bench = sd.get("bench") or {}
        board_units = list(raw_board.values()) if isinstance(raw_board, dict) else list(raw_board)
        bench_units = list(raw_bench.values()) if isinstance(raw_bench, dict) else list(raw_bench)

        if equipped_counts is not None:
            eq_map = {normalize_item_key(k): int(v) for k, v in equipped_counts.items() if normalize_item_key(k) and int(v) > 0}
        else:
            cnt: Counter[str] = Counter()
            for u in board_units + bench_units:
                if isinstance(u, dict):
                    norm_u = [normalize_item_key(x) for x in (u.get("items") or []) if normalize_item_key(x)]
                    tg = next((k for k in norm_u if k in ("thiefsgloves", "thiefsglovesradiant")), None)
                    if tg is not None:
                        cnt[tg] += 1
                    else:
                        for it in norm_u:
                            cnt[it] += 1
            eq_map = dict(cnt)

        return cls(
            stage=str(sd.get("stage") or "2-1"),
            hp=int(sd.get("hp") if sd.get("hp") is not None else 100),
            gold=int(sd.get("gold") or 0),
            level=max(1, int(sd.get("level") or 4)),
            streak=int(sd.get("streak") or 0),
            picked_augments=list(sd.get("augments") or []),
            board_units=[u for u in board_units if isinstance(u, dict)],
            bench_units=[u for u in bench_units if isinstance(u, dict)],
            item_bench=list(sd.get("item_bench") or []),
            equipped_counts=eq_map,
            live_players=list(live_players or []),
            overall_win_chance=float(overall_win_chance),
            contested_count=max(0, int(contested_count or 0)),
            round_timer_s=int(round_timer_s) if round_timer_s is not None else None,
        )


def _normalize_roman_ocr(text: str) -> str:
    """Normalize trailing Roman numerals & plus symbols for reliable OCR matching."""
    s = clean_ocr_vi(text)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\biii\b", "3", s)
    s = re.sub(r"\bii\b", "2", s)
    s = re.sub(r"\bi\b$", "1", s)
    return s


# Hard pair synergy & anti-synergy rules (canonical tokens)
_NO_INTEREST_TOKENS = {"hustler", "songvoi", "goinglong", "thichmorong"}
_INTEREST_TOKENS = {
    "hedgefund", "quyphongho", "investmentstrategy", "investmentstrategyi", "investmentstrategyii",
    "chienthuatdautu", "chienthuatdautuii", "invested+", "invested++", "dautu+", "dautu++",
    "capitalgainsi", "capitalgainsii", "tangvon", "tangvonii", "richgetricher",
}
_CLEAR_MIND_TOKENS = {"clearmind", "thongthoang"}
_CLUTTERED_MIND_TOKENS = {"clutteredmind", "buabon"}
_PANDORA_BENCH_TOKENS = {"pandorasbench", "hangchopandora"}
_LUCKY_GLOVES_TOKENS = {"luckygloves", "luckygloves+", "donidonggiay", "donidonggiay+"}
_BAND_THIEVES_TOKENS = {
    "bandofthieves", "bandofthievesii", "bandofthievesii+", "bandofthievesii++",
    "bangtrom", "bangtromii", "bangtromii+", "bangtromii++",
}
_DELAYED_RISK_TOKENS = {
    "goldenegg", "thegoldenegg", "rongdetrungvang",
    "cursedcrown", "vuongmienhachoa",
    "goinglong", "thichmorong",
    "capitalgainsi", "capitalgainsii", "tangvon", "tangvonii",
    "threestepsahead", "ditruoc3buoc",
    "sololeveling", "toithangcapmotminh",
}
_FREE_ROLL_TOKENS = {
    "tradesector", "tradesector+", "khugiaodich", "khugiaodich+",
    "prismaticticket", "vekimcuong", "shoppingspree", "tindomuasam",
}


_VI_EXCLUSIVE_CHARS: Set[str] = set(
    "ăâđơưạảãằắặẳẵầấậẩẫẹẻẽềếệểễịỉĩọỏõồốộổỗờớợởỡụủũừứựửữỳýỵỷỹ"
)


class AugmentAdvisor:
    """Challenger 5-Factor Augment Evaluator + Empirical Option-Value EV Reroll Optimizer (Set 19)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self._index_lock = threading.RLock()
        self._norm_index: List[Tuple[str, str, str, str, str, AugmentInfo]] = []
        self._pool_score_cache: Dict[Tuple[Any, ...], List[float]] = {}
        self._ev_pool_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._match_cache: Dict[Tuple[str, str, str, str], Tuple[Optional[AugmentInfo], float]] = {}
        self._exact_vi_map: Dict[str, List[AugmentInfo]] = {}
        self._exact_en_map: Dict[str, List[AugmentInfo]] = {}
        self._aug_tokens_cache: Dict[int, FrozenSet[str]] = {}
        self._aug_arch_cache: Dict[int, FrozenSet[str]] = {}
        self._aug_dl_cache: Dict[int, str] = {}
        self.rebuild_index()

    @property
    def catalog(self) -> Any:
        return getattr(self.db, "augment_catalog", None)

    def rebuild_index(self) -> None:
        with self._index_lock:
            idx: List[Tuple[str, str, str, str, str, AugmentInfo]] = []
            exact_vi: Dict[str, List[AugmentInfo]] = {}
            exact_en: Dict[str, List[AugmentInfo]] = {}
            tok_cache: Dict[int, FrozenSet[str]] = {}
            arch_cache: Dict[int, FrozenSet[str]] = {}
            dl_cache: Dict[int, str] = {}

            augs_list = list(self.db.augments)
            for a in augs_list:
                vi_n = _normalize_roman_ocr(a.name)
                en_n = _normalize_roman_ocr(a.en_name)
                vi_tok = _canonical_token(a.name)
                en_tok = _canonical_token(a.en_name)
                api_tok = _canonical_token(a.api_name)
                idx.append((vi_n, en_n, vi_tok, en_tok, api_tok, a))
                aid = id(a)
                tok_cache[aid] = frozenset(t for t in (api_tok, vi_tok, en_tok) if t)
                dl_cache[aid] = strip_accents(f"{a.name} {a.en_name} {a.desc}").lower()

            catalog = self.catalog
            cat_pool = (
                list(getattr(catalog, "selectable", None) or getattr(catalog, "all_augments", None) or [])
                if catalog is not None
                else [a for a in augs_list if not self._is_excluded_augment(a)]
            )
            for a in cat_pool:
                n_vi = getattr(a, "norm_vi", "") or (
                    _aug_normalize_ocr_text(a.name) if callable(_aug_normalize_ocr_text) else _normalize_roman_ocr(a.name)
                )
                n_en = getattr(a, "norm_en", "") or (
                    _aug_normalize_ocr_text(a.en_name) if callable(_aug_normalize_ocr_text) else _normalize_roman_ocr(a.en_name)
                )
                if n_vi:
                    exact_vi.setdefault(n_vi, []).append(a)
                if n_en:
                    exact_en.setdefault(n_en, []).append(a)

            self._norm_index = idx
            self._exact_vi_map = exact_vi
            self._exact_en_map = exact_en
            self._aug_tokens_cache = tok_cache
            self._aug_arch_cache = arch_cache
            self._aug_dl_cache = dl_cache
            self._pool_score_cache.clear()
            self._ev_pool_cache.clear()
            self._match_cache.clear()

    def _cached_aug_tokens(self, aug: AugmentInfo) -> FrozenSet[str]:
        cached = self._aug_tokens_cache.get(id(aug))
        if cached is not None:
            return cached
        return frozenset(self._aug_tokens(aug))

    def _cached_aug_dl(self, aug: AugmentInfo) -> str:
        cached = self._aug_dl_cache.get(id(aug))
        if cached is not None:
            return cached
        return strip_accents(f"{aug.name} {aug.en_name} {aug.desc}").lower()

    def _ensure_index(self) -> None:
        with self._index_lock:
            if len(self._norm_index) != len(self.db.augments):
                self.rebuild_index()

    @staticmethod
    def _is_excluded_augment(aug: AugmentInfo) -> bool:
        if getattr(aug, "is_catalog_eligible", True) is False:
            return True
        tags = getattr(aug, "tags", None) or []
        if "Augment.ExcludeFromCatalog" in tags:
            return True
        if "pyramidscheme_level" in (aug.api_name or "").lower():
            return True
        return False

    @staticmethod
    def _aug_tokens(aug: AugmentInfo) -> Set[str]:
        return {t for t in (_canonical_token(aug.api_name), _canonical_token(aug.name), _canonical_token(aug.en_name)) if t}

    def _infer_archetypes(self, aug: AugmentInfo) -> Set[str]:
        explicit = getattr(aug, "archetypes", None)
        if explicit:
            return {str(x).lower() for x in explicit if x}
        out: Set[str] = set()
        mtags = {str(t).lower() for t in (getattr(aug, "manual_tags", None) or [])}
        tags_s = " ".join(str(t) for t in (getattr(aug, "tags", None) or [])).lower()
        dl = strip_accents(f"{aug.name} {aug.en_name} {aug.desc}").lower()

        is_hero, _ = self._is_hero_aug(aug)
        if is_hero:
            out.add("hero")
        if aug.traits or "trait" in mtags or "category.trait" in tags_s or getattr(aug, "grants_emblem", False):
            out.add("trait")
        if (
            "econ" in mtags
            or "category.economic" in tags_s
            or getattr(aug, "grants_xp", False)
            or any(k in dl for k in ("vang", "gold", "loi tuc", "interest", "kinh nghiem", " xp"))
        ):
            out.add("econ")
        if (
            "reroll" in mtags
            or "category.reroll" in tags_s
            or getattr(aug, "is_reroll", False)
            or any(k in dl for k in ("doi lai", "lam moi cua hang", "reroll", "ticket", "luot doi"))
        ):
            out.add("reroll")
        if (
            "items" in mtags
            or "category.grantsitems" in tags_s
            or getattr(aug, "grants_items", False)
            or getattr(aug, "grants_artifact", False)
            or any(k in dl for k in ("trang bi", "manh", "tao tac", "anh sang", "pandora", "gang dao tac", "anvil"))
        ):
            out.add("items")
        if (
            "combat" in mtags
            or getattr(aug, "is_sustain_combat", False)
            or any(
                k in dl
                for k in (
                    "sat thuong", "giap", "khang phep", "hoi mau", "hut mau", "toc do danh",
                    "la chan", "chong chiu", "khuech dai", "mau toi da", "suc manh phep", "suc manh cong kich",
                    "damage", "armor", "magic resist", "attack speed", "shield", "omnivamp", "heal",
                )
            )
        ):
            out.add("combat")
        return out

    def _vi_categories(self, aug: AugmentInfo, archetypes: Optional[Set[str]] = None) -> List[str]:
        fn = getattr(aug, "vi_categories", None)
        if callable(fn):
            try:
                cats = list(fn() or [])
                if cats:
                    return cats[:3]
            except Exception:
                pass
        arch = archetypes if archetypes is not None else self._infer_archetypes(aug)
        order = [
            ("hero", "Tướng"),
            ("trait", "Tộc/Hệ"),
            ("econ", "Kinh Tế"),
            ("combat", "Giao Tranh"),
            ("items", "Trang Bị"),
            ("reroll", "Roll"),
        ]
        cats = [vi for key, vi in order if key in arch]
        return cats[:3] if cats else ["Đa Dụng"]

    def _is_hero_aug(self, aug: AugmentInfo) -> Tuple[bool, str]:
        if getattr(aug, "is_hero", False):
            hc = normalize_champ_key(str(getattr(aug, "hero_champ", "") or ""))
            if not hc:
                hc = _detect_hero_champ_from_tokens(self._aug_tokens(aug), aug=aug)
            return True, hc
        hc = _detect_hero_champ_from_tokens(self._aug_tokens(aug), aug=aug)
        return (bool(hc), hc)

    def _is_delayed_risk(self, aug: AugmentInfo) -> bool:
        if getattr(aug, "is_delayed_risk", False):
            return True
        if self._aug_tokens(aug) & _DELAYED_RISK_TOKENS:
            return True
        dl = strip_accents(aug.desc or "").lower()
        return any(k in dl for k in ("trung vang", "gap doi sat thuong len linh thu", "sau 11 vong", "lan thua giao tranh"))

    def _is_sustain_combat(self, aug: AugmentInfo, arch: Set[str]) -> bool:
        if getattr(aug, "is_sustain_combat", False):
            return True
        dl = strip_accents(aug.desc or "").lower()
        if any(k in dl for k in ("hoi mau", "la chan", "hut mau", "chong chiu", "giap", "khang phep", "heal", "shield", "omnivamp")):
            return True
        return "combat" in arch

    def _is_instant_cashout(self, aug: AugmentInfo) -> bool:
        if getattr(aug, "is_instant_cashout", False):
            return True
        dl = strip_accents(aug.desc or "").lower()
        return any(k in dl for k in ("ngay lap tuc", "nhan ngay", "instant", "goi trang bi", "may sao chep"))

    def _grants_emblem(self, aug: AugmentInfo) -> bool:
        return _is_emblem_augment(aug)

    def match_augment(
        self,
        raw_ocr: str,
        stage: str = "",
        tier_hint: str = "",
        lang_hint: str = "",
    ) -> Tuple[Optional[AugmentInfo], float]:
        """Match raw OCR augment title to Set 19 AugmentInfo (delegates to catalog with lang_hint when available)."""
        raw_s = str(raw_ocr or "").strip()
        if not raw_s:
            return None, 0.0

        lang_norm = (lang_hint or "").strip().lower()
        if lang_norm not in ("en", "vi"):
            lang_norm = ""

        stage_s = (stage or "").strip()
        tier_low = (tier_hint or "").strip().lower()
        m_cache_key = (raw_s, stage_s, tier_low, lang_norm)

        with self._index_lock:
            self._ensure_index()
            cached_m = self._match_cache.get(m_cache_key)
            if cached_m is not None:
                return cached_m

        def _store_match(res_tuple: Tuple[Optional[AugmentInfo], float]) -> Tuple[Optional[AugmentInfo], float]:
            with self._index_lock:
                if len(self._match_cache) >= 512 and m_cache_key not in self._match_cache:
                    self._match_cache.pop(next(iter(self._match_cache)))
                self._match_cache[m_cache_key] = res_tuple
            return res_tuple

        catalog = self.catalog
        if catalog is not None and callable(getattr(catalog, "match_ocr", None)):
            # O(1) mathematically exact fast-path when query matches a selectable augment's norm_vi/norm_en
            # with full stage & tier bonus (rank_sc == global maximum 1.0 + max_bonuses).
            q_ocr = (
                _aug_normalize_ocr_text(raw_s, map_six_to_o=False)
                if callable(_aug_normalize_ocr_text)
                else _normalize_roman_ocr(raw_s)
            )
            if len(q_ocr) >= 3:
                with self._index_lock:
                    if lang_norm == "en":
                        exact_hits = list(self._exact_en_map.get(q_ocr) or ())
                    elif lang_norm == "vi":
                        exact_hits = list(self._exact_vi_map.get(q_ocr) or ())
                    else:
                        exact_hits = list(self._exact_vi_map.get(q_ocr) or ()) + list(self._exact_en_map.get(q_ocr) or ())
                if exact_hits:
                    tier_norm = (
                        _aug_normalize_tier_name(tier_hint)
                        if callable(_aug_normalize_tier_name)
                        else tier_hint.strip().title()
                    )
                    for cand_ex in exact_hits:
                        stage_ok = (not stage_s) or (
                            callable(getattr(cand_ex, "available_at_stage", None))
                            and cand_ex.available_at_stage(stage_s)
                        )
                        tier_ok = (not tier_norm) or (cand_ex.tier == tier_norm)
                        if stage_ok and tier_ok:
                            return _store_match((cand_ex, 1.0))

            if lang_norm:
                # Only delegate to catalog.match_ocr when it supports lang_hint; on TypeError fall through to
                # our language-strict _norm_index matcher so lang_hint is NEVER silently dropped!
                try:
                    res = catalog.match_ocr(raw_s, stage=stage, tier_hint=tier_hint, lang_hint=lang_norm)
                    if isinstance(res, tuple) and len(res) == 2:
                        cand_a, cand_c = res[0], round(float(res[1] or 0.0), 3)
                        if cand_a is not None and cand_c >= 0.62:
                            return _store_match((cand_a, cand_c))
                        return _store_match((None, 0.0))
                except TypeError:
                    pass
                except Exception:
                    pass
            else:
                try:
                    res = catalog.match_ocr(raw_s, stage=stage, tier_hint=tier_hint)
                    if isinstance(res, tuple) and len(res) == 2:
                        cand_a, cand_c = res[0], round(float(res[1] or 0.0), 3)
                        if cand_a is not None and cand_c >= 0.62:
                            return _store_match((cand_a, cand_c))
                        return _store_match((None, 0.0))
                except TypeError:
                    try:
                        res = catalog.match_ocr(raw_s, stage, tier_hint)
                        if isinstance(res, tuple) and len(res) == 2:
                            cand_a, cand_c = res[0], round(float(res[1] or 0.0), 3)
                            if cand_a is not None and cand_c >= 0.62:
                                return _store_match((cand_a, cand_c))
                            return _store_match((None, 0.0))
                    except Exception:
                        pass
                except Exception:
                    pass

        with self._index_lock:
            self._ensure_index()
            norm_snapshot = list(self._norm_index)
        q = _normalize_roman_ocr(raw_s)
        if not q or len(q) < 3 or not norm_snapshot:
            return _store_match((None, 0.0))

        q_tok = _canonical_token(raw_s)
        is_api_query = bool(re.match(r"^(?:da_|tft\d*_augment_)", raw_s, re.I))
        st_b = _stage_bucket(stage) if stage else ""
        min_req = 0.72 if len(q) <= 5 else 0.62

        best_aug: Optional[AugmentInfo] = None
        best_rank = -1.0
        best_sim = 0.0

        for vi_n, en_n, vi_tok, en_tok, api_tok, aug in norm_snapshot:
            if self._is_excluded_augment(aug):
                continue
            if lang_norm == "en":
                cand_names = (en_n,) if en_n else ()
                cand_toks = {t for t in (en_tok, api_tok if is_api_query else "") if t}
            elif lang_norm == "vi":
                cand_names = (vi_n,) if vi_n else ()
                cand_toks = {t for t in (vi_tok, api_tok if is_api_query else "") if t}
            else:
                cand_names = tuple(x for x in (vi_n, en_n) if x)
                cand_toks = {t for t in (vi_tok, en_tok, api_tok) if t}

            if not cand_names and not cand_toks:
                continue

            if (q in cand_names) or (q_tok and q_tok in cand_toks):
                sim = 1.0
            else:
                sim = 0.0
                for target in cand_names:
                    s_t = difflib.SequenceMatcher(None, q, target).ratio()
                    # Strict length-ratio substring guard: len(q) >= 6 and len(q)/len(target) >= 0.58
                    if len(q) >= 6 and q in target and (len(q) / float(len(target))) >= 0.58:
                        s_t = max(s_t, 0.84 + 0.12 * (len(q) / float(len(target))))
                    elif len(target) >= 6 and target in q and (len(target) / float(len(q))) >= 0.58:
                        s_t = max(s_t, 0.84 + 0.12 * (len(target) / float(len(q))))
                    if s_t > sim:
                        sim = s_t

            if sim < min_req:
                continue

            # Stage & rarity tie-breaker (bounded so an exact 1.0 match always beats a near match!)
            rank_sc = sim
            aug_rounds = getattr(aug, "rounds", None) or []
            if st_b and aug_rounds:
                rank_sc += 0.025 if st_b in aug_rounds else -0.025
            if tier_low and aug.tier:
                rank_sc += 0.025 if aug.tier.lower() == tier_low else -0.025

            if rank_sc > best_rank or (abs(rank_sc - best_rank) < 1e-6 and sim > best_sim):
                best_rank = rank_sc
                best_sim = sim
                best_aug = aug

        if best_aug is None or best_sim < 0.62:
            return _store_match((None, 0.0))
        return _store_match((best_aug, round(min(1.0, best_sim), 3)))

    def resolve_picked_augments(self, picked: List[str]) -> List[AugmentInfo]:
        """Resolve & deduplicate picked augments across VI display names and Riot API names."""
        out: List[AugmentInfo] = []
        seen_keys: Set[str] = set()
        for raw in (picked or []):
            raw_s = str(raw or "").strip()
            if not raw_s:
                continue
            aug = _resolve_augment_from_db(self.db, raw_s)
            if aug is None:
                cand, conf = self.match_augment(raw_s)
                if cand is not None and conf >= 0.72:
                    aug = cand
            if aug is None:
                continue
            key = str(getattr(aug, "uid", "") or aug.api_name or _canonical_token(aug.name)).lower()
            if key not in seen_keys:
                seen_keys.add(key)
                out.append(aug)
        return out

    def _comp_trait_counts(self, target_comp: Optional[MetaComp], directives: AugmentDirectives) -> Counter[str]:
        counts: Counter[str] = Counter()
        if target_comp is None:
            return counts
        for ck in (target_comp.champs or []):
            ch = self.db.champions.get(normalize_champ_key(ck))
            if ch:
                for tr in (ch.traits or []):
                    counts[strip_accents(tr).lower().strip()] += 1
        for tr in (directives.granted_emblem_traits or []):
            counts[strip_accents(tr).lower().strip()] += 1
        return counts

    def _get_trait_breakpoints(self, trait_name: str) -> List[int]:
        bp_map = getattr(self.db, "trait_breakpoints", None) or {}
        raw_bps = bp_map.get(trait_name)
        if not raw_bps:
            tn = strip_accents(trait_name).lower().strip()
            for k, v in bp_map.items():
                if strip_accents(str(k)).lower().strip() == tn:
                    raw_bps = v
                    break
        if isinstance(raw_bps, (list, tuple, set)):
            bps = sorted({int(b) for b in raw_bps if int(b) >= 2})
            if bps:
                return bps
        return [2, 4, 6]

    def score_single(
        self,
        aug: Optional[AugmentInfo],
        target_comp: Optional[MetaComp],
        ctx: AugmentContext,
        picked_infos: List[AugmentInfo],
        directives: AugmentDirectives,
        comp_selector: Optional["DynamicCompSelector"] = None,
        raw_title: str = "",
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """Score a single augment using the 5 Challenger factors: F_meta, F_comp, F_bal, F_ctx, F_pivot."""
        stage_b = _stage_bucket(ctx.stage)
        st_num = (parse_stage(ctx.stage) or (2, 1))[0]

        if aug is None:
            return {
                "raw": raw_title,
                "name": raw_title or "Chưa rõ",
                "en_name": raw_title or "Unknown",
                "api_name": "",
                "uid": "",
                "desc": "",
                "rarity": "Gold",
                "tier": "C",
                "score": 52.0,
                "avg_place": None,
                "meta_tier": "",
                "action": "ok",
                "badge": "△ TẠM ĐƯỢC",
                "categories": ["Chưa rõ"],
                "breakdown": ["Chưa khớp chắc chắn tên Lõi qua OCR"],
                "reason": "Chưa nhận diện rõ tên Lõi",
                "confidence": round(float(confidence), 3),
                "pivot_comp_title": "",
                "pivot_comp_cluster_key": "",
            }

        arch = self._infer_archetypes(aug)
        categories = self._vi_categories(aug, arch)
        aug_toks = self._cached_aug_tokens(aug)
        dl = self._cached_aug_dl(aug)
        is_hero, hero_ck = self._is_hero_aug(aug)
        is_delayed = self._is_delayed_risk(aug)
        is_sustain = self._is_sustain_combat(aug, arch)
        is_instant = self._is_instant_cashout(aug)

        score = 60.0
        reasons: List[Tuple[float, str]] = []  # (signed_delta, vi_bullet)

        def _add(delta: float, bullet: str = "") -> None:
            nonlocal score
            score += delta
            if bullet and abs(delta) >= 2.0:
                b = bullet.strip()
                if not b.startswith(("✓", "+", "★", "✅", "⚠", "-", "✕", "✖", "↻", "•", "🔄")):
                    b = f"{'✓ ' if delta > 0 else '⚠ '}{b}"
                reasons.append((delta, b))

        # ------------------------------------------------------------------
        # Factor 1: F_meta (Per-comp comp_augment_stats -> global MetaTFT avg_place + stage curve)
        # ------------------------------------------------------------------
        meta_tier = str(getattr(aug, "meta_tier", "") or "").upper().strip()
        eff_avg: Optional[float] = None
        if target_comp is not None:
            comp_aug_stats = getattr(target_comp, "comp_augment_stats", None)
            if isinstance(comp_aug_stats, dict) and comp_aug_stats:
                comp_stat = comp_aug_stats.get(aug.api_name)
                if comp_stat is None and getattr(aug, "uid", ""):
                    comp_stat = comp_aug_stats.get(aug.uid)
                if isinstance(comp_stat, dict):
                    comp_stage_map = comp_stat.get("stage_avg")
                    if isinstance(comp_stage_map, dict) and comp_stage_map.get(stage_b) is not None:
                        try:
                            eff_avg = float(comp_stage_map[stage_b])
                        except (TypeError, ValueError):
                            eff_avg = None
                    if eff_avg is None:
                        raw_comp_avg = (
                            comp_stat.get("avg_place")
                            if comp_stat.get("avg_place") is not None
                            else comp_stat.get("avg")
                        )
                        if raw_comp_avg is not None:
                            try:
                                eff_avg = float(raw_comp_avg)
                            except (TypeError, ValueError):
                                eff_avg = None

        stage_avg_map = getattr(aug, "stage_avg", None)
        if eff_avg is None and isinstance(stage_avg_map, dict) and stage_avg_map.get(stage_b) is not None:
            try:
                eff_avg = float(stage_avg_map[stage_b])
            except (TypeError, ValueError):
                eff_avg = None
        if eff_avg is None and getattr(aug, "avg_place", None) is not None:
            try:
                eff_avg = float(getattr(aug, "avg_place"))
            except (TypeError, ValueError):
                eff_avg = None

        tier_bonus_map = {"S+": 14.0, "S": 11.5, "A": 6.5, "B": 0.5, "C": -6.5, "D": -12.5}
        if meta_tier in tier_bonus_map:
            tb = tier_bonus_map[meta_tier]
            if tb >= 10.0:
                _add(tb, f"MetaTFT {meta_tier}-Tier cực mạnh toàn sảnh")
            elif tb >= 6.0:
                _add(tb, f"MetaTFT {meta_tier}-Tier ổn định cao")
            elif tb <= -10.0:
                _add(tb, f"MetaTFT {meta_tier}-Tier hiệu suất thấp")
            elif tb <= -6.0:
                _add(tb, f"MetaTFT {meta_tier}-Tier dưới trung bình")
            else:
                _add(tb)

        if eff_avg is not None and 2.0 <= eff_avg <= 7.0:
            avg_delta = max(-14.0, min(14.0, (4.50 - eff_avg) * 18.0))
            applied = avg_delta * (0.45 if meta_tier in tier_bonus_map else 1.0)
            if eff_avg <= 4.18:
                _add(applied, f"Hạng TB Meta #{eff_avg:.2f} (Top 4 rất cao)")
            elif eff_avg >= 4.78:
                _add(applied, f"Hạng TB Meta #{eff_avg:.2f} yếu")
            else:
                _add(applied)
        else:
            rank_pct = getattr(aug, "meta_rank_pct", None)
            if isinstance(rank_pct, (int, float)) and 0.0 <= float(rank_pct) <= 1.0:
                # augment_data.py defines meta_rank_pct = 1.0 (top #1 of tier) .. 0.0 (bottom of tier)
                signed_pct = float(rank_pct) - 0.5
                _add(signed_pct * (6.0 if meta_tier else 10.0))

        # Stage econ / combat / items curve
        if stage_b == "2-1":
            if "econ" in arch:
                _add(7.5, "Kinh tế 2-1 snowball lợi tức sớm")
            if "items" in arch:
                _add(4.0, "Bổ sung sớm mảnh/trang bị")
            if "combat" in arch and "econ" not in arch:
                _add(2.5)
        elif stage_b == "3-2":
            if "combat" in arch:
                _add(5.0, "Tăng giao tranh giữa trận (3-2)")
            if "items" in arch:
                _add(5.0, "Hoàn thiện trang bị Carry giữa trận")
            if "reroll" in arch:
                _add(4.0)
            if "econ" in arch and "combat" not in arch:
                _add(2.0)
        else:  # 4-2+
            if "combat" in arch:
                _add(10.0, "Lõi giao tranh 4-2 chốt Top 4 cực mạnh")
            if "items" in arch:
                _add(6.0, "Thêm trang bị hoàn chỉnh cuối trận")
            if "econ" in arch and "combat" not in arch:
                if is_instant:
                    _add(-1.5)
                else:
                    _add(-8.0, "Lõi kinh tế 4-2 quá muộn, dễ hụt giao tranh")

        # ------------------------------------------------------------------
        # Factor 2: F_comp (comp_augments S/A, exact trait breakpoints, playstyle, hero)
        # ------------------------------------------------------------------
        comp_traits_norm: Set[str] = set()
        aug_traits_norm: Set[str] = set()
        aug_traits_vi_map: Dict[str, str] = {}
        for tr in (aug.traits or []):
            tn = strip_accents(str(tr)).lower().strip()
            if tn:
                aug_traits_norm.add(tn)
                aug_traits_vi_map[tn] = str(tr)
        for tapi in (getattr(aug, "trait_api_names", None) or []):
            disp = (getattr(self.db, "traits_map", None) or {}).get(tapi, "")
            tn = strip_accents(disp).lower().strip()
            if tn:
                aug_traits_norm.add(tn)
                aug_traits_vi_map.setdefault(tn, disp)

        play_style = (target_comp.play_style if target_comp else "Fast 8").lower()
        is_slow_roll = any(f"lvl {n}" in play_style or f"lv{n}" in play_style for n in (5, 6, 7))
        is_fast = ("fast" in play_style) or ("9" in play_style)

        if target_comp is not None:
            comp_traits_norm = {strip_accents(t).lower().strip() for t in (target_comp.traits or []) if t}
            comp_augs = getattr(target_comp, "comp_augments", None) or {}
            rec_augs = getattr(target_comp, "recommended_augments", None) or []
            eff_comp_augs: Dict[str, str] = dict(comp_augs) if isinstance(comp_augs, dict) else {}
            used_bp_fallback_augs = False
            if not eff_comp_augs and not rec_augs:
                bp_aug = _lookup_tier_s_blueprint(target_comp)
                if isinstance(bp_aug, dict) and bp_aug.get("fallback_augments"):
                    eff_comp_augs = _normalize_fallback_augments(bp_aug.get("fallback_augments"))
                    used_bp_fallback_augs = bool(eff_comp_augs)
            matched_grade = ""
            if eff_comp_augs:
                for k_ca, g_ca in eff_comp_augs.items():
                    if (
                        k_ca == aug.api_name
                        or k_ca == getattr(aug, "uid", "")
                        or (_canonical_token(k_ca) and _canonical_token(k_ca) in aug_toks)
                    ):
                        matched_grade = str(g_ca or "").upper().strip()
                        break
            if matched_grade in ("S+", "S"):
                src_lbl = "Tier S" if used_bp_fallback_augs else "MetaTFT"
                _add(16.0, f"Lõi tủ {src_lbl} [{matched_grade}] của bài {target_comp.title}")
            elif matched_grade == "A":
                src_lbl = "Tier S" if used_bp_fallback_augs else "MetaTFT"
                _add(10.5, f"Rất hợp bài {target_comp.title} ({src_lbl} [A])")
            else:
                if rec_augs and any(_canonical_token(getattr(ra, "api_name", None) or str(ra)) in aug_toks for ra in rec_augs):
                    _add(9.0, f"MetaTFT gợi ý cho bài {target_comp.title}")

            # Trait / Emblem / Crown exact breakpoint delta
            overlap_traits = aug_traits_norm & comp_traits_norm
            if aug_traits_norm:
                if overlap_traits:
                    comp_t_counts = self._comp_trait_counts(target_comp, directives)
                    is_emblem = self._grants_emblem(aug)
                    best_bp_delta = 13.5
                    best_bp_msg = f"Đúng tộc/hệ mục tiêu ({', '.join(aug_traits_vi_map[t] for t in list(overlap_traits)[:2])})"
                    for tn in overlap_traits:
                        vi_t = aug_traits_vi_map.get(tn, tn.title())
                        if is_emblem:
                            cur_c = comp_t_counts.get(tn, 0)
                            bps = self._get_trait_breakpoints(vi_t)
                            crossed = [bp for bp in bps if cur_c < bp <= cur_c + 1]
                            if crossed:
                                bp_hit = max(crossed)
                                d_val = 21.5 if bp_hit >= 6 else 17.5
                                if d_val > best_bp_delta:
                                    best_bp_delta = d_val
                                    best_bp_msg = f"Ấn kích thẳng mốc {bp_hit} {vi_t} cho đội hình!"
                            else:
                                if 15.0 > best_bp_delta:
                                    best_bp_delta = 15.0
                                    best_bp_msg = f"Ấn {vi_t} mở rộng khung đội hình"
                        else:
                            if 14.5 > best_bp_delta:
                                best_bp_delta = 14.5
                                best_bp_msg = f"Lõi tộc/hệ chuẩn bài ({vi_t})"
                    _add(best_bp_delta, best_bp_msg)
                else:
                    wrong_vi = ", ".join(aug.traits[:2]) if aug.traits else "khác hệ"
                    _add(-19.0, f"Khác tộc/hệ bài mục tiêu ({wrong_vi})")
            elif self._grants_emblem(aug):
                _add(4.5, "Cho thêm Ấn tộc/hệ linh hoạt")

            # Playstyle alignment (Fast 8/9 vs Slow Roll)
            if "reroll" in arch or getattr(aug, "is_reroll", False):
                if is_slow_roll:
                    _add(11.5, f"Cực hợp lối chơi Slow Roll ({target_comp.play_style})")
                else:
                    _add(2.0)
            if "econ" in arch or getattr(aug, "grants_xp", False):
                if is_fast and st_num <= 3:
                    _add(7.0, f"Hợp lối chơi {target_comp.play_style} đẩy cấp sớm")
                elif is_slow_roll and (getattr(aug, "grants_xp", False) or "xp" in dl or "thang cap" in dl):
                    _add(-6.5, "Lõi XP làm vượt mốc Slow Roll 3★")
            if getattr(aug, "grants_artifact", False) or "tao tac" in dl or "artifact" in dl:
                _add(5.5, "Tạo Tác Ornn tăng đột biến sát thương/chống chịu")

            # Hero Augment fit
            if is_hero and hero_ck:
                comp_champs = {normalize_champ_key(c) for c in (target_comp.champs or [])}
                owned_hero = sum(
                    1 for u in (ctx.board_units + ctx.bench_units)
                    if normalize_champ_key(u.get("key", "")) == hero_ck
                )
                ch_info = self.db.champions.get(hero_ck)
                h_disp = ch_info.name if ch_info else hero_ck.title()
                if hero_ck in comp_champs:
                    _add(16.0 + (3.5 if owned_hero >= 1 else 0.0), f"Lõi Tướng {h_disp} khớp sẵn đội hình!")
                else:
                    _add(-12.0, f"Lõi Tướng {h_disp} khác bài mục tiêu hiện tại")
        else:
            if "reroll" in arch:
                _add(4.0, "Lõi Roll tiết kiệm vàng")
            if self._grants_emblem(aug):
                _add(6.0, "Lõi Ấn tộc/hệ")

        # ------------------------------------------------------------------
        # Factor 3: F_bal (3-augment archetype balance + hard pair interactions)
        # ------------------------------------------------------------------
        picked_econ = 0
        picked_combat = 0
        picked_items = 0
        picked_tokens_all: Set[str] = set()
        for pi in picked_infos:
            p_arch = self._infer_archetypes(pi)
            if "econ" in p_arch and "combat" not in p_arch:
                picked_econ += 1
            if "combat" in p_arch:
                picked_combat += 1
            if "items" in p_arch:
                picked_items += 1
            picked_tokens_all |= self._cached_aug_tokens(pi)

        cand_pure_econ = ("econ" in arch) and ("combat" not in arch)
        cand_combat = "combat" in arch
        cand_items = "items" in arch

        if cand_pure_econ:
            if picked_econ >= 2:
                _add(-16.0, "Đã có 2 lõi Kinh Tế — lấy thêm sẽ thua sâu giao tranh!")
            elif picked_econ == 1 and picked_combat == 0:
                if stage_b == "3-2":
                    _add(-7.5, "Đã có lõi Kinh Tế — nên cân bằng thêm Giao Tranh")
                elif stage_b == "4-2":
                    _add(-14.0, "Chưa có lõi Giao Tranh ở 4-2, tránh 2 Kinh Tế!")
        elif cand_combat:
            if picked_econ >= 1 and picked_combat == 0:
                _add(8.5, "Cân bằng đẹp sau lõi Kinh Tế (+Giao Tranh)")
            elif picked_combat == 1 and len(picked_infos) == 2:
                _add(5.5, "Chốt chuẩn bộ 1 Kinh Tế/Đồ + 2 Giao Tranh")
        if cand_items and picked_items >= 2:
            _add(-5.5, "Đã có nhiều lõi Trang Bị, ưu tiên chỉ số Giao Tranh")

        # Hard pair anti-synergies & combos
        if (aug_toks & _NO_INTEREST_TOKENS and picked_tokens_all & _INTEREST_TOKENS) or (
            aug_toks & _INTEREST_TOKENS and picked_tokens_all & _NO_INTEREST_TOKENS
        ):
            _add(-18.0, "Xung đột nặng: Không lợi tức vs Lõi tăng lợi tức!")
        if (aug_toks & _CLEAR_MIND_TOKENS and picked_tokens_all & _CLUTTERED_MIND_TOKENS) or (
            aug_toks & _CLUTTERED_MIND_TOKENS and picked_tokens_all & _CLEAR_MIND_TOKENS
        ):
            _add(-18.0, "Xung đột nặng: Thông Thoáng đối nghịch Bừa Bộn!")
        if (aug_toks & _CLEAR_MIND_TOKENS and picked_tokens_all & _PANDORA_BENCH_TOKENS) or (
            aug_toks & _PANDORA_BENCH_TOKENS and picked_tokens_all & _CLEAR_MIND_TOKENS
        ):
            _add(-14.0, "Xung đột: Thông Thoáng cần trống hàng chờ!")
        if (aug_toks & {"goldenegg", "thegoldenegg", "rongdetrungvang"} and picked_tokens_all & {"cursedcrown", "vuongmienhachoa"}) or (
            aug_toks & {"cursedcrown", "vuongmienhachoa"} and picked_tokens_all & {"goldenegg", "thegoldenegg", "rongdetrungvang"}
        ):
            _add(-16.0, "Quá rủi ro: Trứng Vàng + Vương Miện Hắc Hóa dễ bay máu!")
        if (any(t.startswith(("slammin", "hadovan")) for t in aug_toks) and any(t.startswith(("pandorasitems", "trangbipandora")) for t in picked_tokens_all)) or (
            any(t.startswith(("pandorasitems", "trangbipandora")) for t in aug_toks) and any(t.startswith(("slammin", "hadovan")) for t in picked_tokens_all)
        ):
            _add(-9.0, "Xung đột nhẹ: Hạ Đo Ván cần lắp hết đồ, Pandora cần chờ đổi")

        # Positive hard pair combos
        if (aug_toks & _LUCKY_GLOVES_TOKENS and picked_tokens_all & _BAND_THIEVES_TOKENS) or (
            aug_toks & _BAND_THIEVES_TOKENS and picked_tokens_all & _LUCKY_GLOVES_TOKENS
        ):
            _add(10.0, "Combo cực mạnh: Đo Ni Đóng Giày + Băng Trộm!")
        if (any(t.startswith(("pandorasitems", "trangbipandora")) for t in aug_toks) and any(t.startswith(("salvagebin", "nhamaytaiche")) for t in picked_tokens_all)) or (
            any(t.startswith(("salvagebin", "nhamaytaiche")) for t in aug_toks) and any(t.startswith(("pandorasitems", "trangbipandora")) for t in picked_tokens_all)
        ):
            _add(8.0, "Combo ghép BIS chuẩn: Pandora + Nhà Máy Tái Chế!")
        if (aug_toks & _FREE_ROLL_TOKENS and (directives.double_trouble or bool(directives.hero_augment_champ))) or (
            (aug_toks & {"doubletrouble", "capdoihoancanh"} or is_hero) and bool(picked_tokens_all & _FREE_ROLL_TOKENS)
        ):
            _add(7.0, "Combo Roll mượt cực mạnh cho lối chơi nâng sao!")

        # ------------------------------------------------------------------
        # Factor 4: F_ctx (HP urgency, Gold/Streak, Item saturation, Bench)
        # ------------------------------------------------------------------
        hp = int(ctx.hp)
        if hp <= 30:
            if is_delayed:
                _add(-22.0, f"Máu nguy hiểm ({hp} HP) — cấm lấy lõi rủi ro/nở muộn!")
            elif cand_pure_econ and not is_instant:
                _add(-11.0, f"HP quá thấp ({hp}) — không đủ máu nuôi kinh tế")
            if is_sustain or cand_combat:
                _add(10.5, f"Cứu máu tức thì khi HP thấp ({hp} HP)")
            elif is_instant:
                _add(4.5, "Tăng sức mạnh ngay lập tức để giữ máu")
        elif hp <= 45:
            if is_delayed:
                _add(-14.0, f"HP yếu ({hp}) — rủi ro cao với lõi nở muộn")
            if is_sustain or cand_combat:
                _add(6.5, f"Củng cố giao tranh giữ máu ({hp} HP)")
        elif hp >= 80:
            if is_delayed and not (aug_toks & {"cursedcrown", "vuongmienhachoa"}):
                _add(7.0, f"Máu cao ({hp} HP) — đủ điều kiện nuôi lõi nổ hũ!")

        if ctx.streak >= 3 and (cand_combat or cand_items):
            _add(4.5, f"Chuỗi thắng +{ctx.streak} — lấy sức mạnh nối dài chuỗi")
        elif ctx.streak <= -3 and "econ" in arch and st_num <= 3:
            _add(4.5, f"Chuỗi thua {ctx.streak} — tối ưu kinh tế lật kèo")

        if ctx.gold >= 40 and (aug_toks & _INTEREST_TOKENS):
            _add(4.5, f"Đang sẵn {ctx.gold}g — kích lợi tức ngay lập tức")
        elif ctx.gold <= 10 and st_num >= 4 and (aug_toks & {"hedgefund", "quyphongho", "invested+", "invested++", "dautu+", "dautu++"}):
            _add(-5.0, "Ít vàng cuối trận, khó tận dụng mốc lợi tức cao")

        non_cons_bench_items = sum(
            1 for it in (ctx.item_bench or [])
            if normalize_item_key(it.get("key", "")) not in CONSUMABLE_KEYS
        )
        total_items = sum(int(v) for v in (ctx.equipped_counts or {}).values()) + non_cons_bench_items
        if cand_items:
            if total_items <= 2 and st_num >= 3:
                _add(5.0, "Đang thiếu trang bị — bổ sung sức mạnh cho Carry")
            elif total_items >= 10:
                _add(-5.0, "Trang bị đã đủ nhiều, ưu tiên chỉ số giao tranh")
        if (aug_toks & _LUCKY_GLOVES_TOKENS) and int(ctx.equipped_counts.get("thiefsgloves", 0)) >= 1:
            _add(9.0, "Đang có sẵn Găng Đạo Tặc trên sân — siêu lời!")

        if aug_toks & _CLEAR_MIND_TOKENS:
            if len(ctx.bench_units) == 0:
                _add(4.0, "Hàng chờ trống sẵn — nhận +3 XP ngay vòng này")
            elif len(ctx.bench_units) >= 5:
                _add(-6.5, "Hàng chờ đang chật, khó giữ Thông Thoáng")
        elif aug_toks & _CLUTTERED_MIND_TOKENS and len(ctx.bench_units) >= 5:
            _add(4.0, "Hàng chờ đông sẵn — dễ kích hoạt Bừa Bộn")

        if ctx.contested_count >= 2 and "reroll" in arch and is_slow_roll:
            _add(-5.0, f"Bài đang bị tranh ({ctx.contested_count} nhà), khó roll 3★")

        # ------------------------------------------------------------------
        # Factor 5: F_pivot (2-1 / 3-2 Off-comp Hero or Trait/Emblem pivot)
        # ------------------------------------------------------------------
        pivot_comp_title = ""
        pivot_comp_cluster_key = ""
        is_off_comp_trait = bool(aug_traits_norm) and bool(target_comp is not None) and not bool(aug_traits_norm & comp_traits_norm)
        is_off_comp_hero = bool(is_hero and hero_ck and (target_comp is None or hero_ck not in {normalize_champ_key(c) for c in (target_comp.champs or [])}))
        if (
            ctx.allow_pivot
            and comp_selector is not None
            and st_num <= 3
            and (is_off_comp_trait or is_off_comp_hero)
            and not directives.lock_board_units
            and not directives.hero_augment_champ
        ):
            piv = comp_selector.evaluate_augment_pivot(aug, target_comp, ctx)
            if piv is not None:
                alt_comp, piv_bonus, piv_reason = piv
                pivot_comp_title = alt_comp.title
                pivot_comp_cluster_key = str(getattr(alt_comp, "cluster_key", "") or alt_comp.title)
                # Offset off-comp penalty & reward open high-EV pivot
                _add(min(28.0, max(12.0, float(piv_bonus))), f"🔄 Xoay sang {alt_comp.title}: {piv_reason}")

        # Clamp score & derive tier / breakdown / reason
        final_score = max(5.0, min(99.5, round(score, 1)))
        if final_score >= 90.0:
            tier = "S+"
        elif final_score >= 82.0:
            tier = "S"
        elif final_score >= 72.0:
            tier = "A"
        elif final_score >= 60.0:
            tier = "B"
        elif final_score >= 48.0:
            tier = "C"
        else:
            tier = "D"

        # Top 2-3 concise Vietnamese bullets
        reasons.sort(key=lambda x: abs(x[0]), reverse=True)
        breakdown: List[str] = []
        for _d, msg in reasons:
            if msg not in breakdown:
                breakdown.append(msg)
            if len(breakdown) >= 3:
                break
        if not breakdown:
            breakdown = ["Lõi đa dụng cân bằng, dễ kết hợp nhiều khung bài"]

        if pivot_comp_title and final_score >= 72.0:
            action, badge = "pick", "🔄 XOAY BÀI"
        elif final_score >= 85.0:
            action, badge = "pick", "★ RẤT MẠNH"
        elif final_score >= 72.0:
            action, badge = "good", "✓ NÊN LẤY"
        elif final_score >= 60.0:
            action, badge = "ok", "△ TẠM ĐƯỢC"
        else:
            action, badge = "reroll", "↻ NÊN ĐỔI Ô NÀY"

        return {
            "raw": raw_title or aug.name,
            "name": aug.name,
            "en_name": aug.en_name,
            "api_name": aug.api_name,
            "uid": getattr(aug, "uid", "") or aug.api_name,
            "desc": aug.desc,
            "rarity": aug.tier or "Gold",
            "tier": tier,
            "score": final_score,
            "avg_place": round(eff_avg, 2) if eff_avg is not None else None,
            "meta_tier": meta_tier,
            "action": action,
            "badge": badge,
            "categories": categories,
            "breakdown": breakdown,
            "reason": breakdown[0],
            "confidence": round(float(confidence), 3),
            "pivot_comp_title": pivot_comp_title,
            "pivot_comp_cluster_key": pivot_comp_cluster_key,
        }

    def _build_replacement_pool_scores(
        self,
        modal_rarity: str,
        stage_b: str,
        exclude_apis: Set[str],
        target_comp: Optional[MetaComp],
        ctx: AugmentContext,
        picked_infos: List[AugmentInfo],
        directives: AugmentDirectives,
    ) -> List[float]:
        """Compute empirical replacement score distribution over same-rarity, same-stage candidate augments."""
        self._ensure_index()
        rar_low = (modal_rarity or "").strip().lower()
        comp_key = (
            (
                target_comp.cluster_id,
                target_comp.cluster_key,
                target_comp.title,
                target_comp.play_style,
                tuple(sorted(target_comp.traits or ())),
                tuple(sorted(target_comp.champs or ())),
                len(getattr(target_comp, "comp_augments", None) or {}),
                len(getattr(target_comp, "comp_augment_stats", None) or {}),
                len(getattr(target_comp, "recommended_augments", None) or ()),
            )
            if target_comp is not None
            else ()
        )
        picked_sig = tuple(sorted(str(getattr(p, "uid", "") or p.api_name or _canonical_token(p.name)).lower() for p in picked_infos))
        hp_v = int(ctx.hp)
        hp_bucket = 0 if hp_v <= 30 else (1 if hp_v <= 45 else (3 if hp_v >= 80 else 2))
        gold_v = int(ctx.gold)
        gold_bucket = 0 if gold_v <= 10 else (2 if gold_v >= 40 else 1)
        streak_v = int(ctx.streak)
        streak_bucket = 1 if streak_v >= 3 else (-1 if streak_v <= -3 else 0)
        bench_n = len(ctx.bench_units or [])
        bench_bucket = 0 if bench_n == 0 else (2 if bench_n >= 5 else 1)
        directives_sig = (
            tuple(sorted(str(t) for t in (directives.granted_emblem_traits or ()))),
            bool(directives.double_trouble),
            str(directives.hero_augment_champ or ""),
        )
        non_cons_bench = sum(
            1 for it in (ctx.item_bench or [])
            if normalize_item_key(it.get("key", "")) not in CONSUMABLE_KEYS
        )
        total_items = sum(int(v) for v in (ctx.equipped_counts or {}).values()) + non_cons_bench
        items_bucket = 0 if total_items <= 2 else (2 if total_items >= 10 else 1)
        has_tg = int((ctx.equipped_counts or {}).get("thiefsgloves", 0)) >= 1
        comp_champ_set = {normalize_champ_key(c) for c in (target_comp.champs or ())} if target_comp is not None else set()
        owned_comp_sig = (
            tuple(sorted({
                normalize_champ_key(u.get("key", ""))
                for u in ((ctx.board_units or []) + (ctx.bench_units or []))
                if isinstance(u, dict) and normalize_champ_key(u.get("key", "")) in comp_champ_set
            }))
            if comp_champ_set
            else ()
        )
        ev_key = (
            rar_low,
            stage_b,
            comp_key,
            picked_sig,
            hp_bucket,
            gold_bucket,
            int(ctx.contested_count) >= 2,
            streak_bucket,
            bench_bucket,
            directives_sig,
            items_bucket,
            has_tg,
            owned_comp_sig,
        )
        cache_key = (
            ev_key,
            tuple(sorted(exclude_apis)),
        )
        with self._index_lock:
            cached = self._pool_score_cache.get(cache_key)
            if cached is not None:
                return list(cached)
            ev_cached = self._ev_pool_cache.get(ev_key)

        if ev_cached is not None:
            scores_by_uid: Dict[str, float] = ev_cached["scores_by_uid"]
        else:
            cands: List[AugmentInfo] = []
            catalog = getattr(self.db, "augment_catalog", None)
            if catalog is not None and callable(getattr(catalog, "candidates", None)):
                try:
                    cands = list(catalog.candidates(stage=stage_b, tier=modal_rarity) or [])
                except TypeError:
                    try:
                        cands = list(catalog.candidates(stage_b, modal_rarity) or [])
                    except Exception:
                        cands = []
                except Exception:
                    cands = []

            if not cands:
                for a in self.db.augments:
                    if self._is_excluded_augment(a):
                        continue
                    if rar_low and a.tier and a.tier.lower() != rar_low:
                        continue
                    a_rounds = getattr(a, "rounds", None) or []
                    if a_rounds and stage_b not in a_rounds:
                        continue
                    cands.append(a)

            scores_by_uid = {}
            for a in cands:
                uid_k = str(getattr(a, "uid", "") or a.api_name or _canonical_token(a.name)).lower()
                if uid_k in scores_by_uid:
                    continue
                sc = self.score_single(
                    a,
                    target_comp,
                    ctx,
                    picked_infos,
                    directives,
                    comp_selector=None,
                    raw_title=a.name,
                    confidence=1.0,
                )
                scores_by_uid[uid_k] = float(sc["score"])

            with self._index_lock:
                if len(self._ev_pool_cache) >= 64 and ev_key not in self._ev_pool_cache:
                    self._ev_pool_cache.pop(next(iter(self._ev_pool_cache)))
                self._ev_pool_cache[ev_key] = {"scores_by_uid": scores_by_uid}

        pool_scores = [sc for uid_k, sc in scores_by_uid.items() if uid_k not in exclude_apis]
        result = (
            pool_scores
            if len(pool_scores) >= 6
            else [46.0, 52.0, 56.0, 60.0, 63.0, 66.0, 69.0, 72.0, 75.0, 78.0, 82.0, 86.0, 91.0]
        )
        with self._index_lock:
            if len(self._pool_score_cache) >= 64 and cache_key not in self._pool_score_cache:
                self._pool_score_cache.pop(next(iter(self._pool_score_cache)))
            self._pool_score_cache[cache_key] = list(result)
        return result

    def compute_reroll_policy(
        self,
        choices: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        ctx: AugmentContext,
        picked_infos: List[AugmentInfo],
        directives: AugmentDirectives,
        rerolled_slots: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Challenger empirical Option-Value EV reroll optimizer (Riskless Free -> Risky Best-Slot -> Pick)."""
        if not choices:
            return {
                "action": "pick",
                "phase": "empty",
                "target_idx": 0,
                "reroll_indices": [],
                "expected_gain": 0.0,
                "upgrade_prob": 0.0,
                "pool_size": 0,
                "reason": "",
            }

        rerolled = {int(x) for x in (rerolled_slots or set())}
        best = max(choices, key=lambda c: float(c.get("score", 0.0)))
        best_idx = int(best["index"])
        best_score = float(best["score"])

        # Infer modal rarity from matched cards
        rarities = [str(c.get("rarity") or "") for c in choices if c.get("rarity") and float(c.get("confidence", 0.0)) >= 0.5]
        modal_rarity = Counter(rarities).most_common(1)[0][0] if rarities else (str(best.get("rarity") or "Gold"))
        stage_b = _stage_bucket(ctx.stage)

        exclude_apis: Set[str] = {
            str(c.get("uid") or c.get("api_name") or _canonical_token(c.get("name", ""))).lower()
            for c in choices
            if c.get("uid") or c.get("api_name") or c.get("name")
        }
        for pi in picked_infos:
            exclude_apis.add(str(getattr(pi, "uid", "") or pi.api_name or _canonical_token(pi.name)).lower())

        pool_scores = self._build_replacement_pool_scores(
            modal_rarity, stage_b, exclude_apis, target_comp, ctx, picked_infos, directives
        )
        n_pool = float(max(1, len(pool_scores)))

        # Compute exact option-value EV & upgrade probability per slot
        slot_p_up: Dict[int, float] = {}
        for c in choices:
            idx = int(c["index"])
            if idx != best_idx:
                p_up = sum(1 for x in pool_scores if x > best_score) / n_pool
                delta_ev = sum(max(0.0, x - best_score) for x in pool_scores) / n_pool
            else:
                floor_other = max((float(o["score"]) for o in choices if int(o["index"]) != idx), default=0.0)
                p_up = sum(1 for x in pool_scores if x > best_score) / n_pool
                ev_after = sum(max(floor_other, x) for x in pool_scores) / n_pool
                delta_ev = ev_after - best_score
            c["reroll_ev"] = round(delta_ev, 2)
            slot_p_up[idx] = round(p_up, 3)

        # Hard pick guards
        if ctx.round_timer_s is not None and int(ctx.round_timer_s) <= 7:
            return {
                "action": "pick",
                "phase": "hard_guard_timer",
                "target_idx": best_idx,
                "reroll_indices": [],
                "expected_gain": 0.0,
                "upgrade_prob": 0.0,
                "pool_size": len(pool_scores),
                "reason": f"Sắp hết giờ ({ctx.round_timer_s}s) — chốt ngay lõi #{best_idx + 1}",
            }
        if best_score >= 89.0:
            return {
                "action": "pick",
                "phase": "hard_guard_splus",
                "target_idx": best_idx,
                "reroll_indices": [],
                "expected_gain": 0.0,
                "upgrade_prob": 0.0,
                "pool_size": len(pool_scores),
                "reason": f"Đã có Lõi siêu mạnh ({best_score:.0f}đ ≥ 89đ) — chọn ngay!",
            }
        if len(rerolled) >= 3:
            return {
                "action": "pick",
                "phase": "hard_guard_exhausted",
                "target_idx": best_idx,
                "reroll_indices": [],
                "expected_gain": 0.0,
                "upgrade_prob": 0.0,
                "pool_size": len(pool_scores),
                "reason": "Đã dùng hết 3 lượt đổi — chọn lõi tốt nhất",
            }

        # Phase 1: Riskless Free Reroll (non-best slots keep best_idx as guaranteed floor!)
        phase1_cands = [
            c for c in choices
            if int(c["index"]) != best_idx
            and int(c["index"]) not in rerolled
            and c.get("reroll_available", True) is not False
            and float(c.get("confidence", 0.0)) >= 0.55
            and float(c["score"]) < best_score - 3.0
            and (float(c.get("reroll_ev", 0.0)) >= 0.45 or slot_p_up.get(int(c["index"]), 0.0) >= 0.06)
        ]
        if phase1_cands:
            phase1_cands.sort(key=lambda c: float(c["score"]))
            reroll_indices = [int(c["index"]) for c in phase1_cands]
            primary = phase1_cands[0]
            p_idx = int(primary["index"])
            return {
                "action": "reroll",
                "phase": "riskless_free",
                "target_idx": p_idx,
                "reroll_indices": reroll_indices,
                "expected_gain": float(primary.get("reroll_ev", 0.0)),
                "upgrade_prob": slot_p_up.get(p_idx, 0.0),
                "pool_size": len(pool_scores),
                "reason": (
                    f"Đổi miễn phí ô #{p_idx + 1} ({primary['score']:.0f}đ) — giữ sàn #{best_idx + 1} "
                    f"(+EV {primary['reroll_ev']:.1f}đ, {int(round(slot_p_up.get(p_idx, 0.0) * 100))}% ra lõi tốt hơn)"
                ),
            }

        # Phase 2: Risky Best-Slot Reroll (ONLY if all other slots unavailable/rerolled & best < 64 & ΔEV >= 3.5)
        others_done = all(
            (int(o["index"]) in rerolled or o.get("reroll_available") is False)
            for o in choices
            if int(o["index"]) != best_idx
        )
        if (
            others_done
            and best_idx not in rerolled
            and best.get("reroll_available", True) is not False
            and float(best.get("confidence", 0.0)) >= 0.55
            and best_score < 64.0
            and float(best.get("reroll_ev", 0.0)) >= 3.5
        ):
            return {
                "action": "reroll",
                "phase": "risky_best",
                "target_idx": best_idx,
                "reroll_indices": [best_idx],
                "expected_gain": float(best.get("reroll_ev", 0.0)),
                "upgrade_prob": slot_p_up.get(best_idx, 0.0),
                "pool_size": len(pool_scores),
                "reason": (
                    f"Cả 3 lõi đều yếu (cao nhất {best_score:.0f}đ < 64đ) — đổi ô #{best_idx + 1} "
                    f"(+EV {best['reroll_ev']:.1f}đ)"
                ),
            }

        return {
            "action": "pick",
            "phase": "pick",
            "target_idx": best_idx,
            "reroll_indices": [],
            "expected_gain": 0.0,
            "upgrade_prob": slot_p_up.get(best_idx, 0.0),
            "pool_size": len(pool_scores),
            "reason": f"Chốt lõi #{best_idx + 1} ({best['name']} • {best_score:.0f}đ)",
        }

    def score_choices(
        self,
        raw_titles: List[str],
        target_comp: Optional[MetaComp],
        stage: str = "2-1",
        ctx: Optional[AugmentContext] = None,
        rerolled_slots: Optional[Set[int]] = None,
        comp_selector: Optional["DynamicCompSelector"] = None,
        card_tiers: Optional[List[str]] = None,
        reroll_available: Optional[List[bool]] = None,
    ) -> Dict[str, Any]:
        """Evaluate 3 Augment choices with 5-Factor Challenger scoring + Empirical EV reroll policy."""
        eff_ctx = ctx if ctx is not None else AugmentContext(stage=stage)
        if not eff_ctx.stage:
            eff_ctx.stage = stage
        rerolled_set = {int(x) for x in (rerolled_slots or set())}
        picked_infos = self.resolve_picked_augments(eff_ctx.picked_augments)
        directives = AugmentDirectives.from_augments(
            eff_ctx.picked_augments,
            equipped_items=eff_ctx.equipped_counts,
            db=self.db,
            item_bench=eff_ctx.item_bench,
        )

        raw_cards = list(raw_titles[:3])
        # Two-Pass Bilingual EN/VI Modal Language Lock:
        # All 2-3 augment cards in a modal share one client language (EN or VI). Compare aggregate EN-only vs VI-only
        # confidence across all cards so 1 noisy EN OCR card NEVER hijacks a short VI name ("Túi Mù II", "Kim Long")!
        locked_lang = ""
        card_matches: List[Tuple[Optional[AugmentInfo], float]] = []
        if len(raw_cards) >= 2:
            clean_cards = [str(raw or "").strip() for raw in raw_cards]
            vi_diacritic_cards = sum(
                1 for raw_s in clean_cards
                if any(ch.lower() in _VI_EXCLUSIVE_CHARS for ch in raw_s)
            )
            # Mathematically exact bilingual short-circuit: run the likely client language first;
            # if every card achieves 1.0 confidence and provably wins the language lock, skip the
            # opposite-language 366-augment fuzzy scan completely (0.00 score difference!).
            en_matches: List[Tuple[Optional[AugmentInfo], float]] = []
            vi_matches: List[Tuple[Optional[AugmentInfo], float]] = []
            short_circuited = False

            if vi_diacritic_cards >= 1:
                for idx, raw_s in enumerate(clean_cards):
                    t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
                    vi_matches.append(self.match_augment(raw_s, stage=eff_ctx.stage, tier_hint=t_hint, lang_hint="vi"))
                if all(a_v is not None and c_v >= 0.999 for a_v, c_v in vi_matches):
                    locked_lang = "vi"
                    card_matches = vi_matches
                    short_circuited = True
                else:
                    for idx, raw_s in enumerate(clean_cards):
                        t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
                        en_matches.append(self.match_augment(raw_s, stage=eff_ctx.stage, tier_hint=t_hint, lang_hint="en"))
            else:
                for idx, raw_s in enumerate(clean_cards):
                    t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
                    en_matches.append(self.match_augment(raw_s, stage=eff_ctx.stage, tier_hint=t_hint, lang_hint="en"))
                if all(a_e is not None and c_e >= 0.999 for a_e, c_e in en_matches):
                    locked_lang = "en"
                    card_matches = en_matches
                    short_circuited = True
                else:
                    for idx, raw_s in enumerate(clean_cards):
                        t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
                        vi_matches.append(self.match_augment(raw_s, stage=eff_ctx.stage, tier_hint=t_hint, lang_hint="vi"))

            if not short_circuited:
                en_agg = sum(float(c_e) for _, c_e in en_matches)
                vi_agg = sum(float(c_v) for _, c_v in vi_matches)
                en_strong = sum(1 for a_e, c_e in en_matches if a_e is not None and c_e >= 0.75)
                vi_strong = sum(1 for a_v, c_v in vi_matches if a_v is not None and c_v >= 0.75)
                en_score_lang = en_agg + 0.15 * en_strong
                vi_score_lang = vi_agg + 0.15 * vi_strong + 0.25 * vi_diacritic_cards

                if en_agg > 0.0 or vi_agg > 0.0:
                    if en_score_lang > vi_score_lang:
                        locked_lang = "en"
                        card_matches = en_matches
                    elif vi_score_lang > en_score_lang:
                        locked_lang = "vi"
                        card_matches = vi_matches
                    else:
                        locked_lang = "vi" if vi_diacritic_cards > 0 else "en"
                        card_matches = vi_matches if locked_lang == "vi" else en_matches
                else:
                    card_matches = [(None, 0.0) for _ in raw_cards]
        else:
            for idx, raw in enumerate(raw_cards):
                t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
                card_matches.append(self.match_augment(raw, stage=eff_ctx.stage, tier_hint=t_hint))

        choices: List[Dict[str, Any]] = []
        for idx, raw in enumerate(raw_cards):
            t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
            aug, conf = card_matches[idx]
            scored = self.score_single(
                aug,
                target_comp,
                eff_ctx,
                picked_infos,
                directives,
                comp_selector=comp_selector,
                raw_title=raw,
                confidence=conf,
            )
            avail = True
            if reroll_available is not None and idx < len(reroll_available):
                avail = bool(reroll_available[idx])
            if idx in rerolled_set:
                avail = False
            scored["index"] = idx
            scored["reroll_available"] = avail
            scored["reroll_recommended"] = False
            scored["reroll_ev"] = 0.0
            scored["is_best"] = False
            if t_hint and (aug is None or not scored.get("rarity")):
                scored["rarity"] = t_hint
            choices.append(scored)

        best = max(choices, key=lambda c: float(c["score"])) if choices else None
        best_idx = int(best["index"]) if best else 0
        reroll_plan = self.compute_reroll_policy(
            choices,
            target_comp,
            eff_ctx,
            picked_infos,
            directives,
            rerolled_slots=rerolled_set,
        )
        rec_action = str(reroll_plan.get("action") or "pick")
        reroll_indices = [int(i) for i in (reroll_plan.get("reroll_indices") or [])]
        reroll_set = set(reroll_indices)

        # Finalize is_best, reroll_recommended, action, badge for HUD rendering
        for c in choices:
            idx = int(c["index"])
            sc = float(c["score"])
            c["is_best"] = (idx == best_idx)
            c["reroll_recommended"] = (idx in reroll_set)
            if idx in reroll_set:
                c["action"] = "reroll"
                c["badge"] = "↻ NÊN ĐỔI Ô NÀY"
            elif c.get("pivot_comp_title") and sc >= 72.0:
                c["action"] = "pick" if c["is_best"] else "good"
                c["badge"] = "🔄 XOAY BÀI"
            elif c["is_best"] and (rec_action == "pick" or sc >= 82.0):
                c["action"] = "pick"
                c["badge"] = "★ CHỌN NGAY" if sc >= 78.0 else "✓ NÊN LẤY"
            elif sc >= 82.0:
                c["action"] = "good"
                c["badge"] = "★ RẤT MẠNH"
            elif sc >= 72.0:
                c["action"] = "good"
                c["badge"] = "✓ NÊN LẤY"
            elif sc >= 60.0:
                c["action"] = "ok"
                c["badge"] = "△ TẠM ĐƯỢC"
            elif c["is_best"] or not c.get("reroll_available", True):
                c["action"] = "pick" if c["is_best"] else "ok"
                c["badge"] = "✓ TỐT NHẤT HIỆN TẠI" if c["is_best"] else "△ YẾU (HẾT ĐỔI)"
            else:
                c["action"] = "reroll"
                c["badge"] = "↻ NÊN ĐỔI Ô NÀY"

        return {
            "stage": eff_ctx.stage,
            "hp": eff_ctx.hp,
            "gold": eff_ctx.gold,
            "picked_augments": list(eff_ctx.picked_augments),
            "comp_title": target_comp.title if target_comp else "",
            "modal_lang": locked_lang,
            "best_idx": best_idx,
            "best_name": best["name"] if best else "",
            "best_reason": best["reason"] if best else "",
            "reroll_indices": reroll_indices,
            "recommended_action": rec_action,
            "reroll_plan": reroll_plan,
            "choices": choices,
        }

    def rank_all_augments(
        self,
        target_comp: Optional[MetaComp],
        ctx: Optional[AugmentContext] = None,
        rarity_filter: str = "",
        stage_filter: str = "",
        category_filter: str = "",
    ) -> List[Dict[str, Any]]:
        """Score & rank all selectable Set 19 augments for AugmentAdvisorDialog Tab 2."""
        sf_norm = strip_accents(stage_filter or "").lower().strip()
        eff_stage = stage_filter.strip() if sf_norm not in ("", "all", "tat ca", "moi vong") else (ctx.stage if ctx else "2-1")
        if ctx is not None:
            eff_ctx = AugmentContext(
                stage=eff_stage,
                hp=ctx.hp,
                gold=ctx.gold,
                level=ctx.level,
                streak=ctx.streak,
                picked_augments=list(ctx.picked_augments),
                board_units=list(ctx.board_units),
                bench_units=list(ctx.bench_units),
                item_bench=list(ctx.item_bench),
                equipped_counts=dict(ctx.equipped_counts),
                live_players=list(ctx.live_players),
                overall_win_chance=ctx.overall_win_chance,
                contested_count=ctx.contested_count,
                round_timer_s=ctx.round_timer_s,
                allow_pivot=ctx.allow_pivot,
            )
        else:
            eff_ctx = AugmentContext(stage=eff_stage)

        picked_infos = self.resolve_picked_augments(eff_ctx.picked_augments)
        picked_uids = {str(getattr(p, "uid", "") or p.api_name or _canonical_token(p.name)).lower() for p in picked_infos}
        directives = AugmentDirectives.from_augments(
            eff_ctx.picked_augments,
            equipped_items=eff_ctx.equipped_counts,
            db=self.db,
            item_bench=eff_ctx.item_bench,
        )

        rf = strip_accents(rarity_filter or "").lower().strip()
        if rf in ("", "all", "tat ca"):
            rf = ""
        elif rf in ("bac", "silver"):
            rf = "silver"
        elif rf in ("vang", "gold"):
            rf = "gold"
        elif rf in ("kim cuong", "prismatic"):
            rf = "prismatic"

        sf = (stage_filter or "").strip()
        if strip_accents(sf).lower() in ("", "all", "tat ca", "moi vong"):
            sf = ""
        else:
            sf = _stage_bucket(sf)

        cf = strip_accents(category_filter or "").lower().strip()
        cf = {
            "": "",
            "all": "",
            "tat ca": "",
            "emblem": "trait",
            "an": "trait",
            "an toc/he": "trait",
            "item": "items",
            "trang bi": "items",
            "kinh te": "econ",
            "giao tranh": "combat",
            "anh hung": "hero",
        }.get(cf, cf)

        cands: List[AugmentInfo] = []
        catalog = getattr(self.db, "augment_catalog", None)
        if catalog is not None and callable(getattr(catalog, "candidates", None)):
            try:
                cands = list(catalog.candidates(stage=sf, tier=rf.title() if rf else "") or [])
            except TypeError:
                try:
                    cands = list(catalog.candidates(sf, rf.title() if rf else "") or [])
                except Exception:
                    cands = []
            except Exception:
                cands = []
        if not cands:
            cands = [a for a in self.db.augments if not self._is_excluded_augment(a)]

        rows: List[Dict[str, Any]] = []
        seen_uid: Set[str] = set()
        for aug in cands:
            if self._is_excluded_augment(aug):
                continue
            uid_k = str(getattr(aug, "uid", "") or f"{aug.api_name}:{aug.name}").lower()
            if uid_k in seen_uid:
                continue
            seen_uid.add(uid_k)

            if rf and (aug.tier or "").lower() != rf:
                continue
            aug_rounds = getattr(aug, "rounds", None) or []
            if sf and aug_rounds and sf not in aug_rounds:
                continue

            arch = self._infer_archetypes(aug)
            cats = self._vi_categories(aug, arch)
            if cf:
                cat_norms = {strip_accents(c).lower() for c in cats} | arch
                if cf not in cat_norms and not any(cf in cn for cn in cat_norms):
                    continue

            row = self.score_single(
                aug,
                target_comp,
                eff_ctx,
                picked_infos,
                directives,
                comp_selector=None,
                raw_title=aug.name,
                confidence=1.0,
            )
            row["rounds"] = list(aug_rounds)
            row["traits"] = list(aug.traits or [])
            row["already_picked"] = (str(getattr(aug, "uid", "") or aug.api_name or _canonical_token(aug.name)).lower() in picked_uids)
            rows.append(row)

        rows.sort(
            key=lambda r: (
                float(r["score"]),
                -(float(r["avg_place"]) if r.get("avg_place") is not None else 4.55),
                r["name"],
            ),
            reverse=True,
        )
        return rows


# ---------------------------------------------------------------------------
# 3. Leveling & Roll Planners
# ---------------------------------------------------------------------------
class LevelingPlanner:
    """Decides optimal XP purchase ('F') timing respecting play style, stage, HP, gold, XP progress, and AugmentDirectives."""

    @staticmethod
    def should_buy_xp(
        stage: str,
        level: int,
        gold: int,
        hp: int,
        play_style: str = "Fast 8",
        directives: Optional[AugmentDirectives] = None,
        cur_xp: int = 0,
        max_xp: int = 0,
        board_stabilized: bool = False,
        streak: int = 0,
        step_guide: Optional[Any] = None,
        target_comp: Optional[MetaComp] = None,
    ) -> Tuple[bool, str]:
        d = directives or AugmentDirectives()
        if not getattr(d, "can_buy_xp", True):
            return False, ""
        xp_cost = max(1, int(getattr(d, "xp_cost", 4) or 4))
        xp_gain = 4 + max(0, int(getattr(d, "xp_bonus_per_buy", 0) or 0))
        if (max_xp == 0 and cur_xp == 0 and level >= 10) or level >= 10 or gold < xp_cost:
            return False, ""
        s_num, r_num = parse_stage(stage) or (2, 1)
        ps = (play_style or "Fast 8").lower()
        cap = int(d.interest_cap)
        eco_cap = effective_eco_cap(d, hp)

        bp = _lookup_tier_s_blueprint(target_comp) or {}
        level_timings = _extract_level_timings(step_guide, target_comp)
        pending_unlock_rolls = int(_sg_attr(step_guide, "pending_unlock_rolls", 0) or 0)
        sg_sup = _sg_attr(step_guide, "suppress_stage2_xp", None)
        suppress_s2 = bool(sg_sup) if sg_sup is not None else bool(bp.get("suppress_stage2_xp", False))
        hold_gold_target = int(_sg_attr(step_guide, "hold_gold_target", 0) or 0)

        # Stage 2 Unlock Protection (e.g. 431000 / 431005 / 431010 or Seraphine 4-roll unlock):
        # suppress ALL Stage 2 BUY_XP (2-1..2-7 incl. Krugs) so natural Lv4 -> Lv5@3-1 -> Lv6@3-2/3-3!
        if s_num == 2 and (pending_unlock_rolls > 0 or suppress_s2):
            return False, ""

        # Pyke 85g Hold: pause non-emergency BUY_XP at Lv8+ whenever buying XP would dip gold below 85g!
        if hold_gold_target >= 85 and (gold - xp_cost) < max(85, hold_gold_target) and hp >= 40 and level >= 8:
            return False, ""

        cur_xp_i = max(0, int(cur_xp or 0))
        max_xp_i = max(0, int(max_xp or 0))
        xp_rem = (max_xp_i - cur_xp_i) if (max_xp_i > 0 and max_xp_i > cur_xp_i) else 0
        gold_to_lvl = (((xp_rem + xp_gain - 1) // xp_gain) * xp_cost) if xp_rem > 0 else 0

        # Slow Roll comps (lvl 5 / lvl 6 / lvl 7): strict reroll level discipline (NEVER push past target_lvl until 3★ stabilized!)
        for target_lvl in (5, 6, 7):
            if f"lvl {target_lvl}" in ps or f"lv{target_lvl}" in ps or f"lv {target_lvl}" in ps:
                if level < target_lvl:
                    if target_lvl == 5:
                        # Preserve 55% 1-cost shop odds at Lv4 for 3-1 roll! NEVER buy XP before Lv5!
                        return False, ""
                    lv4_stage = level_timings.get(4, (2, 1))
                    lv5_stage = level_timings.get(5, (2, 5))
                    lv6_stage = level_timings.get(6, (3, 2))
                    lv7_stage = level_timings.get(7, (4, 1))
                    # Empirical Lv6 timing guard (e.g. 431005 hits Lv6 at 3-3, NOT 3-2)
                    if (
                        target_lvl == 6
                        and level == 5
                        and 6 in level_timings
                        and lv6_stage > (3, 2)
                        and (s_num, r_num) < lv6_stage
                        and hp > 40
                    ):
                        return False, ""
                    # Never break interest when <=2 XP away from natural level-up unless urgent
                    if cap > 0 and 0 < xp_rem <= 2 and breaks_interest(gold, xp_cost, eco_cap) and streak < 3 and hp > 35:
                        return False, ""
                    if gold >= eco_cap + xp_cost:
                        return True, f"Dư lãi ({gold}g) -> đẩy lên mốc Slow Roll Lv{target_lvl}"
                    # Partial-XP guard for Slow Roll lvl 6/7: never buy partial XP below eco_cap + xp_cost if gold < gold_to_lvl
                    if cap > 0 and gold_to_lvl > 0 and gold < gold_to_lvl and hp > 25:
                        return False, ""
                    if target_lvl == 6:
                        if level < 4 and (s_num, r_num) >= lv4_stage and gold >= 8:
                            if gold >= 14 or not breaks_interest(gold, xp_cost, eco_cap) or streak >= 2 or gold < 10:
                                return True, "Lộ trình Slow Roll Lv6 (2-1) -> lên Cấp 4"
                        if level < 5 and (s_num, r_num) >= lv5_stage:
                            if lv5_stage >= (3, 1):
                                if gold >= max(8, gold_to_lvl):
                                    return True, f"Lộ trình Slow Roll Lv6 ({lv5_stage[0]}-{lv5_stage[1]}) -> lên Cấp 5"
                            elif gold >= 12 and (streak > -2 or hp <= 50):
                                return True, "Lộ trình Slow Roll Lv6 (2-5) -> lên Cấp 5"
                        if (s_num, r_num) >= lv6_stage and gold >= max(20, gold_to_lvl):
                            if (gold_to_lvl > 0 and (gold - gold_to_lvl) >= 20) or (gold_to_lvl == 0 and (gold - xp_cost) >= 30) or hp <= 40:
                                return True, f"Đạt vòng {lv6_stage[0]}-{lv6_stage[1]} -> lên Cấp 6 mở đỉnh 40% tướng 2 vàng!"
                        return False, ""
                    # target_lvl == 7
                    if level < 4 and (s_num, r_num) >= lv4_stage and gold >= 8:
                        if gold >= 14 or not breaks_interest(gold, xp_cost, eco_cap) or streak >= 2 or gold < 10:
                            return True, "Lộ trình Slow Roll Lv7 (2-1) -> lên Cấp 4"
                    if level < 5 and (s_num, r_num) >= lv5_stage:
                        if lv5_stage >= (3, 1):
                            if gold >= max(8, gold_to_lvl):
                                return True, f"Lộ trình Slow Roll Lv7 ({lv5_stage[0]}-{lv5_stage[1]}) -> lên Cấp 5"
                        elif gold >= 12 and (streak > -2 or hp <= 50):
                            return True, "Lộ trình Slow Roll Lv7 (2-5) -> lên Cấp 5"
                    if level < 6 and (s_num, r_num) >= lv6_stage and gold >= max(24, gold_to_lvl):
                        return True, f"Lộ trình Slow Roll Lv7 ({lv6_stage[0]}-{lv6_stage[1]}) -> lên Cấp 6"
                    if (s_num, r_num) >= lv7_stage and gold >= max(32, gold_to_lvl):
                        return True, f"Đạt vòng {lv7_stage[0]}-{lv7_stage[1]} -> lên Cấp 7 mở đỉnh 40% tướng 3 vàng!"
                    return False, ""

                # level >= target_lvl: ONLY push next level AFTER primary carries hit 3★ (board_stabilized)!
                if board_stabilized:
                    if gold >= eco_cap + xp_cost:
                        if level < 9:
                            return True, f"Đã chốt 3★ ở Lv{target_lvl} -> dư lãi đẩy Cấp {level + 1}!"
                        if level == 9 and s_num >= 5 and hp >= 35:
                            return True, "Đã chốt 3★ & ổn định Lv9 -> dư lãi đẩy Cấp 10!"
                    # Low-HP stabilized push: when 3★ core is already hit and HP <= 40, push XP immediately
                    # to unlock the next board slot (e.g. Lv7 -> Lv8 Aurora) instead of hoarding to 54g!
                    dual_lvls_xp: Set[int] = set()
                    raw_sg_dual_xp = _sg_attr(step_guide, "dual_roll_levels", None)
                    if isinstance(raw_sg_dual_xp, (list, tuple, set)):
                        for lv_x in raw_sg_dual_xp:
                            try:
                                dual_lvls_xp.add(int(lv_x))
                            except (TypeError, ValueError):
                                pass
                    elif bp.get("dual_roll_split") and isinstance(bp.get("roll_levels"), (list, tuple, set)):
                        for lv_x in bp["roll_levels"]:
                            try:
                                dual_lvls_xp.add(int(lv_x))
                            except (TypeError, ValueError):
                                pass
                    elif _comp_cluster_key(target_comp, step_guide) == "431010":
                        dual_lvls_xp.update((6, 7))
                    is_dual_roll_comp = len(dual_lvls_xp) >= 2
                    blocked_by_hold = (
                        hold_gold_target >= 85
                        and (gold - xp_cost) < max(85, hold_gold_target)
                        and hp >= 40
                    )
                    if (
                        hp <= 40
                        and (gold >= 8 or (0 < xp_rem <= xp_gain and gold >= xp_cost))
                        and (level == 7 or (level == 6 and not is_dual_roll_comp))
                        and not blocked_by_hold
                    ):
                        return True, f"Máu thấp ({hp} HP) & đã chốt 3★ -> đẩy ngay Cấp {level + 1} mở thêm ô tướng!"
                    # Empirical level_timings push once stabilized (e.g. 431010 Lv6->Lv7 at 4-5, 431064 Lv7->Lv8 at 4-6)
                    next_lvl = level + 1
                    emp_stage = level_timings.get(next_lvl)
                    if (
                        emp_stage is not None
                        and (s_num, r_num) >= emp_stage
                        and next_lvl <= 9
                        and gold >= max(24, gold_to_lvl)
                        and (gold_to_lvl == 0 or (gold - gold_to_lvl) >= 16 or hp <= 45)
                    ):
                        return True, f"Đạt mốc {emp_stage[0]}-{emp_stage[1]} & đã chốt 3★ -> đẩy Cấp {next_lvl}!"
                return False, ""

        # No-interest augments (Hustler / Going Long) -> pump XP aggressively until Lv8 or stabilized
        if cap == 0 and gold >= xp_cost and (level < 8 or (board_stabilized and (level < 9 or (level == 9 and s_num >= 5 and hp >= 35)))):
            return True, f"Lõi không lợi tức ({gold}g) -> đẩy XP lên Lv{level + 1}"

        # Pre-level 2-3 (1 buy away from Lv5 after passive +2 XP, preserving interest; skip on >=3 loss streak)
        if (
            (s_num, r_num) == (2, 3)
            and level == 4
            and 2 < xp_rem <= xp_gain + 2
            and gold >= 14
            and streak > -3
            and not breaks_interest(gold, xp_cost, eco_cap)
        ):
            return True, "Pre-level 2-3 đón shop Lv5"

        # Never break interest when <= 2 XP naturally levels next round unless protecting >=3 win streak or low HP
        if cap > 0 and 0 < xp_rem <= 2 and breaks_interest(gold, xp_cost, eco_cap) and streak < 3 and hp > 35:
            return False, ""

        # Big-streak economy protection (|streak| >= 5): preserve interest thresholds
        # unless pushing level to protect a strong win streak (streak >= 4, HP >= 70, >= 20g left)
        can_win_streak_push = (streak >= 4 and hp >= 70 and (gold - xp_cost) >= 20)
        if abs(streak) >= 5 and cap > 0 and hp > 30 and breaks_interest(gold, xp_cost, eco_cap):
            if not can_win_streak_push:
                return False, ""

        # Global Partial-XP leak guard: block buying partial XP below eco_cap + xp_cost when gold < gold_to_lvl (except emergency hp <= 25)
        if cap > 0 and gold < eco_cap + xp_cost and gold_to_lvl > 0 and gold < gold_to_lvl and hp > 25:
            return False, ""

        # Win-Streak Tempo Push: aggressively push Lv5 (2-5), Lv6 (3-1), or Lv7 (3-5) to protect win streak gold!
        if (streak >= 3 and hp >= 75) or can_win_streak_push:
            if (s_num, r_num) == (2, 5) and level < 5 and gold >= max(12, gold_to_lvl):
                return True, f"Chuỗi thắng +{streak} -> đẩy Cấp 5 giữ chuỗi!"
            if (s_num, r_num) == (3, 1) and level < 6 and gold >= max(24, gold_to_lvl):
                return True, f"Chuỗi thắng +{streak} -> đẩy sớm Cấp 6 (3-1) bảo vệ chuỗi!"
            if can_win_streak_push and (s_num, r_num) == (3, 5) and level < 7 and gold >= max(24, gold_to_lvl):
                return True, f"Chuỗi thắng +{streak} -> đẩy sớm Cấp 7 (3-5) bảo vệ chuỗi!"

        # Stabilized board Lv8 (or lower) -> push next level; Lv9 -> Lv10 unlocked at Stage 5+ when healthy
        if board_stabilized and gold >= eco_cap + xp_cost:
            if level < 9:
                return True, f"Đội hình Lv{level} đã ổn định (2★ carry) → đẩy Cấp {level + 1}!"
            if level == 9 and s_num >= 5 and hp >= 35:
                return True, f"Đội hình Lv9 đã ổn định (Stage {stage}) → đẩy Cấp 10!"

        # Standard / Fast 8 / Fast 9 breakpoints (aligned to empirical level_timings when provided!)
        t_lv4 = level_timings.get(4, (2, 1))
        t_lv5 = level_timings.get(5, (2, 5))
        t_lv6 = level_timings.get(6, (3, 2))
        t_lv7 = level_timings.get(7, (4, 1))
        t_lv8 = level_timings.get(8, (4, 2))
        if (s_num, r_num) >= t_lv4 and level < 4 and gold >= 8:
            if gold >= 14 or not breaks_interest(gold, xp_cost, eco_cap) or streak >= 2 or gold < 10:
                return True, f"Lộ trình chuẩn {t_lv4[0]}-{t_lv4[1]} -> lên Cấp 4"
        if (s_num, r_num) >= t_lv5 and level < 5 and gold >= 12:
            if streak > -2 or gold >= eco_cap + xp_cost or hp <= 50:
                return True, f"Lộ trình chuẩn {t_lv5[0]}-{t_lv5[1]} -> lên Cấp 5"
        if (s_num, r_num) >= t_lv6 and level < 6 and gold >= max(24, gold_to_lvl):
            return True, f"Lộ trình chuẩn {t_lv6[0]}-{t_lv6[1]} -> lên Cấp 6"
        if (s_num, r_num) >= t_lv7 and level < 7 and gold >= max(28, gold_to_lvl):
            return True, f"Lộ trình Fast 8 ({t_lv7[0]}-{t_lv7[1]}) -> lên Cấp 7"
        if (s_num, r_num) >= t_lv8 and level < 8 and gold >= max(32, gold_to_lvl):
            if gold_to_lvl == 0 or (gold - gold_to_lvl) >= 20 or hp <= 30:
                return True, f"Lộ trình Fast 8 ({t_lv8[0]}-{t_lv8[1]}) -> lên Cấp 8 xả bài"
        surplus_floor = eco_cap + xp_cost
        max_surplus_lvl = 10 if (board_stabilized and s_num >= 5 and hp >= 35) else (9 if "9" in ps else 8)
        if cap > 0 and gold >= surplus_floor and level < max_surplus_lvl:
            return True, f"Dư lãi ({gold}g ≥ {surplus_floor}g) -> mua XP ({xp_cost}g) lên Lv{level + 1}"
        if hp <= 30 and level == 7 and gold >= max(24, gold_to_lvl):
            return True, "Máu thấp -> đẩy Cấp 8 ổn định sân"
        return False, ""


class RollPlanner:
    """Decides when to roll ('D') or all-in roll-down respecting eco, stage, HP, stabilization, and AugmentDirectives."""

    @staticmethod
    def should_roll(
        stage: str,
        level: int,
        gold: int,
        hp: int,
        play_style: str = "Fast 8",
        has_unbought_target_in_shop: bool = False,
        directives: Optional[AugmentDirectives] = None,
        bench_full: bool = False,
        board_stabilized: bool = False,
        step_guide: Optional[Any] = None,
        target_comp: Optional[MetaComp] = None,
        has_free_roll: bool = False,
    ) -> Tuple[bool, str]:
        if has_unbought_target_in_shop:
            return False, ""
        s_num, r_num = parse_stage(stage) or (2, 1)

        # Seraphine 4-Roll Unlock (Stage 2-1..2-3): roll IMMEDIATELY even at Lv3/Lv4 (or with free roll)!
        pending_unlock_rolls = int(_sg_attr(step_guide, "pending_unlock_rolls", 0) or 0)
        eff_free_roll = bool(has_free_roll or _sg_attr(step_guide, "has_free_roll", False))
        if pending_unlock_rolls > 0 and (2, 1) <= (s_num, r_num) <= (2, 3) and (gold >= 2 or eff_free_roll):
            return True, f"Mở khóa Seraphine (còn {pending_unlock_rolls} lượt đổi trước chợ 2-4)"

        if gold < 2 and not eff_free_roll:
            return False, ""
        # Prevent wasteful rolling onto a full 9/9 bench unless emergency all-in
        if bench_full and hp > 25:
            return False, ""
        d = directives or AugmentDirectives()
        ps = (play_style or "Fast 8").lower()
        eco_cap = effective_eco_cap(d, hp)
        apply_lower_floor = bool(d.lower_roll_floor and (hp <= 45 or s_num >= 4))

        if d.interest_cap == 0:
            buy_buffer = 5 if level >= 8 else 3
            floor = 0
            min_roll_gold = 2 if hp <= 15 else (buy_buffer + 2)
        else:
            floor = max(20, eco_cap - (10 if apply_lower_floor else 0))
            min_roll_gold = floor + 2
        preserve_invested = (d.interest_cap > 0 and eco_cap > d.interest_cap and hp > 42)

        # Pyke 85g Hold: pause rolling whenever a roll would dip gold below 85g (unless emergency HP < 40)
        hold_gold_target = int(_sg_attr(step_guide, "hold_gold_target", 0) or 0)
        roll_cost = 0 if eff_free_roll else 2
        if hold_gold_target >= 85 and (gold - roll_cost) < max(85, hold_gold_target) and hp >= 40:
            return False, ""

        target_lvl = 0
        for tl in (5, 6, 7):
            if f"lvl {tl}" in ps or f"lv{tl}" in ps or f"lv {tl}" in ps:
                target_lvl = tl
                break

        # Stabilized slow-roll comp at Lv <= 7: all mandatory 3★s already hit — STOP rolling even at low HP
        # (<= 32) so gold pushes Lv8 to field the next cap unit (e.g. Aurora 2★) instead of burning infinite rolls!
        if board_stabilized and target_lvl in (5, 6, 7) and level <= 7:
            return False, "Đội hình 3★ đã ổn định — giữ vàng đẩy lên cấp"

        # Stabilized board below Lv9 -> stop rolling so eco pushes Lv9!
        if board_stabilized and level < 9 and hp > 32:
            return False, ""

        # Emergency All-In
        if (s_num >= 4 and hp <= 30) or (s_num >= 3 and hp <= 15):
            min_allin = min_roll_gold if d.interest_cap == 0 else 4
            if gold >= min_allin:
                return True, f"Xả vàng All-in cứu máu (HP {hp})"

        # Dual-Level Lv7 Reroll (431010 Renegade Qiyana: slow-roll above eco_floor or roll-down at HP <= 38 to finish Evelynn 3★ + Ekko 3★)
        bp = _lookup_tier_s_blueprint(target_comp) or {}
        dual_levels: Set[int] = set()
        raw_sg_dual = _sg_attr(step_guide, "dual_roll_levels", None)
        if isinstance(raw_sg_dual, (list, tuple, set)):
            for lv_x in raw_sg_dual:
                try:
                    dual_levels.add(int(lv_x))
                except (TypeError, ValueError):
                    pass
        elif bp.get("dual_roll_split") and isinstance(bp.get("roll_levels"), (list, tuple, set)):
            for lv_x in bp["roll_levels"]:
                try:
                    dual_levels.add(int(lv_x))
                except (TypeError, ValueError):
                    pass
        elif _comp_cluster_key(target_comp, step_guide) == "431010":
            dual_levels.update((6, 7))

        if level == 7 and 7 in dual_levels and not board_stabilized:
            if hp <= 38 and not preserve_invested and gold >= (min_roll_gold if d.interest_cap == 0 else 12):
                return True, f"Roll-Down Lv7 chốt Evelynn/Ekko 3★ (HP {hp})"
            if gold >= min_roll_gold:
                return True, f"Slow Roll Lv7 giữ lãi {floor}g chốt Evelynn/Ekko 3★"
            return False, ""

        # Slow Roll lvl 5 at 3-1 Lv4 (exploit 55% 1-cost odds!)
        if (
            target_lvl == 5
            and level == 4
            and (s_num, r_num) == (3, 1)
            and not board_stabilized
            and not preserve_invested
            and gold >= (34 if hp > 40 else 16)
        ):
            return True, f"Roll 3-1 Lv4 tận dụng tỉ lệ 55% tướng 1 vàng ({gold}g)"

        # Slow Roll comps (level >= target_lvl prevents deadlock if over-leveled/pivoted!)
        if target_lvl in (5, 6, 7):
            if level >= target_lvl and not board_stabilized:
                if gold >= min_roll_gold:
                    return True, f"Slow Roll giữ lãi {floor}g ở Lv{level}"
                return False, ""
            if level < 9:
                return False, ""

        is_fast_9 = "9" in ps

        # Fast 9 Lv8 discipline: save gold to reach Lv9 unless low HP / weak board
        if is_fast_9 and level == 8:
            if not preserve_invested and hp <= 48 and gold >= (min_roll_gold if d.interest_cap == 0 else 22):
                return True, f"Fast 9 roll ổn định máu Lv8 (HP {hp})"
            if not preserve_invested and hp <= 55 and not board_stabilized and gold >= (min_roll_gold if d.interest_cap == 0 else 32):
                return True, f"Fast 9 roll nhẹ giữ máu Lv8 (HP {hp})"
            return False, ""

        # Stage 3-2/3-5 & 4-2 Lv7 Stabilize Roll for Fast 8 / Fast 9
        if target_lvl == 0 and not board_stabilized and not preserve_invested:
            if (s_num, r_num) >= (4, 2) and level == 7 and hp <= 42 and gold >= (min_roll_gold if d.interest_cap == 0 else 22):
                return True, f"Roll ổn định Lv7 vòng {stage} (HP {hp}, giữ ≥20g)"
            if (s_num, r_num) >= (3, 2) and level in (6, 7) and hp <= 48 and gold >= (min_roll_gold if d.interest_cap == 0 else 32):
                return True, f"Roll ổn định Lv{level} vòng {stage} (HP {hp}, giữ ≥30g)"

        # Fast 8 Roll-Down (respect Invested+ 80g cap when healthy!)
        if level == 8 and not is_fast_9 and ((s_num, r_num) >= (4, 2) or hp <= 45):
            req_g = min_roll_gold if (d.interest_cap == 0 or preserve_invested) else 22
            if gold >= req_g:
                return True, "Fast 8 Roll-Down tìm Carry 4-5v 2★"
        if level >= 9:
            if (board_stabilized and hp >= 45 and s_num < 6) or preserve_invested:
                if gold >= min_roll_gold:
                    return True, f"Roll dư lãi nâng Carry 5v ở Lv{level}"
                return False, ""
            if gold >= (min_roll_gold if d.interest_cap == 0 else 20):
                return True, f"Roll nâng Carry 5v ở Lv{level}"
        if level >= 8 and not is_fast_9 and gold >= min_roll_gold:
            return True, f"Roll giữ lãi ở Lv{level}"
        return False, ""


# ---------------------------------------------------------------------------
# 4. Item Craft, Armory, Carousel & Artifact Planners
# ---------------------------------------------------------------------------
_VERSATILE_TEMPO_ITEMS: Set[str] = {
    "sunfirecape",
    "warmogsarmor",
    "gargoylestoneplate",
    "crownguard",
    "steadfastheart",
    "ionicspark",
    "spectralgauntlet",
    "evenshroud",
    "spearofshojin",
    "guinsoosrageblade",
    "redbuff",
}

_ARTIFACT_ROLE_MAP: Dict[str, str] = {
    normalize_item_key(a["key"]): str(a["role"]).lower()
    for a in ORNN_ARTIFACTS
    if normalize_item_key(a.get("key", "")) and a.get("role")
}

_AP_BRUISER_FALLBACK_KEYS: Set[str] = {
    "akali",
    "evelynn",
    "gwen",
    "jax",
    "katarina",
    "locke",
    "mordekaiser",
    "nunu",
    "rakan",
    "vladimir",
}

_TANK_FALLBACK_KEYS: Set[str] = {
    "alistar",
    "amumu",
    "annie",
    "braum",
    "drmundo",
    "ekko",
    "elise",
    "galio",
    "garen",
    "gragas",
    "illaoi",
    "kennen",
    "kobuko",
    "ksante",
    "leona",
    "lillia",
    "nasus",
    "olaf",
    "rell",
    "renekton",
    "sett",
    "shyvana",
    "swain",
    "taric",
    "thresh",
    "tibbers",
    "wukong",
    "yorick",
    "zac",
}

_BASE_COMPONENT_ROLE_MAP: Dict[str, str] = {
    "chainvest": "tank",
    "negatroncloak": "tank",
    "giantsbelt": "tank",
    "needlesslylargerod": "ap",
    "tearofthegoddess": "ap",
    "bfsword": "ad",
    "recurvebow": "ad",
    "sparringgloves": "flex",
    "spatula": "flex",
    "fryingpan": "flex",
}


def _base_bis_key(ik: str) -> str:
    """Map Radiant completed item keys ('spearofshojinradiant') to canonical base BIS key ('spearofshojin')."""
    nk = normalize_item_key(ik)
    if nk.endswith("radiant") and len(nk) > 7:
        base = normalize_item_key(nk[:-7])
        if base:
            return base
    return nk


def _is_emblem_incompatible_db(ck: str, ik: str, db: Optional[MetaTFTDatabase]) -> bool:
    """Return True if an Emblem item cannot legally be equipped onto champ_key (unit already has that trait)."""
    if not ck or not ik:
        return False
    nk = normalize_item_key(ik)
    if "emblem" not in nk:
        return False
    if db is not None:
        fn = getattr(db, "champ_has_incompatible_trait", None)
        if callable(fn):
            try:
                if fn(ck, nk):
                    return True
            except Exception:
                pass
        ch = (getattr(db, "champions", None) or {}).get(normalize_champ_key(ck))
        if ch and ch.traits:
            u_tr_toks = {re.sub(r"[^a-z0-9]", "", strip_accents(t).lower()) for t in ch.traits if t}
            if any(len(tok) >= 3 and tok in nk for tok in u_tr_toks):
                return True
    return False


def _effective_champ_role(ck: str, db: Optional[MetaTFTDatabase]) -> str:
    """Resolve effective itemization role: 'tank' | 'ap' | 'ad' | 'bruiser' | 'ap_bruiser'."""
    nk = normalize_champ_key(ck)
    ch = (getattr(db, "champions", None) or {}).get(nk) if (db is not None and nk) else None
    if ch is not None:
        r = str(getattr(ch, "role", "") or "").lower()
        raw_r = str(getattr(ch, "raw_role", "") or "").lower()
        if r == "tank":
            return "tank"
        if r == "bruiser":
            return "ap_bruiser" if ("magic" in raw_r or nk in _AP_BRUISER_FALLBACK_KEYS) else "bruiser"
        if r in ("ap", "ad"):
            return r
        return "bruiser" if int(getattr(ch, "attack_range", 1) or 1) <= 2 else "ad"
    if nk in _AP_BRUISER_FALLBACK_KEYS:
        return "ap_bruiser"
    if nk in _TANK_FALLBACK_KEYS:
        return "tank"
    return "ad"


@dataclass
class CompItemPlan:
    """Persistent per-comp BIS blueprint with 1-to-1 multiset subtraction and component reservation."""

    comp_id: str
    comp_title: str
    champ_bis: Dict[str, List[str]] = field(default_factory=dict)
    champ_priority: List[str] = field(default_factory=list)
    strict_bis_only: bool = True
    pinned: bool = True
    avoid_items: Dict[str, List[str]] = field(default_factory=dict)
    alt_builds: Dict[str, List[List[str]]] = field(default_factory=dict)
    built_in_anti_heal_champs: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.comp_id = str(self.comp_id or "").strip()
        self.comp_title = str(self.comp_title or self.comp_id).strip()
        norm_bis: Dict[str, List[str]] = {}
        for raw_ck, raw_items in (self.champ_bis or {}).items():
            ck = normalize_champ_key(str(raw_ck))
            if not ck or ck == "unknown":
                continue
            clean_items = [
                _base_bis_key(str(x))
                for x in (raw_items or [])
                if _base_bis_key(str(x))
                and _base_bis_key(str(x)) not in BASE_COMPONENTS_VI
                and _base_bis_key(str(x)) not in _ALL_CONSUMABLE_KEYS
            ]
            if clean_items:
                norm_bis[ck] = clean_items
        self.champ_bis = norm_bis

        prio: List[str] = []
        seen: Set[str] = set()
        for raw_ck in (self.champ_priority or []):
            ck = normalize_champ_key(str(raw_ck))
            if ck and ck in self.champ_bis and ck not in seen:
                prio.append(ck)
                seen.add(ck)
        for ck in self.champ_bis.keys():
            if ck not in seen:
                prio.append(ck)
                seen.add(ck)
        self.champ_priority = prio
        self.strict_bis_only = bool(self.strict_bis_only)
        self.pinned = bool(self.pinned)

        norm_avoid: Dict[str, List[str]] = {}
        for raw_ck, raw_its in (self.avoid_items or {}).items():
            ck = normalize_champ_key(str(raw_ck))
            if not ck or ck == "unknown":
                continue
            clean_av: List[str] = []
            for x in (raw_its or []):
                bk = _base_bis_key(str(x))
                if bk and bk not in clean_av:
                    clean_av.append(bk)
            if clean_av:
                norm_avoid[ck] = clean_av
        self.avoid_items = norm_avoid

        norm_alt: Dict[str, List[List[str]]] = {}
        for raw_ck, raw_builds in (self.alt_builds or {}).items():
            ck = normalize_champ_key(str(raw_ck))
            if not ck or ck == "unknown" or not raw_builds:
                continue
            builds_seq: List[Any] = (
                [raw_builds]
                if isinstance(raw_builds, (list, tuple)) and raw_builds and isinstance(raw_builds[0], str)
                else list(raw_builds)
            )
            clean_builds: List[List[str]] = []
            for b in builds_seq:
                if not isinstance(b, (list, tuple)):
                    continue
                cb = [
                    _base_bis_key(str(x))
                    for x in b
                    if _base_bis_key(str(x))
                    and _base_bis_key(str(x)) not in BASE_COMPONENTS_VI
                    and _base_bis_key(str(x)) not in _ALL_CONSUMABLE_KEYS
                ]
                if cb and cb not in clean_builds:
                    clean_builds.append(cb)
            if clean_builds:
                norm_alt[ck] = clean_builds
        self.alt_builds = norm_alt

        clean_ah: List[str] = []
        for raw_c in (self.built_in_anti_heal_champs or []):
            ck = normalize_champ_key(str(raw_c))
            if ck and ck != "unknown" and ck not in clean_ah:
                clean_ah.append(ck)
        self.built_in_anti_heal_champs = clean_ah

    @classmethod
    def from_meta_comp(
        cls,
        comp: MetaComp,
        db: Optional[MetaTFTDatabase] = None,
        strict_bis_only: bool = True,
    ) -> "CompItemPlan":
        """Build a pinned CompItemPlan from a MetaComp preserving Primary Carry #1 -> Main Tank priority."""
        _ = db
        comp_id = str(getattr(comp, "cluster_key", "") or getattr(comp, "title", "") or "").strip()
        comp_title = str(getattr(comp, "title", "") or comp_id).strip()
        champ_bis: Dict[str, List[str]] = {}
        champ_priority: List[str] = []
        for raw_ck, raw_items in ((getattr(comp, "items", None) or {}).items()):
            ck = normalize_champ_key(str(raw_ck))
            if not ck or ck == "unknown":
                continue
            clean_items = [
                _base_bis_key(str(x))
                for x in (raw_items or [])
                if _base_bis_key(str(x))
                and _base_bis_key(str(x)) not in BASE_COMPONENTS_VI
                and _base_bis_key(str(x)) not in _ALL_CONSUMABLE_KEYS
            ]
            if clean_items:
                champ_bis[ck] = clean_items
                if ck not in champ_priority:
                    champ_priority.append(ck)

        bp = _lookup_tier_s_blueprint(comp) or {}
        avoid_items: Dict[str, List[str]] = {}
        if isinstance(bp.get("avoid_items"), dict):
            for k_av, v_av in bp["avoid_items"].items():
                ck_av = normalize_champ_key(str(k_av))
                if ck_av and v_av:
                    avoid_items[ck_av] = [str(x) for x in v_av if x]

        built_in_anti_heal: List[str] = [
            normalize_champ_key(str(c))
            for c in (bp.get("built_in_anti_heal_champs") or [])
            if normalize_champ_key(str(c))
        ]

        alt_builds: Dict[str, List[List[str]]] = {}
        for alt_src in (getattr(comp, "alt_builds", None), bp.get("alt_builds")):
            if not isinstance(alt_src, dict):
                continue
            for k_ab, v_ab in alt_src.items():
                ck_ab = normalize_champ_key(str(k_ab))
                if not ck_ab or not v_ab:
                    continue
                dst_list = alt_builds.setdefault(ck_ab, [])
                for b in v_ab:
                    if isinstance(b, (list, tuple)):
                        cb = [_base_bis_key(str(x)) for x in b if _base_bis_key(str(x))]
                        if cb and cb not in dst_list:
                            dst_list.append(cb)
        # If blueprint supplies a cleaner non-debuff bis_items list (e.g. 431010 Ekko), include it in alt_builds!
        if isinstance(bp.get("bis_items"), dict):
            for k_bp, v_bp in bp["bis_items"].items():
                ck_bp = normalize_champ_key(str(k_bp))
                if not ck_bp or not v_bp:
                    continue
                cb_bp = [_base_bis_key(str(x)) for x in v_bp if _base_bis_key(str(x))]
                if cb_bp and cb_bp != champ_bis.get(ck_bp):
                    dst_list = alt_builds.setdefault(ck_bp, [])
                    if cb_bp not in dst_list:
                        dst_list.insert(0, cb_bp)

        return cls(
            comp_id=comp_id,
            comp_title=comp_title,
            champ_bis=champ_bis,
            champ_priority=champ_priority,
            strict_bis_only=bool(strict_bis_only),
            pinned=True,
            avoid_items=avoid_items,
            alt_builds=alt_builds,
            built_in_anti_heal_champs=built_in_anti_heal,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comp_id": self.comp_id,
            "comp_title": self.comp_title,
            "champ_bis": {ck: list(its) for ck, its in self.champ_bis.items()},
            "champ_priority": list(self.champ_priority),
            "strict_bis_only": bool(self.strict_bis_only),
            "pinned": bool(self.pinned),
            "avoid_items": {ck: list(its) for ck, its in self.avoid_items.items()},
            "alt_builds": {ck: [list(b) for b in builds] for ck, builds in self.alt_builds.items()},
            "built_in_anti_heal_champs": list(self.built_in_anti_heal_champs),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CompItemPlan":
        if not isinstance(d, dict):
            return cls(comp_id="", comp_title="")
        raw_bis = d.get("champ_bis") if isinstance(d.get("champ_bis"), dict) else {}
        raw_prio = d.get("champ_priority") if isinstance(d.get("champ_priority"), (list, tuple)) else []
        raw_avoid = d.get("avoid_items") if isinstance(d.get("avoid_items"), dict) else {}
        raw_alt = d.get("alt_builds") if isinstance(d.get("alt_builds"), dict) else {}
        raw_ah = d.get("built_in_anti_heal_champs") if isinstance(d.get("built_in_anti_heal_champs"), (list, tuple)) else []
        return cls(
            comp_id=str(d.get("comp_id", "") or ""),
            comp_title=str(d.get("comp_title", "") or ""),
            champ_bis={str(k): list(v or []) for k, v in raw_bis.items()},
            champ_priority=[str(x) for x in raw_prio if x],
            strict_bis_only=bool(d.get("strict_bis_only", True)),
            pinned=bool(d.get("pinned", True)),
            avoid_items={str(k): list(v or []) for k, v in raw_avoid.items()},
            alt_builds={str(k): [list(b) for b in (v or []) if isinstance(b, (list, tuple))] for k, v in raw_alt.items()},
            built_in_anti_heal_champs=[str(x) for x in raw_ah if x],
        )

    def compute_remaining(
        self,
        board_units: Optional[Any] = None,
        bench_units: Optional[Any] = None,
        item_bench: Optional[Sequence[Any]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        active_debuffs: Optional[Set[str]] = None,
        avoid_items: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Compute 1-to-1 per-champion remaining BIS lists plus reserved/unreserved component pools."""
        per_champ_completed: Dict[str, Counter[str]] = {}
        per_champ_loose: Dict[str, Counter[str]] = {}
        total_unit_completed: Counter[str] = Counter()
        board_champ_keys: Set[str] = set()

        def _ingest_units(raw_units: Any, is_board: bool = False) -> None:
            if not raw_units:
                return
            vals = raw_units.values() if isinstance(raw_units, dict) else raw_units
            for u in vals:
                if isinstance(u, dict):
                    uk = normalize_champ_key(str(u.get("key", "")))
                    raw_its = list(u.get("items") or [])
                else:
                    uk = normalize_champ_key(str(getattr(u, "key", "")))
                    raw_its = list(getattr(u, "items", None) or [])
                if not uk or uk == "unknown":
                    continue
                if is_board:
                    board_champ_keys.add(uk)
                norm_its = [normalize_item_key(str(x)) for x in raw_its if normalize_item_key(str(x))]
                if not norm_its:
                    continue
                tg = next((k for k in norm_its if k in ("thiefsgloves", "thiefsglovesradiant")), None)
                if tg is not None:
                    bk_tg = _base_bis_key(tg)
                    per_champ_completed.setdefault(uk, Counter())[bk_tg] += 1
                    total_unit_completed[bk_tg] += 1
                    continue
                for ik in norm_its:
                    if ik in _ALL_CONSUMABLE_KEYS or is_non_equippable_special_item(ik):
                        continue
                    if ik in BASE_COMPONENTS_VI:
                        per_champ_loose.setdefault(uk, Counter())[ik] += 1
                    else:
                        bk = _base_bis_key(ik)
                        per_champ_completed.setdefault(uk, Counter())[bk] += 1
                        total_unit_completed[bk] += 1

        _ingest_units(board_units, is_board=True)
        _ingest_units(bench_units, is_board=False)

        # Extra equipped items present in equipped_counts beyond parsed board/bench units
        eq_completed_total: Counter[str] = Counter()
        for raw_k, cnt in (equipped_counts or {}).items():
            nk = normalize_item_key(str(raw_k))
            c_val = max(0, int(cnt or 0))
            if not nk or c_val <= 0 or nk in BASE_COMPONENTS_VI or nk in _ALL_CONSUMABLE_KEYS:
                continue
            eq_completed_total[_base_bis_key(nk)] += c_val

        unassigned_equipped: Counter[str] = Counter()
        for bk, cnt in eq_completed_total.items():
            diff = cnt - total_unit_completed.get(bk, 0)
            if diff > 0:
                unassigned_equipped[bk] += diff

        # Running covered debuff set (active_debuffs + already equipped + built-in anti-heal on board)
        covered_debuffs: Set[str] = {str(x).lower().strip() for x in (active_debuffs or ()) if x}
        for bk in set(total_unit_completed.keys()) | set(eq_completed_total.keys()):
            dg_eq = _ITEM_TO_DEBUFF_GROUP.get(bk, "")
            if dg_eq:
                covered_debuffs.add(dg_eq)
        if self.built_in_anti_heal_champs and (board_champ_keys & set(self.built_in_anti_heal_champs)):
            covered_debuffs.add("burn")

        # Effective per-champion avoided trap items
        eff_avoid: Dict[str, Set[str]] = {}
        for src_av in (self.avoid_items, avoid_items):
            if not isinstance(src_av, dict):
                continue
            for raw_ck, raw_list in src_av.items():
                ck_av = normalize_champ_key(str(raw_ck))
                if not ck_av:
                    continue
                bucket = eff_avoid.setdefault(ck_av, set())
                for x in (raw_list or []):
                    cmk = _canon_item_match_key(str(x))
                    if cmk:
                        bucket.add(cmk)

        # Pass 1: 1-to-1 subtraction against each champion's OWN equipped items
        remaining_after_own: Dict[str, List[str]] = {}
        owned_champ_set = set(per_champ_completed.keys()) | set(per_champ_loose.keys())
        for ck in self.champ_priority:
            held_c = Counter(per_champ_completed.get(ck, Counter()))
            rem_list: List[str] = []
            for bis_k in self.champ_bis.get(ck, []):
                bk = _base_bis_key(bis_k)
                if held_c[bk] > 0:
                    held_c[bk] -= 1
                else:
                    rem_list.append(bk)
            remaining_after_own[ck] = rem_list
            # Items held on a champion NOT matching its own BIS don't satisfy other champs if already locked on a comp unit
            # Only items held on NON-comp temporary holders count toward unassigned_equipped!
        for uk, held_u in per_champ_completed.items():
            if uk not in self.champ_bis:
                unassigned_equipped += held_u

        # Pass 2: Subtract unassigned equipped items AND skip duplicate debuff items / avoid traps!
        # Prevents lower-priority tanks (e.g. 431010 Ekko) from hoarding duplicate Evenshroud/Ionic/Sunfire components!
        remaining_by_champ: Dict[str, List[str]] = {}
        for ck in self.champ_priority:
            ck_av_set = eff_avoid.get(ck, set())
            rem_list2: List[str] = []
            for bk in remaining_after_own.get(ck, []):
                if ck_av_set and _canon_item_match_key(bk) in ck_av_set:
                    continue
                dg = _ITEM_TO_DEBUFF_GROUP.get(bk, "")
                if dg and dg in covered_debuffs:
                    continue
                # Only allow unassigned equipped items to satisfy champions not already holding that item
                if unassigned_equipped[bk] > 0 and (ck not in owned_champ_set or not per_champ_completed.get(ck)):
                    unassigned_equipped[bk] -= 1
                    if dg:
                        covered_debuffs.add(dg)
                elif unassigned_equipped[bk] > 0 and not board_units and not bench_units:
                    unassigned_equipped[bk] -= 1
                    if dg:
                        covered_debuffs.add(dg)
                else:
                    rem_list2.append(bk)
                    if dg:
                        covered_debuffs.add(dg)
            remaining_by_champ[ck] = rem_list2

        # Parse item_bench into base components vs completed items
        bench_comps_list: List[str] = []
        bench_completed_avail: Counter[str] = Counter()
        for raw_entry in (item_bench or []):
            raw_k = raw_entry.get("key", "") if isinstance(raw_entry, dict) else str(raw_entry or "")
            if is_non_equippable_special_item(str(raw_k)):
                continue
            nk = normalize_item_key(str(raw_k))
            if not nk or nk in _ALL_CONSUMABLE_KEYS or is_non_equippable_special_item(nk):
                continue
            if nk in BASE_COMPONENTS_VI:
                bench_comps_list.append(nk)
            else:
                bench_completed_avail[_base_bis_key(nk)] += 1

        # Reserve base components required for remaining uncompleted BIS items (primary carry #1 vs all comp holders)
        reserved_primary_comps: Counter[str] = Counter()
        reserved_all_comps: Counter[str] = Counter()
        loose_rem_by_ck: Dict[str, Counter[str]] = {
            uk: Counter(cnts) for uk, cnts in per_champ_loose.items()
        }
        bench_done_rem = Counter(bench_completed_avail)

        for idx, ck in enumerate(self.champ_priority):
            c_loose = loose_rem_by_ck.get(ck)
            for bk in remaining_by_champ.get(ck, []):
                if bench_done_rem[bk] > 0:
                    bench_done_rem[bk] -= 1
                    continue
                rec = ITEM_TO_RECIPE.get(bk)
                if not rec:
                    continue
                for comp_req in rec:
                    if c_loose and c_loose[comp_req] > 0:
                        c_loose[comp_req] -= 1
                        continue
                    reserved_all_comps[comp_req] += 1
                    if idx == 0:
                        reserved_primary_comps[comp_req] += 1

        # Compute unreserved bench components after subtracting reserved_all_comps 1-to-1
        res_rem = Counter(reserved_all_comps)
        unreserved_bench_comps: List[str] = []
        for comp_k in bench_comps_list:
            if res_rem[comp_k] > 0:
                res_rem[comp_k] -= 1
            else:
                unreserved_bench_comps.append(comp_k)

        return {
            "remaining_by_champ": remaining_by_champ,
            "reserved_primary_comps": reserved_primary_comps,
            "reserved_all_comps": reserved_all_comps,
            "unreserved_bench_comps": unreserved_bench_comps,
        }


def is_item_role_allowed_for_champ(
    champ_key: str,
    item_key: str,
    db: Optional[MetaTFTDatabase],
    comp_item_plan: Optional[CompItemPlan] = None,
    target_comp: Optional[MetaComp] = None,
    allow_emergency_bruiser_on_tank: bool = False,
    avoid_items: Optional[Dict[str, List[str]]] = None,
) -> Tuple[bool, str]:
    """Canonical strict role & anti-trap guard preventing cross-role pollution and high-delta trap items."""
    ck = normalize_champ_key(str(champ_key or ""))
    if not ck or ck == "unknown":
        return False, "unknown_champ"
    if is_non_equippable_special_item(str(item_key or "")):
        return False, "non_equippable_item"
    nk = normalize_item_key(str(item_key or ""))
    if not nk or nk in _ALL_CONSUMABLE_KEYS or is_non_equippable_special_item(nk):
        return False, "invalid_item"
    base_k = _base_bis_key(nk)
    canon_k = _canon_item_match_key(nk)

    # 0) Hard Anti-Trap Guard: reject any (ck, base_ik) explicitly listed in avoid_items (plan / blueprint / caller)
    bp_role = _lookup_tier_s_blueprint(target_comp)
    avoid_sources = (
        avoid_items,
        getattr(comp_item_plan, "avoid_items", None) if comp_item_plan is not None else None,
        bp_role.get("avoid_items") if isinstance(bp_role, dict) else None,
    )
    for src_av in avoid_sources:
        if not isinstance(src_av, dict):
            continue
        for raw_c, raw_traps in src_av.items():
            if normalize_champ_key(str(raw_c)) != ck:
                continue
            for trap_it in (raw_traps or []):
                t_canon = _canon_item_match_key(str(trap_it))
                if t_canon and (t_canon == canon_k or t_canon == base_k):
                    return False, f"avoid_trap_{base_k}_on_{ck}"

    # 1) Explicit BIS in comp_item_plan or target_comp always allowed (unless incompatible emblem)
    if comp_item_plan is not None:
        plan_bis = comp_item_plan.champ_bis.get(ck) or []
        if plan_bis and (nk in plan_bis or base_k in {_base_bis_key(x) for x in plan_bis}):
            if "emblem" in nk and _is_emblem_incompatible_db(ck, nk, db):
                return False, "emblem_incompatible"
            return True, "explicit_bis"
    if target_comp is not None and getattr(target_comp, "items", None):
        for raw_k, raw_bis in (target_comp.items or {}).items():
            if normalize_champ_key(str(raw_k)) == ck:
                norm_set = {normalize_item_key(str(x)) for x in (raw_bis or []) if normalize_item_key(str(x))}
                base_set = {_base_bis_key(x) for x in norm_set}
                if nk in norm_set or base_k in base_set:
                    if "emblem" in nk and _is_emblem_incompatible_db(ck, nk, db):
                        return False, "emblem_incompatible"
                    return True, "explicit_bis"

    # 2) Special items: Tactician items, Emblems, Thief's Gloves
    if nk in TACTICIAN_ITEMS or base_k in TACTICIAN_ITEMS:
        bis_holders: Set[str] = set()
        if comp_item_plan is not None:
            bis_holders = set(comp_item_plan.champ_bis.keys())
        elif target_comp is not None and getattr(target_comp, "items", None):
            bis_holders = {
                normalize_champ_key(str(k))
                for k, v in (target_comp.items or {}).items()
                if normalize_champ_key(str(k)) and v
            }
        if ck in bis_holders:
            return False, "tactician_blocked_on_bis_holder"
        return True, "tactician_non_carry"

    if "emblem" in nk:
        if _is_emblem_incompatible_db(ck, nk, db):
            return False, "emblem_incompatible"
        return True, "emblem_compatible"

    if nk in ("thiefsgloves", "thiefsglovesradiant") or base_k == "thiefsgloves":
        return True, "thiefs_gloves"

    # 3) Strict effective role matrix
    eff_role = _effective_champ_role(ck, db)
    item_role = (
        ITEM_ROLE_MAP.get(base_k)
        or ITEM_ROLE_MAP.get(nk)
        or _ARTIFACT_ROLE_MAP.get(nk)
        or _ARTIFACT_ROLE_MAP.get(base_k)
        or _BASE_COMPONENT_ROLE_MAP.get(nk)
        or "flex"
    ).lower()

    if eff_role == "tank":
        if item_role == "tank":
            return True, "role_match_tank"
        if item_role == "bruiser" and allow_emergency_bruiser_on_tank:
            return True, "emergency_bruiser_on_tank"
        return False, f"forbid_{item_role}_on_tank"

    if eff_role == "ap":
        if item_role in ("ap", "flex"):
            return True, f"role_match_ap_{item_role}"
        return False, f"forbid_{item_role}_on_ap"

    if eff_role == "ad":
        if item_role in ("ad", "flex"):
            return True, f"role_match_ad_{item_role}"
        return False, f"forbid_{item_role}_on_ad"

    if eff_role == "bruiser":
        if item_role in ("bruiser", "ad", "tank", "flex"):
            return True, f"role_match_bruiser_{item_role}"
        return False, f"forbid_{item_role}_on_bruiser"

    if eff_role == "ap_bruiser":
        if item_role in ("ap", "bruiser", "tank", "flex"):
            return True, f"role_match_ap_bruiser_{item_role}"
        return False, f"forbid_{item_role}_on_ap_bruiser"

    return True, "role_default"


class ItemCraftPlanner:
    """Recommends & plans BIS item crafting and tempo slamming (zero-duplicate equipped subtraction)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    @staticmethod
    def _base_bis_key(ik: str) -> str:
        """Map Radiant completed item keys ('spearofshojinradiant') to their canonical base BIS key ('spearofshojin')."""
        nk = normalize_item_key(ik)
        if nk.endswith("radiant") and len(nk) > 7:
            base = normalize_item_key(nk[:-7])
            if base:
                return base
        return nk

    @classmethod
    def _debuff_group(cls, ik: str) -> str:
        base = cls._base_bis_key(ik)
        return _ITEM_TO_DEBUFF_GROUP.get(base, "")

    def _is_unique_per_champ(self, ik: str) -> bool:
        nk = normalize_item_key(ik)
        base = self._base_bis_key(nk)
        if nk in UNIQUE_PER_CHAMP_ITEMS or base in UNIQUE_PER_CHAMP_ITEMS:
            return True
        if "emblem" in nk:
            return True
        items_map = getattr(self.db, "items_map", None) or {}
        db_it = items_map.get(nk) or items_map.get(base) or {}
        return bool(db_it.get("unique", False))

    def _is_emblem_incompatible(self, ck: str, ik: str) -> bool:
        if not ck or not ik:
            return False
        fn = getattr(self.db, "champ_has_incompatible_trait", None)
        if callable(fn):
            try:
                if fn(ck, ik):
                    return True
            except Exception:
                pass
        if "emblem" in ik:
            ch = self.db.champions.get(normalize_champ_key(ck)) if (self.db and getattr(self.db, "champions", None)) else None
            if ch and ch.traits:
                u_tr_toks = {re.sub(r"[^a-z0-9]", "", strip_accents(t).lower()) for t in ch.traits if t}
                if any(len(tok) >= 3 and tok in ik for tok in u_tr_toks):
                    return True
        return False

    def _emblem_recipes(self) -> Dict[Tuple[str, str], str]:
        recipes: Dict[Tuple[str, str], str] = {}
        for pair, val in CRAFTABLE_EMBLEM_RECIPES.items():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                c1, c2 = normalize_item_key(str(pair[0])), normalize_item_key(str(pair[1]))
                ik_raw = val[0] if isinstance(val, (list, tuple)) and val else str(val or "")
                ik = normalize_item_key(str(ik_raw))
                if c1 and c2 and ik:
                    recipes[tuple(sorted((c1, c2)))] = ik
        fn = getattr(self.db, "get_dynamic_emblem_recipes", None)
        if callable(fn):
            try:
                for pair, ik in (fn() or {}).items():
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        c1, c2 = normalize_item_key(str(pair[0])), normalize_item_key(str(pair[1]))
                        nk = normalize_item_key(str(ik))
                        if c1 and c2 and nk:
                            recipes.setdefault(tuple(sorted((c1, c2))), nk)
            except Exception:
                pass
        return recipes

    def _build_comp_trait_matchers(self, target_comp: Optional[MetaComp]) -> Tuple[Set[str], Set[str]]:
        comp_trait_tokens: Set[str] = set()
        comp_traits_lower: Set[str] = set()
        if not target_comp:
            return comp_trait_tokens, comp_traits_lower
        for t in (target_comp.traits or []):
            tl = strip_accents(str(t)).lower().strip()
            if tl:
                comp_traits_lower.add(tl)
                tok = re.sub(r"[^a-z0-9]", "", tl)
                if len(tok) >= 3:
                    comp_trait_tokens.add(tok)
        for api_t, disp_t in (getattr(self.db, "traits_map", None) or {}).items():
            if strip_accents(str(disp_t)).lower().strip() in comp_traits_lower:
                api_clean = re.sub(r"^(?:da_|tft\d*_)", "", str(api_t).lower())
                api_clean = re.sub(r"\d+$", "", api_clean)
                api_tok = re.sub(r"[^a-z0-9]", "", strip_accents(api_clean).lower())
                if len(api_tok) >= 3:
                    comp_trait_tokens.add(api_tok)
        return comp_trait_tokens, comp_traits_lower

    def _matches_comp_emblem(
        self,
        ik: str,
        comp_trait_tokens: Set[str],
        comp_traits_lower: Set[str],
        entry: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not comp_trait_tokens and not comp_traits_lower:
            return False
        db_it = (getattr(self.db, "items_map", None) or {}).get(ik) or {}
        entry_name = str((entry or {}).get("name", ""))
        haystacks = [
            ik,
            re.sub(r"[^a-z0-9]", "", strip_accents(entry_name).lower()),
            re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("name", ""))).lower()),
            re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("en_name", ""))).lower()),
        ]
        for tok in comp_trait_tokens:
            if any(tok in h for h in haystacks if h):
                return True
        raw_names = [
            strip_accents(entry_name).lower(),
            strip_accents(str(db_it.get("name", ""))).lower(),
            strip_accents(str(db_it.get("en_name", ""))).lower(),
        ]
        return any(t in rn for t in comp_traits_lower if len(t) >= 3 for rn in raw_names if rn)

    def _ordered_comp_items(
        self,
        comp_items: Dict[str, List[str]],
        target_comp: Optional[MetaComp],
        owned_set: Set[str],
        pandora_items: bool,
    ) -> List[Tuple[str, List[str]]]:
        items_list = [(normalize_champ_key(ck) or ck, list(bis or [])) for ck, bis in comp_items.items()]
        if len(items_list) <= 1:
            return items_list
        if not pandora_items:
            # Always prioritize owned comp carries/tanks first while preserving MetaTFT carry order
            ranked_std = sorted(
                enumerate(items_list),
                key=lambda idx_pair: (1 if idx_pair[1][0] in owned_set else 0, -idx_pair[0]),
                reverse=True,
            )
            return [pair for _, pair in ranked_std]

        star_set = {
            normalize_champ_key(s)
            for s in ((getattr(target_comp, "stars", None) if target_comp else None) or [])
            if normalize_champ_key(s)
        }

        def _holder_priority(idx_pair: Tuple[int, Tuple[str, List[str]]]) -> Tuple[int, int]:
            idx_orig, (ck, bis_list) = idx_pair
            ch = self.db.champions.get(ck)
            cost = int(ch.cost) if ch else 1
            eff_tier = max(cost, 4) if ck in star_set else cost
            on_board = 1 if ck in owned_set else 0
            n_bis = min(3, len(bis_list))
            weight = n_bis * 25 + eff_tier * 22 + on_board * 18
            return (weight, -idx_orig)

        ranked = sorted(enumerate(items_list), key=_holder_priority, reverse=True)
        return [pair for _, pair in ranked]

    def _item_display_name(self, ik: str) -> str:
        if ik in ITEM_VI_NAMES:
            return ITEM_VI_NAMES[ik]
        db_it = (getattr(self.db, "items_map", None) or {}).get(ik) or {}
        if db_it.get("name"):
            return str(db_it["name"])
        base = self._base_bis_key(ik)
        if base != ik and base in ITEM_VI_NAMES:
            return f"{ITEM_VI_NAMES[base]} Ánh Sáng"
        return ik

    def get_item_craft_advice(
        self,
        item_bench: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        owned_board_champs: Optional[List[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        pandora_items: bool = False,
        hp: int = 100,
        stage: str = "2-1",
        board_units: Optional[Dict[str, Any]] = None,
        thief_gloves_priority: bool = False,
        slam_all_items: bool = False,
        comp_item_plan: Optional[CompItemPlan] = None,
        strict_bis_mode: Optional[bool] = None,
        step_guide: Optional[Any] = None,
        directives: Optional[AugmentDirectives] = None,
    ) -> List[Dict[str, Any]]:
        """Return structured item craft recommendations for the Liquid Glass top-left HUD."""
        st_parsed = parse_stage(stage)
        s_num_st, r_num_st = st_parsed if st_parsed is not None else (2, 1)
        is_stage1_pve = (st_parsed is not None and st_parsed[0] <= 1)

        if comp_item_plan is not None and bool(getattr(comp_item_plan, "champ_bis", None)):
            plan: Optional[CompItemPlan] = comp_item_plan
            eff_strict = bool(plan.strict_bis_only) if strict_bis_mode is None else bool(strict_bis_mode)
        elif target_comp is not None and getattr(target_comp, "items", None):
            eff_strict = True if strict_bis_mode is None else bool(strict_bis_mode)
            plan = CompItemPlan.from_meta_comp(target_comp, self.db, strict_bis_only=eff_strict)
        else:
            eff_strict = True if strict_bis_mode is None else bool(strict_bis_mode)
            plan = None

        bp = _lookup_tier_s_blueprint(target_comp) or {}

        # Remap replaced carries (e.g. 431005 missed-Seraphine Renata Escape: seraphine -> renataglasc)
        # inside a non-mutating copy of the working plan so replacement carries receive BIS & alt_builds directly!
        carry_replacements: Dict[str, str] = {}
        raw_cr = _sg_attr(step_guide, "carry_replacements", None)
        if isinstance(raw_cr, dict):
            for old_raw, new_raw in raw_cr.items():
                old_k = normalize_champ_key(str(old_raw or ""))
                new_k = normalize_champ_key(str(new_raw or ""))
                if old_k and new_k and old_k != "unknown" and new_k != "unknown" and old_k != new_k:
                    carry_replacements[old_k] = new_k
        if not carry_replacements and step_guide is not None and _comp_cluster_key(target_comp, step_guide) == "431005":
            sg_mand_r = _sg_attr(step_guide, "mandatory_3stars", None)
            sg_abt_r = _sg_attr(step_guide, "active_board_targets", None)
            if isinstance(sg_mand_r, (list, tuple, set)) and isinstance(sg_abt_r, (list, tuple, set)):
                mand_norm_r = {normalize_champ_key(str(c)) for c in sg_mand_r if c}
                abt_norm_r = {normalize_champ_key(str(c)) for c in sg_abt_r if c}
                if "seraphine" not in mand_norm_r and "renataglasc" in abt_norm_r:
                    carry_replacements["seraphine"] = "renataglasc"

        if plan is not None and carry_replacements:
            bp_bis_src = bp.get("bis_items") if isinstance(bp, dict) and isinstance(bp.get("bis_items"), dict) else {}
            bp_alt_src = bp.get("alt_builds") if isinstance(bp, dict) and isinstance(bp.get("alt_builds"), dict) else {}
            need_remap = any(
                (old_k in plan.champ_bis)
                or (old_k in plan.alt_builds)
                or (old_k in plan.champ_priority)
                or (old_k in bp_bis_src)
                for old_k in carry_replacements
            )
            if need_remap:
                new_bis: Dict[str, List[str]] = {}
                for ck_b, items_b in plan.champ_bis.items():
                    dst_ck = carry_replacements.get(ck_b, ck_b)
                    if dst_ck in new_bis:
                        for it_x in items_b:
                            if len(new_bis[dst_ck]) < 3 and it_x not in new_bis[dst_ck]:
                                new_bis[dst_ck].append(it_x)
                    else:
                        new_bis[dst_ck] = list(items_b)
                for old_k, new_k in carry_replacements.items():
                    if new_k not in new_bis and old_k in bp_bis_src:
                        fb_its = [self._base_bis_key(str(x)) for x in (bp_bis_src.get(old_k) or []) if self._base_bis_key(str(x))]
                        if fb_its:
                            new_bis[new_k] = fb_its

                new_prio: List[str] = []
                for ck_p in plan.champ_priority:
                    dst_p = carry_replacements.get(ck_p, ck_p)
                    if dst_p in new_bis and dst_p not in new_prio:
                        new_prio.append(dst_p)
                for new_k in carry_replacements.values():
                    if new_k in new_bis and new_k not in new_prio:
                        new_prio.append(new_k)

                new_alt: Dict[str, List[List[str]]] = {}
                for ck_a, builds_a in plan.alt_builds.items():
                    dst_a = carry_replacements.get(ck_a, ck_a)
                    dst_list = new_alt.setdefault(dst_a, [])
                    for b_a in builds_a:
                        cb_a = list(b_a)
                        if cb_a and cb_a not in dst_list:
                            dst_list.append(cb_a)
                for old_k, new_k in carry_replacements.items():
                    if new_k not in new_alt and old_k in bp_alt_src:
                        dst_list = new_alt.setdefault(new_k, [])
                        for b_a in (bp_alt_src.get(old_k) or []):
                            if isinstance(b_a, (list, tuple)):
                                cb_a = [self._base_bis_key(str(x)) for x in b_a if self._base_bis_key(str(x))]
                                if cb_a and cb_a not in dst_list:
                                    dst_list.append(cb_a)

                new_avoid: Dict[str, List[str]] = {
                    ck_av: list(v_av) for ck_av, v_av in plan.avoid_items.items()
                }
                for old_k, new_k in carry_replacements.items():
                    if old_k in plan.avoid_items:
                        dst_av = new_avoid.setdefault(new_k, [])
                        for it_av in plan.avoid_items[old_k]:
                            if it_av not in dst_av:
                                dst_av.append(it_av)

                new_ah = [carry_replacements.get(c, c) for c in plan.built_in_anti_heal_champs]
                plan = CompItemPlan(
                    comp_id=plan.comp_id,
                    comp_title=plan.comp_title,
                    champ_bis=new_bis,
                    champ_priority=new_prio,
                    strict_bis_only=plan.strict_bis_only,
                    pinned=plan.pinned,
                    avoid_items=new_avoid,
                    alt_builds=new_alt,
                    built_in_anti_heal_champs=new_ah,
                )

        cooking_pot_active = bool(
            (directives is not None and getattr(directives, "cooking_pot", False))
            or _sg_attr(step_guide, "cooking_pot", False)
        )

        # Merge anti-trap avoid_items from plan, Tier S blueprint, step_guide & Cooking Pot rules
        eff_avoid_raw: Dict[str, List[str]] = {}
        eff_avoid_canon: Dict[str, Set[str]] = {}
        for av_src in (
            getattr(plan, "avoid_items", None) if plan is not None else None,
            bp.get("avoid_items") if isinstance(bp, dict) else None,
            _sg_attr(step_guide, "avoid_items", None),
        ):
            if not isinstance(av_src, dict):
                continue
            for raw_c, raw_traps in av_src.items():
                ck_av = normalize_champ_key(str(raw_c))
                if not ck_av:
                    continue
                r_list = eff_avoid_raw.setdefault(ck_av, [])
                c_set = eff_avoid_canon.setdefault(ck_av, set())
                for t_it in (raw_traps or []):
                    bk_t = self._base_bis_key(str(t_it))
                    cm_t = _canon_item_match_key(str(t_it))
                    if bk_t and bk_t not in r_list:
                        r_list.append(bk_t)
                    if cm_t:
                        c_set.add(cm_t)
        if cooking_pot_active:
            eff_avoid_raw.setdefault("seraphine", []).append("bodyguardemblem")
            eff_avoid_canon.setdefault("seraphine", set()).add("bodyguardemblem")

        def _is_avoid_trap(ck: str, ik: str) -> bool:
            nk_c = normalize_champ_key(ck)
            av_s = eff_avoid_canon.get(nk_c)
            if not av_s:
                return False
            return _canon_item_match_key(ik) in av_s

        equipped: Counter[str] = Counter()
        active_debuffs: Set[str] = set()
        for raw_k, cnt in (equipped_counts or {}).items():
            nk = normalize_item_key(raw_k)
            c_val = max(0, int(cnt or 0))
            if nk and c_val > 0:
                equipped[nk] += c_val
                base_k = self._base_bis_key(nk)
                if base_k != nk:
                    equipped[base_k] += c_val
                dg = self._debuff_group(nk)
                if dg:
                    active_debuffs.add(dg)

        # Parse per-unit board state when board_units is provided (enables verified-only recipients, capacity, unique, emblem & H5!)
        unit_records: List[Dict[str, Any]] = []
        if board_units:
            vals = board_units.values() if isinstance(board_units, dict) else board_units
            for u in vals:
                if isinstance(u, dict):
                    raw_ck = u.get("key", "")
                    star = max(1, int(u.get("star", 1) or 1))
                    raw_its = list(u.get("items") or [])
                    identity_verified = bool(u.get("identity_verified", True))
                else:
                    raw_ck = getattr(u, "key", "")
                    star = max(1, int(getattr(u, "star", 1) or 1))
                    raw_its = list(getattr(u, "items", None) or [])
                    identity_verified = bool(getattr(u, "identity_verified", True))
                uk = normalize_champ_key(str(raw_ck))
                if not uk or uk == "unknown":
                    continue
                norm_its = [normalize_item_key(str(x)) for x in raw_its if normalize_item_key(str(x))]
                has_tg = any(x in ("thiefsgloves", "thiefsglovesradiant") for x in norm_its)
                if has_tg:
                    tg_k = next(x for x in norm_its if x in ("thiefsgloves", "thiefsglovesradiant"))
                    completed_list = [tg_k]
                    loose_list: List[str] = []
                else:
                    completed_list = [x for x in norm_its if x not in BASE_COMPONENTS_VI]
                    loose_list = [x for x in norm_its if x in BASE_COMPONENTS_VI]
                for ci_k in completed_list:
                    dg = self._debuff_group(ci_k)
                    if dg:
                        active_debuffs.add(dg)
                unit_records.append({
                    "ck": uk,
                    "star": star,
                    "completed": completed_list,
                    "loose": loose_list,
                    "has_tg": has_tg,
                    "identity_verified": identity_verified,
                })
        has_board_units = len(unit_records) > 0

        # Built-in Anti-Heal (e.g. Annie on board -> burn already covered so Annie never gets Sunfire & Ashe never gets Red Buff!)
        anti_heal_champs: Set[str] = {"annie"}
        if plan is not None and getattr(plan, "built_in_anti_heal_champs", None):
            anti_heal_champs.update(normalize_champ_key(c) for c in plan.built_in_anti_heal_champs if c)
        if isinstance(bp, dict) and bp.get("built_in_anti_heal_champs"):
            anti_heal_champs.update(normalize_champ_key(c) for c in bp["built_in_anti_heal_champs"] if c)
        sg_ah = _sg_attr(step_guide, "built_in_anti_heal_champs", None)
        if isinstance(sg_ah, (list, tuple, set)):
            anti_heal_champs.update(normalize_champ_key(c) for c in sg_ah if c)
        board_present_keys = (
            {r["ck"] for r in unit_records}
            if has_board_units
            else {normalize_champ_key(c) for c in (owned_board_champs or []) if c and normalize_champ_key(c) != "unknown"}
        )
        if board_present_keys & anti_heal_champs:
            active_debuffs.add("burn")

        def _unit_can_hold(
            rec: Dict[str, Any],
            ik: str,
            for_pair_craft: bool = False,
            loose_match: str = "",
            allow_unverified: bool = False,
        ) -> bool:
            # ONLY verified board units may receive active item crafts/equips (unless explicitly opted in for unique unlock target)!
            if not allow_unverified and not rec.get("identity_verified", True):
                return False
            uk = rec["ck"]
            if rec["has_tg"]:
                return False
            nk = normalize_item_key(ik)
            base_k = self._base_bis_key(nk)
            if nk in ("thiefsgloves", "thiefsglovesradiant"):
                return len(rec["completed"]) == 0 and len(rec["loose"]) == 0
            if "emblem" in nk:
                if self._is_emblem_incompatible(uk, nk):
                    return False
                if any(x == nk or self._base_bis_key(x) == base_k for x in rec["completed"]):
                    return False
            if self._is_unique_per_champ(nk):
                if any(x == nk or self._base_bis_key(x) == base_k for x in rec["completed"]):
                    return False
            if loose_match:
                return loose_match in rec["loose"] and len(rec["completed"]) < 3
            if for_pair_craft:
                return len(rec["completed"]) < 3 and len(rec["loose"]) == 0
            return (len(rec["completed"]) + len(rec["loose"])) < 3

        def _find_unit_record_for(ck: str, ik: str, for_pair_craft: bool = False, loose_match: str = "") -> Optional[Dict[str, Any]]:
            if not has_board_units:
                return None
            cands = [r for r in unit_records if r["ck"] == ck and _unit_can_hold(r, ik, for_pair_craft=for_pair_craft, loose_match=loose_match)]
            if not cands:
                return None
            cands.sort(key=lambda r: (r["star"], -len(r["completed"])), reverse=True)
            return cands[0]

        def _champ_available(ck: str, ik: str, for_pair_craft: bool = False) -> bool:
            if "emblem" in ik and self._is_emblem_incompatible(ck, ik):
                return False
            if not has_board_units:
                return True
            if not any(r["ck"] == ck for r in unit_records):
                return True  # Unowned target ('GIỮ ĐỒ' / 'TẠM GIỮ')
            return _find_unit_record_for(ck, ik, for_pair_craft=for_pair_craft) is not None

        def _record_item_on(rec: Optional[Dict[str, Any]], ik: str, consumed_loose: str = "") -> None:
            if rec is None:
                return
            nk = normalize_item_key(ik)
            if consumed_loose and consumed_loose in rec["loose"]:
                rec["loose"].remove(consumed_loose)
            if nk in ("thiefsgloves", "thiefsglovesradiant"):
                rec["has_tg"] = True
            if nk in BASE_COMPONENTS_VI:
                rec["loose"].append(nk)
            else:
                rec["completed"].append(nk)

        if plan is not None:
            rem_plan_info = plan.compute_remaining(
                board_units=board_units,
                bench_units=None,
                item_bench=item_bench,
                equipped_counts=equipped_counts,
                active_debuffs=active_debuffs,
                avoid_items=eff_avoid_raw,
            )
            remaining_by_champ: Dict[str, List[str]] = {
                ck_p: list(its_p) for ck_p, its_p in rem_plan_info["remaining_by_champ"].items()
            }
            champ_priority: List[str] = list(plan.champ_priority)
            comp_item_holders: Set[str] = set(plan.champ_bis.keys())
        else:
            remaining_by_champ = {}
            champ_priority = []
            comp_item_holders = set()

        # When board_units is provided, ONLY verified board units count as active board recipients!
        if has_board_units:
            verified_from_board = [r["ck"] for r in unit_records if r["identity_verified"]]
            owned_set = set(verified_from_board)
            known_board = list(verified_from_board)
        else:
            owned_set = {normalize_champ_key(c) or c for c in (owned_board_champs or []) if c and normalize_champ_key(c) != "unknown"}
            known_board = [
                normalize_champ_key(ck)
                for ck in (owned_board_champs or [])
                if ck and normalize_champ_key(ck) != "unknown"
            ]

        # Explicit designated item holders from step_guide.item_holder_map ({unowned_carry: holder | [holders]})
        explicit_holder_map: Dict[str, List[str]] = {}
        raw_ihm = _sg_attr(step_guide, "item_holder_map", None) or _sg_attr(step_guide, "item_holders", None)
        if isinstance(raw_ihm, dict):
            for raw_carry, raw_h in raw_ihm.items():
                cck = normalize_champ_key(str(raw_carry or ""))
                if not cck or cck == "unknown" or cck in carry_replacements:
                    continue
                h_seq = [raw_h] if isinstance(raw_h, str) else (list(raw_h) if isinstance(raw_h, (list, tuple, set)) else [])
                clean_h: List[str] = []
                for h_item in h_seq:
                    hck = normalize_champ_key(str(h_item or ""))
                    if hck and hck != "unknown" and hck not in clean_h:
                        clean_h.append(hck)
                if clean_h:
                    explicit_holder_map[cck] = clean_h

        def _find_explicit_holder_for(
            carry_ck: str,
            ik: str,
            for_pair_craft: bool = False,
            loose_match: str = "",
        ) -> Tuple[str, Optional[Dict[str, Any]]]:
            if carry_ck in owned_set:
                return "", None
            for h_ck in explicit_holder_map.get(carry_ck, []):
                if h_ck not in owned_set or _is_avoid_trap(h_ck, ik):
                    continue
                if has_board_units:
                    h_rec = _find_unit_record_for(h_ck, ik, for_pair_craft=for_pair_craft, loose_match=loose_match)
                    if h_rec is not None:
                        return h_ck, h_rec
                else:
                    return h_ck, None
            return "", None

        comp_trait_tokens, comp_traits_lower = self._build_comp_trait_matchers(target_comp)
        emblem_recipes = self._emblem_recipes()
        emblem_item_to_recipe: Dict[str, Tuple[str, str]] = {ik: pair for pair, ik in emblem_recipes.items()}

        # Gather available components & completed items on bench (skip consumables & Set 19 non-equippable special items)
        bench_comps: List[str] = []
        bench_completed: List[str] = []
        for it in item_bench:
            raw_key = it.get("key", "") if isinstance(it, dict) else str(it or "")
            if is_non_equippable_special_item(str(raw_key)):
                continue
            k = normalize_item_key(str(raw_key))
            if not k or k in _ALL_CONSUMABLE_KEYS or is_non_equippable_special_item(k):
                continue
            if k in BASE_COMPONENTS_VI:
                bench_comps.append(k)
            else:
                bench_completed.append(k)

        advice: List[Dict[str, Any]] = []
        used_comp_indices: set[int] = set()
        used_completed_indices: set[int] = set()

        def _pick_non_carry_trait_bot(item_key_for_check: str = "tacticianscrown") -> Tuple[str, str]:
            cands: List[Tuple[Tuple[int, int, int], str]] = []
            pool_ck = [r["ck"] for r in unit_records if _unit_can_hold(r, item_key_for_check, for_pair_craft=True)] if has_board_units else list(known_board)
            for ck in pool_ck:
                if not ck or ck == "unknown":
                    continue
                ch = self.db.champions.get(ck)
                cost = int(ch.cost) if ch else 1
                is_non_carry = 1 if ck not in comp_item_holders else 0
                cands.append(((is_non_carry, -cost, 0), ck))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                best_bot = cands[0][1]
                ch = self.db.champions.get(best_bot)
                return best_bot, (ch.name if ch else best_bot.title())
            return "", "Tướng kích hệ (không phải Carry)"

        def _bis_slot_protected(ck: str, rec: Optional[Dict[str, Any]] = None) -> bool:
            """Return True if equipping an off-BIS item onto ck would steal a reserved BIS slot."""
            if int(hp) <= 25 or s_num_st >= 5:
                return False
            rem_need = len(remaining_by_champ.get(ck, []))
            if rem_need <= 0:
                return False
            if rec is not None:
                free_slots = max(0, 3 - (len(rec["completed"]) + len(rec["loose"])))
            else:
                free_slots = 3
            return free_slots <= rem_need

        def _compute_needed_comps_for_champs(target_cks: Sequence[str]) -> Counter[str]:
            """Count base components still needed by target_cks' unfulfilled remaining BIS (subtracting loose on verified units)."""
            need_c: Counter[str] = Counter()
            loose_by_ck: Dict[str, Counter[str]] = {}
            for r in unit_records:
                if r["identity_verified"] and r["loose"]:
                    c_l = loose_by_ck.setdefault(r["ck"], Counter())
                    for lc in r["loose"]:
                        c_l[lc] += 1
            for ck_t in target_cks:
                c_loose = loose_by_ck.get(ck_t)
                for bis_k in remaining_by_champ.get(ck_t, []):
                    rec_b = ITEM_TO_RECIPE.get(bis_k) or emblem_item_to_recipe.get(bis_k)
                    if not rec_b:
                        continue
                    for comp_req in rec_b:
                        if c_loose and c_loose[comp_req] > 0:
                            c_loose[comp_req] -= 1
                        else:
                            need_c[comp_req] += 1
            return need_c

        # 0) Tactician's Crown / Cape / Shield (+1 team size!) -> HIGH priority EVEN under Pandora's Items!
        # Always target a non-carry trait-bot (prefer_non_carry=True) so it NEVER steals Main Carry's 3rd combat slot!
        tactician_pairs = (
            ("spatula", "spatula", "tacticianscrown", "Vương Miện Chiến Thuật"),
            ("fryingpan", "fryingpan", "tacticiansshield", "Khiên Chiến Thuật"),
            ("fryingpan", "spatula", "tacticianscape", "Áo Choàng Chiến Thuật"),
        )
        for c1, c2, tac_ik, tac_vi in tactician_pairs:
            while True:
                idx1 = next((i for i, k in enumerate(bench_comps) if k == c1 and i not in used_comp_indices), None)
                if idx1 is None:
                    break
                idx2 = next((i for i, k in enumerate(bench_comps) if k == c2 and i != idx1 and i not in used_comp_indices), None)
                if idx2 is None:
                    break
                used_comp_indices.add(idx1)
                used_comp_indices.add(idx2)
                bot_ck, bot_name = _pick_non_carry_trait_bot(tac_ik)
                if bot_ck and has_board_units:
                    _record_item_on(_find_unit_record_for(bot_ck, tac_ik, for_pair_craft=True), tac_ik)
                advice.append({
                    "champ_key": bot_ck,
                    "champ_name": bot_name,
                    "item_key": tac_ik,
                    "item_name": tac_vi,
                    "components": [c1, c2],
                    "tag": "VƯƠNG MIỆN +1",
                    "priority": 96,
                    "prefer_non_carry": True,
                })

        # 0b) Stage 2 Unlock Mission Deadlock Breakers (Ashe 2-item Beach Pop & Kobuko Ziggs 2★ 1-item!)
        beachpop_reserved_cnt = 0
        beachpop_mission_id = ""
        raw_missions = _sg_attr(step_guide, "active_unlock_missions", None)
        if raw_missions is None:
            raw_missions = _sg_attr(step_guide, "unlock_missions", None)
        if isinstance(raw_missions, (list, tuple, set)) and raw_missions:
            annie_bis_pref = list(plan.champ_bis.get("annie", [])) if plan is not None else []
            if not annie_bis_pref:
                annie_bis_pref = ["crownguard", "gargoylestoneplate", "warmogsarmor", "spiritvisage"]
            ashe_bis_pref = list(plan.champ_bis.get("ashe", [])) if plan is not None else []
            if not ashe_bis_pref:
                ashe_bis_pref = ["deathblade", "infinityedge", "lastwhisper"]
            lulu_bis_pref = list(plan.champ_bis.get("lulu", [])) if plan is not None else []
            if not lulu_bis_pref:
                lulu_bis_pref = ["archangelsstaff", "bluebuff", "spearofshojin"]

            def _consume_remaining_bis_if_matched(item_k: str, candidate_carries: Sequence[str]) -> None:
                bk_m = self._base_bis_key(item_k)
                for c_m in candidate_carries:
                    rem_l = remaining_by_champ.get(c_m)
                    if rem_l and bk_m in rem_l:
                        rem_l.remove(bk_m)
                        return

            def _reserve_beachpop_stage2_components(req_it_cnt: int, mission_key: str) -> None:
                nonlocal beachpop_reserved_cnt, beachpop_mission_id
                if not (
                    s_num_st <= 2
                    and int(hp) > 60
                    and not slam_all_items
                    and len(bench_comps) <= 3
                    and (len(bench_comps) + len(bench_completed)) > 0
                ):
                    return
                need_res = max(1, int(req_it_cnt))
                for ci_r, ck_r in enumerate(bench_comps):
                    if need_res <= 0:
                        break
                    if ci_r not in used_comp_indices and ck_r not in ("spatula", "fryingpan"):
                        used_comp_indices.add(ci_r)
                        beachpop_reserved_cnt += 1
                        need_res -= 1
                if need_res > 0 and (len(bench_comps) + len(bench_completed)) <= 3:
                    for ci_c, ik_c in enumerate(bench_completed):
                        if need_res <= 0:
                            break
                        if (
                            ci_c not in used_completed_indices
                            and ik_c not in TACTICIAN_ITEMS
                            and "anvil" not in ik_c
                            and "tomeoftraits" not in ik_c
                        ):
                            used_completed_indices.add(ci_c)
                            beachpop_reserved_cnt += 1
                            need_res -= 1
                if beachpop_reserved_cnt > 0:
                    beachpop_mission_id = mission_key or "ashe_2_items_beachpop"

            for m in raw_missions:
                if bool(_sg_attr(m, "completed", False) or _sg_attr(m, "is_completed", False) or _sg_attr(m, "done", False) or _sg_attr(m, "unlocked", False)):
                    continue
                m_type = str(_sg_attr(m, "type", "") or _sg_attr(m, "kind", "") or _sg_attr(m, "mission_type", "") or "").lower().strip()
                m_id = str(_sg_attr(m, "id", "") or _sg_attr(m, "mission_id", "") or _sg_attr(m, "key", "") or "").lower().strip()
                # L13: Respect stage window (max_stage / urgent) so expired early-game unlock missions never hijack late-game carry BIS slams
                raw_max_st = _sg_attr(m, "max_stage", None)
                max_st_tuple: Optional[Tuple[int, int]] = None
                if isinstance(raw_max_st, (tuple, list)) and len(raw_max_st) >= 2:
                    try:
                        max_st_tuple = (int(raw_max_st[0]), int(raw_max_st[1]))
                    except (TypeError, ValueError):
                        max_st_tuple = None
                elif isinstance(raw_max_st, str) and raw_max_st.strip():
                    max_st_tuple = parse_stage(raw_max_st)
                m_urgent = _sg_attr(m, "urgent", None)
                if max_st_tuple is not None:
                    if st_parsed is not None and (s_num_st, r_num_st) > max_st_tuple:
                        continue
                    if m_urgent is False and str(_sg_attr(m, "progress_text", "") or "").strip():
                        continue
                elif m_urgent is False:
                    continue

                # Mission A: Ashe 2-item Beach Pop unlock (priority 96, tag 'MỞ KHÓA')
                # Guard: never match non-item missions like 'zac_5_beachpop_jugg' (field_trait_count)!
                if m_type == "equip_trait_items" or (
                    m_type not in ("field_trait_count", "field_bridge_units", "hold_gold", "stage2_rerolls")
                    and ("ashe_2_items" in m_id or "beachpop" in m_id)
                ):
                    req_items = max(1, int(_sg_attr(m, "min_items", None) or _sg_attr(m, "required_items", None) or 2))
                    raw_elig = (
                        _sg_attr(m, "target_trait_champs", None)
                        or _sg_attr(m, "trait_champs", None)
                        or _sg_attr(m, "eligible_units", None)
                        or _sg_attr(m, "units", None)
                        or ("taric", "zoe", "renekton", "syndra")
                    )
                    elig_beach: List[str] = [
                        normalize_champ_key(str(c))
                        for c in raw_elig
                        if normalize_champ_key(str(c)) and normalize_champ_key(str(c)) != "ashe"
                    ]
                    for core_bp in ("taric", "zoe", "renekton", "syndra"):
                        if core_bp not in elig_beach:
                            elig_beach.append(core_bp)

                    if has_board_units:
                        beach_recs = [
                            r for r in unit_records
                            if r["identity_verified"] and r["ck"] in elig_beach and not r["has_tg"]
                        ]
                        if any((len(r["completed"]) + len(r["loose"])) >= req_items for r in beach_recs):
                            continue
                        beach_recs = [r for r in beach_recs if (len(r["completed"]) + len(r["loose"])) < req_items]
                        if not beach_recs:
                            # Stage 2 Ashe Beach Pop component reserve: hold 2 components until Taric/Zoe enters!
                            _reserve_beachpop_stage2_components(req_items, m_id)
                            continue
                        # Prefer unit already holding 1 item (finishes 2-item unlock immediately!), then taric > renekton > zoe > syndra
                        bp_order = {ck_b: i_b for i_b, ck_b in enumerate(("taric", "renekton", "zoe", "syndra"))}
                        beach_recs.sort(
                            key=lambda r: (
                                len(r["completed"]) + len(r["loose"]),
                                1 if len(r["loose"]) == 0 else 0,
                                -bp_order.get(r["ck"], 9),
                                r["star"],
                            ),
                            reverse=True,
                        )
                    else:
                        bp_pref_order = ("taric", "renekton", "zoe", "syndra")
                        ordered_elig = [c for c in bp_pref_order if c in elig_beach] + [c for c in elig_beach if c not in bp_pref_order]
                        beach_owned = [ck_b for ck_b in ordered_elig if ck_b in owned_set]
                        if not beach_owned:
                            _reserve_beachpop_stage2_components(req_items, m_id)
                            continue
                        beach_recs = [{"ck": ck_b, "star": 1, "completed": [], "loose": [], "has_tg": False, "identity_verified": True} for ck_b in beach_owned]

                    # Emit up to (req_items - cur_items) actions on the top Beach Pop carrier to unlock Ashe cleanly!
                    for _step_u in range(req_items):
                        if any((len(r["completed"]) + len(r["loose"])) >= req_items for r in beach_recs):
                            break
                        emitted_ashe = False
                        # 1) Completed bench item (prefer Annie tank BIS on taric, Ashe AD BIS on zoe/renekton)
                        for b_rec in beach_recs:
                            u_ck = b_rec["ck"]
                            if (len(b_rec["completed"]) + len(b_rec["loose"])) >= req_items:
                                continue
                            pref_items = annie_bis_pref if u_ck == "taric" else (ashe_bis_pref + annie_bis_pref if u_ck == "renekton" else ashe_bis_pref)
                            best_ci: Optional[int] = None
                            best_ci_rank = -1
                            for ci, ik in enumerate(bench_completed):
                                if ci in used_completed_indices or ik in TACTICIAN_ITEMS or "anvil" in ik or "tomeoftraits" in ik:
                                    continue
                                if _is_avoid_trap(u_ck, ik):
                                    continue
                                dg_u = self._debuff_group(ik)
                                if dg_u and dg_u in active_debuffs:
                                    continue
                                if has_board_units and not _unit_can_hold(b_rec, ik, for_pair_craft=False):
                                    continue
                                base_u = self._base_bis_key(ik)
                                rank = 100 if base_u in pref_items else 50
                                if rank > best_ci_rank:
                                    best_ci_rank = rank
                                    best_ci = ci
                            if best_ci is not None:
                                ik = bench_completed[best_ci]
                                used_completed_indices.add(best_ci)
                                equipped[ik] += 1
                                dg_u = self._debuff_group(ik)
                                if dg_u:
                                    active_debuffs.add(dg_u)
                                _consume_remaining_bis_if_matched(ik, ("annie", "taric", "ashe"))
                                _record_item_on(b_rec, ik)
                                ch_u = self.db.champions.get(u_ck)
                                advice.append({
                                    "champ_key": u_ck,
                                    "champ_name": ch_u.name if ch_u else u_ck.title(),
                                    "item_key": ik,
                                    "item_name": self._item_display_name(ik),
                                    "components": [],
                                    "tag": "MỞ KHÓA",
                                    "priority": 96,
                                    "unlock_mission": m_id or "ashe_2_items_beachpop",
                                })
                                emitted_ashe = True
                                break
                        if emitted_ashe:
                            continue

                        # 2) Craftable Annie/Ashe BIS pair from bench components (on a Beach Pop unit with 0 loose!)
                        for b_rec in beach_recs:
                            u_ck = b_rec["ck"]
                            if (len(b_rec["completed"]) + len(b_rec["loose"])) >= req_items or len(b_rec["loose"]) > 0:
                                continue
                            pref_items = annie_bis_pref if u_ck == "taric" else (ashe_bis_pref + annie_bis_pref if u_ck == "renekton" else ashe_bis_pref)
                            for pref_ik in pref_items:
                                base_p = self._base_bis_key(pref_ik)
                                if _is_avoid_trap(u_ck, base_p):
                                    continue
                                dg_p = self._debuff_group(base_p)
                                if dg_p and dg_p in active_debuffs:
                                    continue
                                rec_p = ITEM_TO_RECIPE.get(base_p)
                                if not rec_p:
                                    continue
                                if has_board_units and not _unit_can_hold(b_rec, base_p, for_pair_craft=True):
                                    continue
                                c1_p, c2_p = rec_p
                                i1 = next((i for i, k in enumerate(bench_comps) if k == c1_p and i not in used_comp_indices), None)
                                if i1 is None:
                                    continue
                                i2 = next((i for i, k in enumerate(bench_comps) if k == c2_p and i != i1 and i not in used_comp_indices), None)
                                if i2 is None:
                                    continue
                                used_comp_indices.add(i1)
                                used_comp_indices.add(i2)
                                equipped[base_p] += 1
                                if dg_p:
                                    active_debuffs.add(dg_p)
                                _consume_remaining_bis_if_matched(base_p, ("annie", "taric", "ashe"))
                                _record_item_on(b_rec, base_p)
                                ch_u = self.db.champions.get(u_ck)
                                advice.append({
                                    "champ_key": u_ck,
                                    "champ_name": ch_u.name if ch_u else u_ck.title(),
                                    "item_key": base_p,
                                    "item_name": self._item_display_name(base_p),
                                    "components": [c1_p, c2_p],
                                    "tag": "MỞ KHÓA",
                                    "priority": 96,
                                    "unlock_mission": m_id or "ashe_2_items_beachpop",
                                })
                                emitted_ashe = True
                                break
                            if emitted_ashe:
                                break
                        if emitted_ashe:
                            continue

                        # 3) Single loose base component fallback (breaks strict_bis_crafting Stage 2 deadlock!)
                        # Only equip onto a Beach Pop unit with len(loose) == 0 so it never triggers an unwanted trap fusion!
                        tank_pref_comps = ("chainvest", "negatroncloak", "giantsbelt", "needlesslylargerod", "tearofthegoddess")
                        ad_pref_comps = ("bfsword", "recurvebow", "sparringgloves")
                        best_loose: Optional[Tuple[int, int, Dict[str, Any], str]] = None
                        for b_rec in beach_recs:
                            u_ck = b_rec["ck"]
                            if (len(b_rec["completed"]) + len(b_rec["loose"])) >= req_items or len(b_rec["loose"]) > 0:
                                continue
                            pref_c = tank_pref_comps if u_ck == "taric" else (ad_pref_comps + tank_pref_comps if u_ck == "renekton" else ad_pref_comps)
                            cur_cnt = len(b_rec["completed"]) + len(b_rec["loose"])
                            for ci_b, comp_k in enumerate(bench_comps):
                                if ci_b in used_comp_indices or comp_k in ("spatula", "fryingpan"):
                                    continue
                                sc_l = cur_cnt * 40 + (20 if comp_k in pref_c else 5) + (6 if u_ck == "taric" else 4)
                                if best_loose is None or sc_l > best_loose[0]:
                                    best_loose = (sc_l, ci_b, b_rec, comp_k)
                        if best_loose is not None:
                            _sc_l, ci_b, b_rec, comp_k = best_loose
                            used_comp_indices.add(ci_b)
                            _record_item_on(b_rec, comp_k)
                            u_ck = b_rec["ck"]
                            ch_u = self.db.champions.get(u_ck)
                            advice.append({
                                "champ_key": u_ck,
                                "champ_name": ch_u.name if ch_u else u_ck.title(),
                                "item_key": comp_k,
                                "item_name": ITEM_VI_NAMES.get(comp_k, comp_k),
                                "components": [comp_k],
                                "tag": "MỞ KHÓA",
                                "priority": 96,
                                "unlock_mission": m_id or "ashe_2_items_beachpop",
                            })
                            emitted_ashe = True
                        if not emitted_ashe:
                            break

                # Mission B: Kobuko unlock — equip 1 item onto Ziggs 2★ with 0 items (priority 94, tag 'MỞ KHÓA')
                # Prefers verified Ziggs 2★; falls back to uniquely-present board Ziggs >= 2★ if briefly unverified post-combat!
                elif m_type == "equip_unit_star_items" or (
                    m_type not in ("field_trait_count", "field_bridge_units", "hold_gold", "stage2_rerolls")
                    and ("kobuko" in m_id or "ziggs2" in m_id)
                ):
                    target_u = normalize_champ_key(str(_sg_attr(m, "target_unit", "") or _sg_attr(m, "unit", "") or "ziggs"))
                    req_star = max(1, int(_sg_attr(m, "min_star", None) or _sg_attr(m, "required_star", None) or 2))
                    req_items = max(1, int(_sg_attr(m, "min_items", None) or _sg_attr(m, "required_items", None) or 1))
                    if not has_board_units:
                        continue
                    z_all_board = [r for r in unit_records if r["ck"] == target_u]
                    z_cands = [
                        r for r in z_all_board
                        if r["identity_verified"]
                        and r["star"] >= req_star
                        and not r["has_tg"]
                        and (len(r["completed"]) + len(r["loose"])) < req_items
                    ]
                    allow_unv_kob = False
                    if not z_cands and len(z_all_board) == 1:
                        sole_z = z_all_board[0]
                        if (
                            sole_z["star"] >= req_star
                            and not sole_z["has_tg"]
                            and (len(sole_z["completed"]) + len(sole_z["loose"])) < req_items
                        ):
                            z_cands = [sole_z]
                            allow_unv_kob = True
                    if not z_cands:
                        continue
                    z_rec = z_cands[0]
                    ch_z = self.db.champions.get(target_u)
                    z_name = ch_z.name if ch_z else target_u.title()
                    emitted_k = False

                    # 1) Completed bench item (prefer Lulu AP/mana BIS or any AP/spare item)
                    best_ci_k: Optional[int] = None
                    best_rank_k = -1
                    for ci, ik in enumerate(bench_completed):
                        if ci in used_completed_indices or ik in TACTICIAN_ITEMS or "anvil" in ik or "tomeoftraits" in ik:
                            continue
                        if _is_avoid_trap(target_u, ik):
                            continue
                        dg_k = self._debuff_group(ik)
                        if dg_k and dg_k in active_debuffs:
                            continue
                        if not _unit_can_hold(z_rec, ik, for_pair_craft=False, allow_unverified=allow_unv_kob):
                            continue
                        base_k_it = self._base_bis_key(ik)
                        rk = 100 if base_k_it in lulu_bis_pref else (70 if ITEM_ROLE_MAP.get(base_k_it) in ("ap", "flex") else 40)
                        if rk > best_rank_k:
                            best_rank_k = rk
                            best_ci_k = ci
                    if best_ci_k is not None:
                        ik = bench_completed[best_ci_k]
                        used_completed_indices.add(best_ci_k)
                        equipped[ik] += 1
                        dg_k = self._debuff_group(ik)
                        if dg_k:
                            active_debuffs.add(dg_k)
                        _consume_remaining_bis_if_matched(ik, ("lulu", target_u))
                        _record_item_on(z_rec, ik)
                        advice.append({
                            "champ_key": target_u,
                            "champ_name": z_name,
                            "item_key": ik,
                            "item_name": self._item_display_name(ik),
                            "components": [],
                            "tag": "MỞ KHÓA",
                            "priority": 94,
                            "min_star": req_star,
                            "unlock_mission": m_id or "kobuko_ziggs2_1_item",
                        })
                        emitted_k = True

                    # 2) Craftable Lulu BIS pair
                    if not emitted_k:
                        for pref_ik in lulu_bis_pref:
                            base_p = self._base_bis_key(pref_ik)
                            if _is_avoid_trap(target_u, base_p):
                                continue
                            dg_p = self._debuff_group(base_p)
                            if dg_p and dg_p in active_debuffs:
                                continue
                            rec_p = ITEM_TO_RECIPE.get(base_p)
                            if not rec_p or not _unit_can_hold(z_rec, base_p, for_pair_craft=True, allow_unverified=allow_unv_kob):
                                continue
                            c1_p, c2_p = rec_p
                            i1 = next((i for i, k in enumerate(bench_comps) if k == c1_p and i not in used_comp_indices), None)
                            if i1 is None:
                                continue
                            i2 = next((i for i, k in enumerate(bench_comps) if k == c2_p and i != i1 and i not in used_comp_indices), None)
                            if i2 is None:
                                continue
                            used_comp_indices.add(i1)
                            used_comp_indices.add(i2)
                            equipped[base_p] += 1
                            if dg_p:
                                active_debuffs.add(dg_p)
                            _consume_remaining_bis_if_matched(base_p, ("lulu", target_u))
                            _record_item_on(z_rec, base_p)
                            advice.append({
                                "champ_key": target_u,
                                "champ_name": z_name,
                                "item_key": base_p,
                                "item_name": self._item_display_name(base_p),
                                "components": [c1_p, c2_p],
                                "tag": "MỞ KHÓA",
                                "priority": 94,
                                "min_star": req_star,
                                "unlock_mission": m_id or "kobuko_ziggs2_1_item",
                            })
                            emitted_k = True
                            break

                    # 3) Loose Tear / Rod / Sword (or any non-Spatula/Pan loose component) onto Ziggs 2★!
                    if not emitted_k:
                        k_pref_order = ("tearofthegoddess", "needlesslylargerod", "bfsword")
                        chosen_i: Optional[int] = None
                        for pref_c in k_pref_order:
                            chosen_i = next((i for i, k in enumerate(bench_comps) if k == pref_c and i not in used_comp_indices), None)
                            if chosen_i is not None:
                                break
                        if chosen_i is None:
                            chosen_i = next((i for i, k in enumerate(bench_comps) if i not in used_comp_indices and k not in ("spatula", "fryingpan")), None)
                        if chosen_i is not None:
                            comp_k = bench_comps[chosen_i]
                            used_comp_indices.add(chosen_i)
                            _record_item_on(z_rec, comp_k)
                            advice.append({
                                "champ_key": target_u,
                                "champ_name": z_name,
                                "item_key": comp_k,
                                "item_name": ITEM_VI_NAMES.get(comp_k, comp_k),
                                "components": [comp_k],
                                "tag": "MỞ KHÓA",
                                "priority": 94,
                                "min_star": req_star,
                                "unlock_mission": m_id or "kobuko_ziggs2_1_item",
                            })

        # 1) Already completed BIS items (ALWAYS map Radiant -> base BIS!) on bench -> consume 1-to-1 in champ_priority order
        for ci, ik in enumerate(bench_completed):
            if ci in used_completed_indices:
                continue
            if ik in TACTICIAN_ITEMS:
                continue
            base_ik = self._base_bis_key(ik)
            dg = self._debuff_group(ik)
            if dg and dg in active_debuffs:
                continue
            for ck in champ_priority:
                if _is_avoid_trap(ck, ik):
                    continue
                rem_bis = remaining_by_champ.get(ck, [])
                matched_bis_key = base_ik if base_ik in rem_bis else (ik if ik in rem_bis else "")
                if not matched_bis_key:
                    continue
                holder_ck, holder_rec = _find_explicit_holder_for(ck, ik, for_pair_craft=False)
                if not holder_ck and not _champ_available(ck, ik, for_pair_craft=False):
                    continue
                rem_bis.remove(matched_bis_key)
                equipped[matched_bis_key] += 1
                if ik != matched_bis_key:
                    equipped[ik] += 1
                if dg:
                    active_debuffs.add(dg)
                used_completed_indices.add(ci)
                if holder_ck:
                    if has_board_units:
                        _record_item_on(holder_rec, ik)
                    ch_h = self.db.champions.get(holder_ck)
                    advice.append({
                        "champ_key": holder_ck,
                        "champ_name": ch_h.name if ch_h else holder_ck.title(),
                        "item_key": ik,
                        "item_name": self._item_display_name(ik),
                        "components": [],
                        "tag": "GIỮ ĐỒ",
                        "priority": 100,
                        "target_carry": ck,
                    })
                else:
                    if has_board_units:
                        _record_item_on(_find_unit_record_for(ck, ik, for_pair_craft=False), ik)
                    ch = self.db.champions.get(ck)
                    cname = ch.name if ch else ck.title()
                    tag = "BIS" if ck in owned_set else "TẠM GIỮ"
                    advice.append({
                        "champ_key": ck,
                        "champ_name": cname,
                        "item_key": ik,
                        "item_name": self._item_display_name(ik),
                        "components": [],
                        "tag": tag,
                        "priority": 100,
                    })
                break

        # 1b) Lucky Gloves (Đo Ni Đóng Giày): prioritize crafting Thief's Gloves (sparringgloves + sparringgloves) at priority 92!
        if thief_gloves_priority:
            while len(advice) < 4:
                g1 = next((i for i, k in enumerate(bench_comps) if k == "sparringgloves" and i not in used_comp_indices), None)
                if g1 is None:
                    break
                g2 = next((i for i, k in enumerate(bench_comps) if k == "sparringgloves" and i != g1 and i not in used_comp_indices), None)
                if g2 is None:
                    break
                tg_rec = None
                tg_ck = ""
                if has_board_units:
                    zero_item_recs = [r for r in unit_records if _unit_can_hold(r, "thiefsgloves")]
                    if not zero_item_recs:
                        break
                    zero_item_recs.sort(
                        key=lambda r: (
                            1 if (r["ck"] in comp_item_holders) else 0,
                            r["star"],
                            int(self.db.champions[r["ck"]].cost) if r["ck"] in self.db.champions else 1,
                        ),
                        reverse=True,
                    )
                    tg_rec = zero_item_recs[0]
                    tg_ck = tg_rec["ck"]
                used_comp_indices.add(g1)
                used_comp_indices.add(g2)
                equipped["thiefsgloves"] += 1
                _record_item_on(tg_rec, "thiefsgloves")
                ch_tg = self.db.champions.get(tg_ck) if tg_ck else None
                advice.append({
                    "champ_key": tg_ck,
                    "champ_name": ch_tg.name if ch_tg else "Tướng trống đồ (Găng Đạo Tặc)",
                    "item_key": "thiefsgloves",
                    "item_name": ITEM_VI_NAMES.get("thiefsgloves", "Găng Đạo Tặc"),
                    "components": ["sparringgloves", "sparringgloves"],
                    "tag": "GHÉP BIS",
                    "priority": 92,
                })

        # 1c) DA_CookingPot / Bodyguard Emblem priority: route bodyguardemblem -> ['vi', 'drmundo', 'zeri'] (NEVER 'seraphine'!)
        bg_emblem_holders_raw = (
            (bp.get("emblem_holders") or {}).get("bodyguardemblem")
            if isinstance(bp, dict) and isinstance(bp.get("emblem_holders"), dict)
            else None
        ) or ("vi", "drmundo", "zeri")
        bg_emblem_holders = [normalize_champ_key(c) for c in bg_emblem_holders_raw if normalize_champ_key(c)] or [
            "vi",
            "drmundo",
            "zeri",
        ]

        def _pick_bg_emblem_recipient(emb_ik: str, for_pair_craft: bool = False) -> Tuple[str, Optional[Dict[str, Any]], bool]:
            for h_bg in bg_emblem_holders:
                if h_bg == "seraphine" or _is_avoid_trap(h_bg, emb_ik) or self._is_emblem_incompatible(h_bg, emb_ik):
                    continue
                if h_bg in owned_set:
                    if has_board_units:
                        h_r = _find_unit_record_for(h_bg, emb_ik, for_pair_craft=for_pair_craft)
                        if h_r is not None:
                            return h_bg, h_r, True
                    else:
                        return h_bg, None, True
            if cooking_pot_active:
                # If preferred 5-cost holders aren't on board yet under Cooking Pot, pick a verified non-Seraphine compatible unit or hold for Vi
                if has_board_units:
                    alt_recs = [
                        r for r in unit_records
                        if r["ck"] != "seraphine"
                        and not _is_avoid_trap(r["ck"], emb_ik)
                        and not self._is_emblem_incompatible(r["ck"], emb_ik)
                        and _unit_can_hold(r, emb_ik, for_pair_craft=for_pair_craft)
                        and not _bis_slot_protected(r["ck"], r)
                    ]
                    if alt_recs:
                        alt_recs.sort(key=lambda r: (r["star"], int(self.db.champions[r["ck"]].cost) if r["ck"] in self.db.champions else 1), reverse=True)
                        return alt_recs[0]["ck"], alt_recs[0], True
                return bg_emblem_holders[0], None, False
            return "", None, False

        # Completed bodyguardemblem / bodyguard19emblem on bench
        for ci, ik in enumerate(bench_completed):
            if ci in used_completed_indices or _canon_item_match_key(ik) != "bodyguardemblem":
                continue
            recip_bg, recip_bg_rec, is_owned_bg = _pick_bg_emblem_recipient(ik, for_pair_craft=False)
            if not recip_bg:
                continue
            used_completed_indices.add(ci)
            equipped[ik] += 1
            if has_board_units and recip_bg_rec is not None:
                _record_item_on(recip_bg_rec, ik)
            ch_bg = self.db.champions.get(recip_bg)
            advice.append({
                "champ_key": recip_bg,
                "champ_name": ch_bg.name if ch_bg else recip_bg.title(),
                "item_key": ik,
                "item_name": self._item_display_name(ik),
                "components": [],
                "tag": "ẤN VỆ SĨ" if is_owned_bg else "GIỮ ĐỒ",
                "priority": 93,
            })

        # Craftable Bodyguard Emblem (chainvest + fryingpan) when Cooking Pot or 431005 is active
        if cooking_pot_active or _comp_cluster_key(target_comp, step_guide) == "431005":
            while True:
                idx_cv = next((i for i, k in enumerate(bench_comps) if k == "chainvest" and i not in used_comp_indices), None)
                idx_fp = next((i for i, k in enumerate(bench_comps) if k == "fryingpan" and i not in used_comp_indices), None)
                if idx_cv is None or idx_fp is None:
                    break
                bg_ik = emblem_recipes.get(("chainvest", "fryingpan"), "bodyguard19emblem")
                recip_bg, recip_bg_rec, is_owned_bg = _pick_bg_emblem_recipient(bg_ik, for_pair_craft=True)
                if not recip_bg:
                    recip_bg, recip_bg_rec, is_owned_bg = bg_emblem_holders[0], None, False
                used_comp_indices.add(idx_cv)
                used_comp_indices.add(idx_fp)
                equipped[bg_ik] += 1
                if has_board_units and recip_bg_rec is not None:
                    _record_item_on(recip_bg_rec, bg_ik)
                ch_bg = self.db.champions.get(recip_bg)
                advice.append({
                    "champ_key": recip_bg,
                    "champ_name": ch_bg.name if ch_bg else recip_bg.title(),
                    "item_key": bg_ik,
                    "item_name": self._item_display_name(bg_ik),
                    "components": ["chainvest", "fryingpan"],
                    "tag": "GHÉP ẤN" if is_owned_bg else "GIỮ ĐỒ",
                    "priority": 93,
                })

        # 2) Craftable BIS items STRICTLY in plan.champ_priority order (Primary Carry #1 first + higher-prio component reservation!)
        reserve_higher_prio = not (int(hp) <= 30 or s_num_st >= 5)
        for idx_p, ck in enumerate(champ_priority):
            higher_prio_need: Counter[str] = (
                _compute_needed_comps_for_champs(champ_priority[:idx_p])
                if (idx_p >= 1 and reserve_higher_prio)
                else Counter()
            )
            rem_bis_snapshot = list(remaining_by_champ.get(ck, []))
            for raw_item in rem_bis_snapshot:
                base_ik = self._base_bis_key(raw_item)
                if not base_ik or base_ik in BASE_COMPONENTS_VI:
                    continue
                if base_ik not in remaining_by_champ.get(ck, []):
                    continue
                if _is_avoid_trap(ck, base_ik):
                    continue
                dg = self._debuff_group(base_ik)
                if dg and dg in active_debuffs:
                    continue
                if "emblem" in base_ik and self._is_emblem_incompatible(ck, base_ik):
                    continue
                recipe = ITEM_TO_RECIPE.get(base_ik) or emblem_item_to_recipe.get(base_ik)
                if not recipe:
                    continue
                c1, c2 = recipe

                avail_bench = Counter(
                    k for i, k in enumerate(bench_comps) if i not in used_comp_indices
                )

                # H5: Check if verified target board unit (or explicit designated holder) ALREADY holds loose c1 or c2 and bench holds counterpart!
                completed_via_loose = False
                if has_board_units:
                    for c_held, c_need in ((c1, c2), (c2, c1)):
                        if idx_p >= 1 and reserve_higher_prio:
                            if (avail_bench[c_need] - 1) < higher_prio_need[c_need]:
                                continue
                        if ck in owned_set:
                            u_rec = _find_unit_record_for(ck, base_ik, loose_match=c_held)
                            target_ck_l = ck
                            tag_l = "GHÉP BIS"
                        else:
                            target_ck_l, u_rec = _find_explicit_holder_for(ck, base_ik, loose_match=c_held)
                            tag_l = "GIỮ ĐỒ"
                        if u_rec is None:
                            continue
                        idx_need = next((i for i, k in enumerate(bench_comps) if k == c_need and i not in used_comp_indices), None)
                        if idx_need is None:
                            continue
                        used_comp_indices.add(idx_need)
                        remaining_by_champ[ck].remove(base_ik)
                        equipped[base_ik] += 1
                        if dg:
                            active_debuffs.add(dg)
                        _record_item_on(u_rec, base_ik, consumed_loose=c_held)
                        ch = self.db.champions.get(target_ck_l)
                        cname = ch.name if ch else target_ck_l.title()
                        adv_l: Dict[str, Any] = {
                            "champ_key": target_ck_l,
                            "champ_name": cname,
                            "item_key": base_ik,
                            "item_name": self._item_display_name(base_ik),
                            "components": [c1, c2],
                            "on_unit_component": c_held,
                            "tag": tag_l,
                            "priority": 94,
                        }
                        if target_ck_l != ck:
                            adv_l["target_carry"] = ck
                        advice.append(adv_l)
                        completed_via_loose = True
                        break
                if completed_via_loose:
                    continue

                holder_ck2, holder_rec2 = _find_explicit_holder_for(ck, base_ik, for_pair_craft=True)
                if not holder_ck2 and not _champ_available(ck, base_ik, for_pair_craft=True):
                    continue
                # Protect higher-priority carry's unfulfilled BIS components!
                if idx_p >= 1 and reserve_higher_prio:
                    if c1 == c2:
                        if (avail_bench[c1] - 2) < higher_prio_need[c1]:
                            continue
                    else:
                        if (avail_bench[c1] - 1) < higher_prio_need[c1] or (avail_bench[c2] - 1) < higher_prio_need[c2]:
                            continue

                idx1 = next((i for i, k in enumerate(bench_comps) if k == c1 and i not in used_comp_indices), None)
                if idx1 is None:
                    continue
                idx2 = next((i for i, k in enumerate(bench_comps) if k == c2 and i != idx1 and i not in used_comp_indices), None)
                if idx2 is None:
                    continue
                used_comp_indices.add(idx1)
                used_comp_indices.add(idx2)
                remaining_by_champ[ck].remove(base_ik)
                equipped[base_ik] += 1
                if dg:
                    active_debuffs.add(dg)
                if holder_ck2:
                    if has_board_units:
                        _record_item_on(holder_rec2, base_ik)
                    ch_h2 = self.db.champions.get(holder_ck2)
                    advice.append({
                        "champ_key": holder_ck2,
                        "champ_name": ch_h2.name if ch_h2 else holder_ck2.title(),
                        "item_key": base_ik,
                        "item_name": self._item_display_name(base_ik),
                        "components": [c1, c2],
                        "tag": "GIỮ ĐỒ",
                        "priority": 90,
                        "target_carry": ck,
                    })
                else:
                    if has_board_units:
                        _record_item_on(_find_unit_record_for(ck, base_ik, for_pair_craft=True), base_ik)
                    ch = self.db.champions.get(ck)
                    cname = ch.name if ch else ck.title()
                    advice.append({
                        "champ_key": ck,
                        "champ_name": cname,
                        "item_key": base_ik,
                        "item_name": self._item_display_name(base_ik),
                        "components": [c1, c2],
                        "tag": "GHÉP BIS" if ck in owned_set else "GIỮ ĐỒ",
                        "priority": 90,
                    })

        # 2a) Alt BIS fallback ('GHÉP BIS PHỤ', priority 84) at Stage >= 3-5 or HP <= 55 for owned carries/tanks!
        alt_builds_map = getattr(plan, "alt_builds", None) if plan is not None else None
        alt_bis_gate = (
            bool(alt_builds_map)
            and ((s_num_st, r_num_st) >= (3, 5) or int(hp) <= 55)
            and (not pandora_items or int(hp) <= PANDORA_PANIC_HP)
        )
        if alt_bis_gate and isinstance(alt_builds_map, dict):
            alt_order = list(champ_priority) + [ck_a for ck_a in alt_builds_map.keys() if ck_a not in champ_priority]
            for idx_a, ck in enumerate(alt_order):
                if ck not in owned_set:
                    continue
                if not has_board_units and not remaining_by_champ.get(ck) and plan is not None and ck in plan.champ_bis:
                    continue
                builds_for_ck = alt_builds_map.get(ck) or []
                if not builds_for_ck:
                    continue
                higher_prio_need_a: Counter[str] = (
                    _compute_needed_comps_for_champs(champ_priority[:min(idx_a, len(champ_priority))])
                    if (idx_a >= 1 and reserve_higher_prio)
                    else Counter()
                )
                cand_alts: List[str] = []
                for b_list in builds_for_ck:
                    for raw_alt in b_list:
                        ak = self._base_bis_key(str(raw_alt))
                        if ak and ak not in BASE_COMPONENTS_VI and ak not in cand_alts:
                            cand_alts.append(ak)
                for alt_ik in cand_alts:
                    if _is_avoid_trap(ck, alt_ik):
                        continue
                    dg_a = self._debuff_group(alt_ik)
                    if dg_a and dg_a in active_debuffs:
                        continue
                    if "emblem" in alt_ik and self._is_emblem_incompatible(ck, alt_ik):
                        continue
                    # 1) Completed alt BIS sitting on bench
                    ci_alt = next(
                        (
                            i for i, k in enumerate(bench_completed)
                            if i not in used_completed_indices and self._base_bis_key(k) == alt_ik
                        ),
                        None,
                    )
                    if ci_alt is not None:
                        u_rec_a = _find_unit_record_for(ck, bench_completed[ci_alt], for_pair_craft=False) if has_board_units else None
                        if (not has_board_units) or (u_rec_a is not None):
                            ik_done = bench_completed[ci_alt]
                            used_completed_indices.add(ci_alt)
                            if remaining_by_champ.get(ck):
                                remaining_by_champ[ck].pop(0)
                            equipped[alt_ik] += 1
                            if dg_a:
                                active_debuffs.add(dg_a)
                            _record_item_on(u_rec_a, ik_done)
                            ch_a = self.db.champions.get(ck)
                            advice.append({
                                "champ_key": ck,
                                "champ_name": ch_a.name if ch_a else ck.title(),
                                "item_key": ik_done,
                                "item_name": self._item_display_name(ik_done),
                                "components": [],
                                "tag": "GHÉP BIS PHỤ",
                                "priority": 84,
                            })
                            continue

                    # 2) Craftable alt BIS (H5 loose completion or full pair from bench)
                    rec_a = ITEM_TO_RECIPE.get(alt_ik) or emblem_item_to_recipe.get(alt_ik)
                    if not rec_a:
                        continue
                    c1_a, c2_a = rec_a
                    avail_a = Counter(k for i, k in enumerate(bench_comps) if i not in used_comp_indices)

                    if has_board_units:
                        done_h5_a = False
                        for c_held, c_need in ((c1_a, c2_a), (c2_a, c1_a)):
                            if idx_a >= 1 and reserve_higher_prio and (avail_a[c_need] - 1) < higher_prio_need_a[c_need]:
                                continue
                            u_rec_l = _find_unit_record_for(ck, alt_ik, loose_match=c_held)
                            if u_rec_l is None:
                                continue
                            idx_n = next((i for i, k in enumerate(bench_comps) if k == c_need and i not in used_comp_indices), None)
                            if idx_n is None:
                                continue
                            used_comp_indices.add(idx_n)
                            if remaining_by_champ.get(ck):
                                remaining_by_champ[ck].pop(0)
                            equipped[alt_ik] += 1
                            if dg_a:
                                active_debuffs.add(dg_a)
                            _record_item_on(u_rec_l, alt_ik, consumed_loose=c_held)
                            ch_a = self.db.champions.get(ck)
                            advice.append({
                                "champ_key": ck,
                                "champ_name": ch_a.name if ch_a else ck.title(),
                                "item_key": alt_ik,
                                "item_name": self._item_display_name(alt_ik),
                                "components": [c1_a, c2_a],
                                "on_unit_component": c_held,
                                "tag": "GHÉP BIS PHỤ",
                                "priority": 84,
                            })
                            done_h5_a = True
                            break
                        if done_h5_a:
                            continue

                    u_rec_p = _find_unit_record_for(ck, alt_ik, for_pair_craft=True) if has_board_units else None
                    if has_board_units and u_rec_p is None:
                        continue
                    if idx_a >= 1 and reserve_higher_prio:
                        if c1_a == c2_a:
                            if (avail_a[c1_a] - 2) < higher_prio_need_a[c1_a]:
                                continue
                        else:
                            if (avail_a[c1_a] - 1) < higher_prio_need_a[c1_a] or (avail_a[c2_a] - 1) < higher_prio_need_a[c2_a]:
                                continue
                    i1_a = next((i for i, k in enumerate(bench_comps) if k == c1_a and i not in used_comp_indices), None)
                    if i1_a is None:
                        continue
                    i2_a = next((i for i, k in enumerate(bench_comps) if k == c2_a and i != i1_a and i not in used_comp_indices), None)
                    if i2_a is None:
                        continue
                    used_comp_indices.add(i1_a)
                    used_comp_indices.add(i2_a)
                    if remaining_by_champ.get(ck):
                        remaining_by_champ[ck].pop(0)
                    equipped[alt_ik] += 1
                    if dg_a:
                        active_debuffs.add(dg_a)
                    _record_item_on(u_rec_p, alt_ik)
                    ch_a = self.db.champions.get(ck)
                    advice.append({
                        "champ_key": ck,
                        "champ_name": ch_a.name if ch_a else ck.title(),
                        "item_key": alt_ik,
                        "item_name": self._item_display_name(alt_ik),
                        "components": [c1_a, c2_a],
                        "tag": "GHÉP BIS PHỤ",
                        "priority": 84,
                    })

        # 2b) Unmapped completed items on bench (e.g. Carousel / Anvil / Orbs)
        # Hard-enforce is_item_role_allowed_for_champ AND protect reserved BIS slots on champ_bis champions!
        artifact_roles = _ARTIFACT_ROLE_MAP
        comp_champ_set = {normalize_champ_key(c) for c in (target_comp.champs or []) if c} if target_comp else set()
        held_completed_for_pandora = 0
        allow_emerg_bruiser = (int(hp) <= 25 or s_num_st >= 5)

        reserved_completed_bis: Counter[str] = Counter()
        for _ck_r, _rem_list in remaining_by_champ.items():
            for _bik in _rem_list:
                reserved_completed_bis[_bik] += 1
        allow_override_reserved_comp = bool(slam_all_items or int(hp) <= 25 or s_num_st >= 5 or len(item_bench or []) >= 9)

        for ci, ik in enumerate(bench_completed):
            if ci in used_completed_indices:
                continue
            if ik in TACTICIAN_ITEMS or "anvil" in ik or "tomeoftraits" in ik:
                continue
            base_ci = self._base_bis_key(ik)
            if not allow_override_reserved_comp and reserved_completed_bis.get(base_ci, 0) > 0:
                # Reserve unequipped completed BIS item waiting for an unverified / unowned core Carry!
                reserved_completed_bis[base_ci] -= 1
                continue
            dg = self._debuff_group(ik)
            if dg and dg in active_debuffs:
                if pandora_items and int(hp) > PANDORA_PANIC_HP:
                    held_completed_for_pandora += 1
                continue

            pandora_approved = False
            if pandora_items and int(hp) > PANDORA_PANIC_HP:
                is_matching_emblem = (
                    "emblem" in ik
                    and target_comp is not None
                    and self._matches_comp_emblem(ik, comp_trait_tokens, comp_traits_lower)
                )
                is_matching_artifact = False
                if ik in artifact_roles:
                    art_role = artifact_roles[ik]
                    cand_targets = [ck for ck in known_board if (not comp_champ_set or ck in comp_champ_set)]
                    is_matching_artifact = any(
                        (self.db.champions.get(ck).role if self.db.champions.get(ck) else "") == art_role
                        for ck in cand_targets
                    )
                if not (is_matching_emblem or is_matching_artifact):
                    held_completed_for_pandora += 1
                    continue
                pandora_approved = True

            base_for_role = self._base_bis_key(ik)
            is_bg_emb = (_canon_item_match_key(ik) == "bodyguardemblem")
            role = ITEM_ROLE_MAP.get(base_for_role) or artifact_roles.get(ik) or "flex"
            best_ck = ""
            best_score = -1.0
            for ck in known_board:
                if is_bg_emb and ck == "seraphine":
                    continue
                ok_role, _r_rsn = is_item_role_allowed_for_champ(
                    ck,
                    ik,
                    self.db,
                    comp_item_plan=plan,
                    target_comp=target_comp,
                    allow_emergency_bruiser_on_tank=allow_emerg_bruiser,
                    avoid_items=eff_avoid_raw,
                )
                if not ok_role:
                    continue
                u_rec_2b: Optional[Dict[str, Any]] = None
                if has_board_units:
                    u_rec_2b = _find_unit_record_for(ck, ik, for_pair_craft=False)
                    if u_rec_2b is None:
                        continue
                # Protect reserved BIS slots on champ_bis champions unless hp <= 25 or stage >= 5
                if _bis_slot_protected(ck, u_rec_2b):
                    continue
                ch = self.db.champions.get(ck)
                u_role = ch.role if ch else "ad"
                if pandora_items and pandora_approved and ik in artifact_roles:
                    if comp_champ_set and ck not in comp_champ_set:
                        continue
                    if u_role != artifact_roles[ik]:
                        continue
                cost = int(ch.cost) if ch else 1
                eff_u_role = _effective_champ_role(ck, self.db)
                sc = float(cost * 3 + (20 if ck in comp_champ_set else 0))
                if is_bg_emb and ck in bg_emblem_holders:
                    sc += 60.0 - 10.0 * bg_emblem_holders.index(ck)
                if role == "tank":
                    sc += 35.0 if eff_u_role == "tank" else 15.0
                elif role == "ap":
                    sc += 35.0 if eff_u_role == "ap" else 20.0
                elif role == "ad":
                    sc += 35.0 if eff_u_role == "ad" else 18.0
                elif role == "bruiser":
                    sc += 35.0 if eff_u_role in ("bruiser", "ap_bruiser") else 15.0
                else:
                    sc += 12.0
                if sc > best_score:
                    best_score = sc
                    best_ck = ck
            if (pandora_items and pandora_approved and not best_ck) or (
                (has_board_units or known_board) and not best_ck
            ):
                if pandora_items and int(hp) > PANDORA_PANIC_HP:
                    held_completed_for_pandora += 1
                continue
            if best_ck:
                ch = self.db.champions.get(best_ck)
                cname = ch.name if ch else best_ck.title()
                if has_board_units:
                    _record_item_on(_find_unit_record_for(best_ck, ik, for_pair_craft=False), ik)
            else:
                cname = {"tank": "Tank trên sân", "ap": "Carry Phép trên sân", "ad": "Carry STVL trên sân", "bruiser": "Đấu Sĩ trên sân"}.get(role, "Tướng trên sân")
            equipped[ik] += 1
            if base_for_role != ik:
                equipped[base_for_role] += 1
            if dg:
                active_debuffs.add(dg)
            entry_adv: Dict[str, Any] = {
                "champ_key": best_ck,
                "champ_name": cname,
                "item_key": ik,
                "item_name": self._item_display_name(ik),
                "components": [],
                "tag": "LẮP ĐỒ",
                "priority": 74,
            }
            if pandora_approved:
                entry_adv["pandora_approved"] = True
            advice.append(entry_adv)

        # 3) Scored Tempo Slam fallback — subtract reserved_all_comps FIRST when strict_bis_only is True!
        rem_comps = [k for i, k in enumerate(bench_comps) if i not in used_comp_indices]
        reserved_all_live = _compute_needed_comps_for_champs(champ_priority) if plan is not None else Counter()
        can_touch_reserved = bool(slam_all_items or (int(hp) <= 25 and s_num_st >= 4) or len(item_bench) >= 9)

        held_reserved_count = 0
        if plan is not None and eff_strict and not can_touch_reserved:
            res_sub = Counter(reserved_all_live)
            step3_pool: List[str] = []
            for comp_k in rem_comps:
                if res_sub[comp_k] > 0:
                    res_sub[comp_k] -= 1
                    held_reserved_count += 1
                else:
                    step3_pool.append(comp_k)
        else:
            step3_pool = list(rem_comps)

        def _find_tempo_recipient(cand_ik: str) -> str:
            """Find a concrete, verified, role-compatible board recipient passing strict role, anti-trap & BIS slot guards."""
            best_u_ck = ""
            best_u_sc = -1.0
            cand_cks = [r["ck"] for r in unit_records if _unit_can_hold(r, cand_ik, for_pair_craft=True)] if has_board_units else list(known_board)
            base_it = self._base_bis_key(cand_ik)
            it_role = ITEM_ROLE_MAP.get(base_it) or _ARTIFACT_ROLE_MAP.get(cand_ik) or "flex"
            for ck_c in cand_cks:
                ok_r, _rsn = is_item_role_allowed_for_champ(
                    ck_c,
                    cand_ik,
                    self.db,
                    comp_item_plan=plan,
                    target_comp=target_comp,
                    allow_emergency_bruiser_on_tank=allow_emerg_bruiser,
                    avoid_items=eff_avoid_raw,
                )
                if not ok_r:
                    continue
                u_rec_c = _find_unit_record_for(ck_c, cand_ik, for_pair_craft=True) if has_board_units else None
                if not slam_all_items and _bis_slot_protected(ck_c, u_rec_c):
                    continue
                ch_c = self.db.champions.get(ck_c)
                cost_c = int(ch_c.cost) if ch_c else 1
                star_c = int(u_rec_c["star"]) if u_rec_c is not None else 1
                eff_r = _effective_champ_role(ck_c, self.db)
                sc_c = float(star_c * 12 + cost_c * 3 + (15 if ck_c in comp_champ_set else 0))
                if (it_role == "tank" and eff_r == "tank") or (it_role == "ap" and eff_r == "ap") or (it_role == "ad" and eff_r == "ad") or (it_role == "bruiser" and eff_r in ("bruiser", "ap_bruiser")):
                    sc_c += 30.0
                if ck_c not in comp_item_holders:
                    sc_c += 6.0
                if sc_c > best_u_sc:
                    best_u_sc = sc_c
                    best_u_ck = ck_c
            return best_u_ck

        used_step3: set[int] = set()
        step3_gate = (
            (not pandora_items or int(hp) <= PANDORA_PANIC_HP)
            and (not is_stage1_pve or slam_all_items)
            and (
                (s_num_st >= 2 and len(step3_pool) >= 4)
                or ((s_num_st, r_num_st) >= (3, 2) and len(step3_pool) >= 3)
                or (int(hp) <= 55 and len(step3_pool) >= 2)
                or slam_all_items
                or len(item_bench) >= 9
            )
        )
        if step3_gate and len(step3_pool) >= 2 and len(advice) < 3:
            owned_roles = {
                self.db.champions[ck].role
                for ck in known_board
                if ck in self.db.champions and self.db.champions[ck].role
            }
            while len(advice) < 3:
                normal_cands: List[Tuple[float, int, int, str, str, str, str, int]] = []
                panic_cands: List[Tuple[float, int, int, str, str, str, str, int]] = []
                for i in range(len(step3_pool)):
                    if i in used_step3:
                        continue
                    for j in range(i + 1, len(step3_pool)):
                        if j in used_step3:
                            continue
                        pair = tuple(sorted((step3_pool[i], step3_pool[j])))
                        # Exclude Spatula / FryingPan emblem pairs unless the resulting emblem matches target_comp!
                        if "spatula" in pair or "fryingpan" in pair:
                            emb_ik = emblem_recipes.get(pair, "")
                            if (
                                not emb_ik
                                or target_comp is None
                                or not self._matches_comp_emblem(emb_ik, comp_trait_tokens, comp_traits_lower)
                            ):
                                continue
                            emb_ck = _find_tempo_recipient(emb_ik)
                            if not emb_ck:
                                continue
                            normal_cands.append((88.0, i, j, emb_ik, self._item_display_name(emb_ik), "flex", emb_ck, 84))
                            continue

                        rec = CRAFT_RECIPES.get(pair)
                        if not rec:
                            continue
                        ik, vi_name, role = rec
                        if equipped[ik] >= 2:
                            continue
                        # REQUIRE a concrete, verified, role-compatible board unit (best_ck != "")!
                        recip_ck = _find_tempo_recipient(ik)
                        if not recip_ck:
                            continue
                        dg = self._debuff_group(ik)
                        is_dup_dg = bool(dg and dg in active_debuffs)
                        p_score = 50.0
                        prio = 65
                        if ik == "thiefsgloves" and thief_gloves_priority:
                            p_score += 45.0
                            prio = 92
                        elif ik == "thiefsgloves":
                            p_score -= 6.0
                        if ik in _VERSATILE_TEMPO_ITEMS:
                            p_score += 22.0
                        if dg and not is_dup_dg:
                            p_score += 8.0
                        if role in owned_roles or (role == "bruiser" and bool({"tank", "ad"} & owned_roles)):
                            p_score += 14.0
                        if is_dup_dg:
                            if int(hp) <= PANDORA_PANIC_HP:
                                panic_cands.append((p_score - 30.0, i, j, ik, vi_name, role, recip_ck, prio))
                            continue
                        normal_cands.append((p_score, i, j, ik, vi_name, role, recip_ck, prio))

                chosen_pool = normal_cands if normal_cands else (panic_cands if int(hp) <= PANDORA_PANIC_HP else [])
                if not chosen_pool:
                    break
                chosen_pool.sort(key=lambda x: x[0], reverse=True)
                _sc, best_i, best_j, ik, vi_name, role, best_ck, prio = chosen_pool[0]
                pair = tuple(sorted((step3_pool[best_i], step3_pool[best_j])))
                used_step3.add(best_i)
                used_step3.add(best_j)
                equipped[ik] += 1
                dg = self._debuff_group(ik)
                if dg:
                    active_debuffs.add(dg)
                ch = self.db.champions.get(best_ck)
                role_label = ch.name if ch else best_ck.title()
                if has_board_units:
                    _record_item_on(_find_unit_record_for(best_ck, ik, for_pair_craft=True), ik)
                advice.append({
                    "champ_key": best_ck,
                    "champ_name": role_label,
                    "item_key": ik,
                    "item_name": vi_name,
                    "components": [pair[0], pair[1]],
                    "tag": "GHÉP BIS" if prio >= 84 else "GIỮ MÁU",
                    "priority": prio,
                })

        # 3b) Slammin' (Hạ Đo Ván): if 1 loose component remains after Steps 1-3, slam it onto a verified <3-item unit for +2 XP/round!
        leftover_step3_indices = [idx for idx in range(len(step3_pool)) if idx not in used_step3]
        if slam_all_items and len(leftover_step3_indices) == 1 and len(advice) < 4:
            l_idx = leftover_step3_indices[0]
            comp_k = step3_pool[l_idx]
            slam_ck = ""
            slam_cname = "Tướng trên sân (<3 đồ)"
            if has_board_units:
                elig = [
                    r for r in unit_records
                    if r["identity_verified"] and not r["has_tg"] and (len(r["completed"]) + len(r["loose"])) < 3
                ]
                if elig:
                    # Prefer unit without loose components (avoid accidental unwanted fusion) and non-carry or matching role
                    elig.sort(
                        key=lambda r: (
                            1 if len(r["loose"]) == 0 else 0,
                            1 if r["ck"] not in comp_item_holders else 0,
                            -len(r["completed"]),
                            r["star"],
                        ),
                        reverse=True,
                    )
                    best_r = elig[0]
                    slam_ck = best_r["ck"]
                    ch_s = self.db.champions.get(slam_ck)
                    slam_cname = ch_s.name if ch_s else slam_ck.title()
                    best_r["loose"].append(comp_k)
            elif known_board:
                slam_ck = known_board[0]
                ch_s = self.db.champions.get(slam_ck)
                slam_cname = ch_s.name if ch_s else slam_ck.title()
            if not has_board_units or slam_ck:
                used_step3.add(l_idx)
                advice.append({
                    "champ_key": slam_ck,
                    "champ_name": slam_cname,
                    "item_key": comp_k,
                    "item_name": ITEM_VI_NAMES.get(comp_k, comp_k),
                    "components": [comp_k],
                    "tag": "HẠ ĐO VÁN +2XP",
                    "priority": 73,
                })

        if pandora_items:
            held_for_pandora = (len(rem_comps) - len(used_step3)) + held_completed_for_pandora
            if held_for_pandora >= 1 and len(advice) < 4:
                advice.append({
                    "champ_key": "",
                    "champ_name": f"Giữ {held_for_pandora} món khay",
                    "item_key": "",
                    "item_name": "Chờ xoay BIS",
                    "components": [],
                    "tag": "PANDORA",
                    "priority": 40,
                })
        elif beachpop_reserved_cnt > 0 and len(advice) == 0:
            advice.append({
                "champ_key": "",
                "champ_name": f"Giữ {beachpop_reserved_cnt} mảnh (Beach Pop)",
                "item_key": "",
                "item_name": "Chờ Taric/Zoe mở khóa Ashe",
                "components": [],
                "tag": "GIỮ MẢNH",
                "priority": 45,
                "unlock_mission": beachpop_mission_id or "ashe_2_items_beachpop",
            })
        elif held_reserved_count > 0 and len(advice) == 0:
            # Non-executable HUD blueprint status row when holding reserved components for locked BIS
            rem_comp_set = set(rem_comps)
            next_bis_key = ""
            next_bis_ck = ""
            for ck_p in champ_priority:
                for bis_k in remaining_by_champ.get(ck_p, []):
                    rec_b = ITEM_TO_RECIPE.get(bis_k) or emblem_item_to_recipe.get(bis_k)
                    if rec_b and (rec_b[0] in rem_comp_set or rec_b[1] in rem_comp_set):
                        next_bis_key = bis_k
                        next_bis_ck = ck_p
                        break
                if next_bis_key:
                    break
            if not next_bis_key:
                for ck_p in champ_priority:
                    if remaining_by_champ.get(ck_p):
                        next_bis_key = remaining_by_champ[ck_p][0]
                        next_bis_ck = ck_p
                        break
            next_bis_vi = self._item_display_name(next_bis_key) if next_bis_key else "BIS"
            ch_nb = self.db.champions.get(next_bis_ck) if next_bis_ck else None
            holder_disp = ch_nb.name if ch_nb else (next_bis_ck.title() if next_bis_ck else "Chủ lực")
            advice.append({
                "champ_key": "",
                "champ_name": f"Giữ {held_reserved_count} mảnh ({holder_disp})",
                "item_key": "",
                "item_name": f"Chờ ghép {next_bis_vi}",
                "components": [],
                "tag": "GIỮ MẢNH",
                "priority": 45,
            })

        advice.sort(key=lambda a: a["priority"], reverse=True)
        return advice[:4]

    def score_armory_choices(
        self,
        armory_items: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
        pandora_items: bool = False,
    ) -> List[Dict[str, Any]]:
        """Score 3-5 Armory options ('★ CHỌN MÓN NÀY' / '✓ DÙNG TỐT' / '✕ BỎ QUA'), preserving slot_idx/rect/click_pt."""
        equipped: Counter[str] = Counter()
        active_debuffs: Set[str] = set()
        for raw_k, cnt in (equipped_counts or {}).items():
            nk = normalize_item_key(raw_k)
            c_val = max(0, int(cnt or 0))
            if nk and c_val > 0:
                equipped[nk] += c_val
                base_k = self._base_bis_key(nk)
                if base_k != nk:
                    equipped[base_k] += c_val
                dg = self._debuff_group(nk)
                if dg:
                    active_debuffs.add(dg)

        bis_counter: Counter[str] = Counter()
        needed_comps: Counter[str] = Counter()
        top_carry_roles: set[str] = set()
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}
        comp_trait_tokens, comp_traits_lower = self._build_comp_trait_matchers(target_comp)

        if target_comp:
            for items in target_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if not ik or ik in BASE_COMPONENTS_VI:
                        continue
                    base_bis = self._base_bis_key(ik)
                    if equipped[ik] > 0 or equipped[base_bis] > 0:
                        continue
                    bis_counter[base_bis] += 1
                    rec = ITEM_TO_RECIPE.get(base_bis)
                    if rec:
                        needed_comps[rec[0]] += 1
                        needed_comps[rec[1]] += 1

            # Determine top carry roles for Ornn Artifact matching
            carry_keys = [normalize_champ_key(k) for k in (target_comp.items or {}).keys() if k][:2]
            if not carry_keys:
                sorted_c = sorted(
                    [normalize_champ_key(c) for c in (target_comp.champs or []) if c],
                    key=lambda k: self.db.champions[k].cost if k in self.db.champions else 1,
                    reverse=True,
                )
                carry_keys = sorted_c[:2]
            for ck in carry_keys:
                ch = self.db.champions.get(ck)
                if ch and ch.role:
                    top_carry_roles.add(ch.role)

        bench_set = {normalize_item_key(c) for c in bench_components if normalize_item_key(c)}
        scored: List[Dict[str, Any]] = []
        for idx, entry in enumerate(armory_items):
            ik = normalize_item_key(entry.get("key", ""))
            base_ik = self._base_bis_key(ik)
            is_radiant = (base_ik != ik)
            score = 50.0
            reason = "Đồ phụ ít khớp bài"
            if ik in TACTICIAN_ITEMS:
                score = 99.0
                reason = "Vương Miện/Chảo Chiến Thuật (+1 Tướng!)"
            elif pandora_items and "emblem" in ik and target_comp is not None and self._matches_comp_emblem(ik, comp_trait_tokens, comp_traits_lower, entry):
                score = 97.0
                reason = "Ấn tộc/hệ chuẩn đội hình (Pandora)!"
            elif pandora_items and ik in ("spatula", "fryingpan"):
                score = 95.0
                reason = "Xẻng/Chảo quý — ghép Ấn cho Pandora xoay chuẩn hệ!"
            elif ik in bis_counter or base_ik in bis_counter:
                score = 94.0 + (4.0 if is_radiant else 0.0)
                reason = "Chuẩn BIS Ánh Sáng (Radiant) cực mạnh!" if is_radiant else "Chuẩn BIS đội hình"
            elif "emblem" in ik and target_comp is not None and self._matches_comp_emblem(ik, comp_trait_tokens, comp_traits_lower, entry):
                score = 93.0
                reason = "Ấn tộc/hệ chuẩn đội hình!"
            elif ik in artifact_roles and target_comp is not None and artifact_roles[ik] in top_carry_roles:
                score = 94.0 if pandora_items else 88.0
                reason = f"Tạo Tác Ornn hợp Carry ({artifact_roles[ik].upper()})"
            elif ik in BASE_COMPONENTS_VI:
                # Check if crafts an immediate BIS with a bench component
                immediate = False
                for bc in bench_set:
                    pair = tuple(sorted((ik, bc)))
                    rec = CRAFT_RECIPES.get(pair)
                    if rec and rec[0] in bis_counter:
                        immediate = True
                        score = 93.0 if pandora_items else 92.0
                        reason = f"Ghép ngay {rec[1]}"
                        break
                if not immediate:
                    if pandora_items:
                        score = 74.0 if needed_comps[ik] > 0 else 72.0
                        reason = "Mảnh lẻ (qua vòng Pandora tự xoay BIS)"
                    elif needed_comps[ik] > 0:
                        score = 72.0 + min(15.0, needed_comps[ik] * 5.0)
                        reason = "Mảnh BIS còn thiếu"
            elif pandora_items and "emblem" in ik:
                score = 86.0
                reason = "Ấn tộc/hệ (để khay Pandora xoay ra Ấn chuẩn bài)"
            elif (equipped[ik] > 0 or equipped[base_ik] > 0) and not pandora_items:
                score = 32.0
                reason = f"Đã có trên sân (x{max(equipped[ik], equipped[base_ik])})"
            elif ik in artifact_roles:
                score = 78.0 if pandora_items else 70.0
                reason = "Tạo Tác Ornn (Pandora xoay sang Tạo Tác chuẩn)" if pandora_items else "Tạo Tác Ornn đa dụng mạnh"
            elif ik in ITEM_ROLE_MAP or base_ik in ITEM_ROLE_MAP:
                score = (75.0 if pandora_items else 68.0) + (4.0 if is_radiant else 0.0)
                reason = "Đồ hoàn chỉnh (Pandora xoay thành BIS)" if pandora_items else ("Đồ Ánh Sáng đa dụng mạnh" if is_radiant else "Đồ hoàn chỉnh đa dụng mạnh")
            elif equipped[ik] > 0 or equipped[base_ik] > 0:
                score = 32.0
                reason = f"Đã có trên sân (x{max(equipped[ik], equipped[base_ik])})"

            # Deprioritize duplicate board debuff groups (Burn / Shred / Sunder)
            dg = self._debuff_group(ik)
            if dg and dg in active_debuffs and ik not in TACTICIAN_ITEMS and ik not in BASE_COMPONENTS_VI:
                score = max(10.0, score - 22.0)
                reason = f"Trùng hiệu ứng {dg.upper()} đã có trên sân (-22đ)"

            badge = "★ CHỌN MÓN NÀY" if score >= 85 else ("✓ DÙNG TỐT" if score >= 65 else "✕ BỎ QUA")
            out_entry: Dict[str, Any] = {
                **entry,
                "slot_idx": int(entry.get("slot_idx", entry.get("index", idx))),
                "score": round(score, 1),
                "badge": badge,
                "reason": reason,
            }
            if "rect" in entry:
                out_entry["rect"] = entry["rect"]
            if "click_pt" in entry:
                out_entry["click_pt"] = entry["click_pt"]
            scored.append(out_entry)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    _CAROUSEL_TOP_UNSET: Any = object()

    def _emblem_matches_comp(
        self,
        ik: str,
        entry_name: str,
        comp_trait_tokens: Set[str],
        comp_traits_lower: Set[str],
    ) -> bool:
        """Backward-compatible alias delegating to _matches_comp_emblem."""
        return self._matches_comp_emblem(
            ik,
            comp_trait_tokens,
            comp_traits_lower,
            entry={"name": entry_name} if entry_name else None,
        )

    def _synthesize_role_comp_weights(
        self,
        owned_board_champs: Optional[Sequence[str]] = None,
        target_champs: Optional[Sequence[str]] = None,
        target_comp: Optional[MetaComp] = None,
    ) -> Dict[str, float]:
        """Synthesize role-based base-component priority weights when target_comp.items is empty."""
        pool: List[Tuple[str, float]] = []
        for raw_ck in (owned_board_champs or []):
            ck = normalize_champ_key(str(raw_ck))
            if ck and ck != "unknown":
                pool.append((ck, 1.4))
        for raw_ck in (target_champs or []):
            ck = normalize_champ_key(str(raw_ck))
            if ck and ck != "unknown":
                pool.append((ck, 1.0))
        if not pool and target_comp is not None:
            for raw_ck in (target_comp.champs or []):
                ck = normalize_champ_key(str(raw_ck))
                if ck and ck != "unknown":
                    pool.append((ck, 1.0))
        if not pool:
            return {}

        role_comp_prefs: Dict[str, Dict[str, float]] = {
            "ap": {"needlesslylargerod": 1.0, "tearofthegoddess": 0.95, "sparringgloves": 0.65, "bfsword": 0.45, "recurvebow": 0.35},
            "ad": {"bfsword": 1.0, "recurvebow": 0.95, "sparringgloves": 0.85, "giantsbelt": 0.25},
            "bruiser": {"bfsword": 0.90, "recurvebow": 0.70, "giantsbelt": 0.65, "sparringgloves": 0.75, "negatroncloak": 0.55, "chainvest": 0.50},
            "ap_bruiser": {"needlesslylargerod": 0.90, "sparringgloves": 0.75, "tearofthegoddess": 0.70, "bfsword": 0.60, "negatroncloak": 0.45},
            "tank": {"giantsbelt": 0.85, "chainvest": 0.85, "negatroncloak": 0.75, "tearofthegoddess": 0.40},
        }
        acc: Dict[str, float] = {}
        for ck, src_w in pool:
            ch = self.db.champions.get(ck) if (self.db and getattr(self.db, "champions", None)) else None
            cost = int(ch.cost) if ch else 1
            c_mult = 2.0 if cost >= 4 else (1.4 if cost == 3 else 1.0)
            eff_r = _effective_champ_role(ck, self.db)
            carry_mult = 1.35 if eff_r in ("ap", "ad", "bruiser", "ap_bruiser") else 0.75
            w = src_w * c_mult * carry_mult
            for comp_k, pref in role_comp_prefs.get(eff_r, {}).items():
                acc[comp_k] = acc.get(comp_k, 0.0) + w * pref
        if not acc:
            return {}
        max_v = max(acc.values())
        if max_v <= 0.0:
            return {}
        return {k: round(28.0 * (v / max_v), 2) for k, v in acc.items()}

    def _compute_missing_bis_and_bench(
        self,
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
        pandora_items: bool = False,
        comp_item_plan: Optional[CompItemPlan] = None,
    ) -> Dict[str, Any]:
        """Compute tiered missing BIS (Carry #1 / Carry #2 & Main Tank / Other), exact component deficits & loose items."""
        _ = pandora_items
        eq_rem: Counter[str] = Counter()
        equipped_loose: Counter[str] = Counter()
        for raw_k, cnt in (equipped_counts or {}).items():
            nk = normalize_item_key(str(raw_k))
            c_val = max(0, int(cnt or 0))
            if not nk or c_val <= 0 or nk in _ALL_CONSUMABLE_KEYS:
                continue
            if nk in BASE_COMPONENTS_VI:
                equipped_loose[nk] += c_val
            else:
                base_k = self._base_bis_key(nk)
                eq_rem[base_k] += c_val

        bench_comp_list: List[str] = []
        for raw_b in (bench_components or []):
            bk = normalize_item_key(str(raw_b))
            if not bk or bk in _ALL_CONSUMABLE_KEYS:
                continue
            if bk in BASE_COMPONENTS_VI:
                bench_comp_list.append(bk)
            else:
                eq_rem[self._base_bis_key(bk)] += 1

        # Include loose base components ALREADY equipped on board units into bench_counts & bench_rem!
        bench_counts: Counter[str] = Counter(bench_comp_list) + Counter(equipped_loose)
        bench_rem: Counter[str] = Counter(bench_comp_list) + Counter(equipped_loose)

        # Collect ALL craftable Set 19 emblem recipes (static 16 + dynamic DB + db.items_map compositions)
        emblem_recipes_by_key: Dict[str, Tuple[str, str]] = {}
        for pair, emb_ik in self._emblem_recipes().items():
            if emb_ik and emb_ik not in ITEM_TO_RECIPE:
                emblem_recipes_by_key[emb_ik] = pair
        for k_it, info in (getattr(self.db, "items_map", None) or {}).items():
            if not isinstance(info, dict):
                continue
            comp_pair = info.get("composition") or []
            if isinstance(comp_pair, (list, tuple)) and len(comp_pair) == 2:
                c1 = normalize_item_key(str(comp_pair[0]))
                c2 = normalize_item_key(str(comp_pair[1]))
                if c1 in BASE_COMPONENTS_VI and c2 in BASE_COMPONENTS_VI:
                    nk_it = normalize_item_key(k_it)
                    if nk_it and nk_it not in ITEM_TO_RECIPE:
                        emblem_recipes_by_key.setdefault(nk_it, tuple(sorted((c1, c2))))  # type: ignore[arg-type]

        # Build strict priority order (Carry #1 -> Carry #2 / Main Tank -> Others)
        ordered_holders: List[Tuple[str, List[str]]] = []
        if comp_item_plan is not None and comp_item_plan.champ_bis:
            ordered_holders = [
                (ck, list(comp_item_plan.champ_bis.get(ck, [])))
                for ck in comp_item_plan.champ_priority
                if comp_item_plan.champ_bis.get(ck)
            ]
        elif target_comp is not None and getattr(target_comp, "items", None):
            tmp_plan = CompItemPlan.from_meta_comp(target_comp, self.db)
            ordered_holders = [
                (ck, list(tmp_plan.champ_bis.get(ck, [])))
                for ck in tmp_plan.champ_priority
                if tmp_plan.champ_bis.get(ck)
            ]

        unequipped_bis: List[Tuple[str, int]] = []  # (item_key, tier: 0=Carry#1, 1=Carry#2/MainTank, 2=Other)
        for idx, (_raw_ck, items) in enumerate(ordered_holders):
            tier = 0 if idx == 0 else (1 if idx == 1 else 2)
            for raw_it in (items or []):
                ik = self._base_bis_key(str(raw_it))
                if not ik or ik in BASE_COMPONENTS_VI:
                    continue
                if eq_rem[ik] > 0:
                    eq_rem[ik] -= 1
                    continue
                unequipped_bis.append((ik, tier))

        missing_c1_bis: Counter[str] = Counter()
        missing_c2_bis: Counter[str] = Counter()
        missing_other_bis: Counter[str] = Counter()
        for ik, tier in unequipped_bis:
            rec = ITEM_TO_RECIPE.get(ik) or emblem_recipes_by_key.get(ik)
            if rec:
                c1, c2 = rec
                can_craft = (
                    (c1 == c2 and bench_rem[c1] >= 2)
                    or (c1 != c2 and bench_rem[c1] >= 1 and bench_rem[c2] >= 1)
                )
                if can_craft:
                    bench_rem[c1] -= 1
                    bench_rem[c2] -= 1
                    continue
            if tier == 0:
                missing_c1_bis[ik] += 1
            elif tier == 1:
                missing_c2_bis[ik] += 1
            else:
                missing_other_bis[ik] += 1

        # Compute EXACT net missing component deficits by allocating bench_rem (includes equipped_loose)
        # against need_c1 -> need_c2 -> need_other FIRST! Zero-deficit components receive 0 BIS deficit bonus!
        need_c1: Counter[str] = Counter()
        need_c2: Counter[str] = Counter()
        need_other: Counter[str] = Counter()
        for tier_bis, need_ctr in (
            (missing_c1_bis, need_c1),
            (missing_c2_bis, need_c2),
            (missing_other_bis, need_other),
        ):
            for bi, cnt in tier_bis.items():
                rec = ITEM_TO_RECIPE.get(bi) or emblem_recipes_by_key.get(bi)
                if rec:
                    need_ctr[rec[0]] += cnt
                    need_ctr[rec[1]] += cnt

        avail_def = Counter(bench_rem)
        deficit_c1: Counter[str] = Counter()
        deficit_c2: Counter[str] = Counter()
        deficit_other: Counter[str] = Counter()
        for need_ctr, def_ctr in (
            (need_c1, deficit_c1),
            (need_c2, deficit_c2),
            (need_other, deficit_other),
        ):
            for comp_k, req_cnt in need_ctr.items():
                if req_cnt <= 0:
                    continue
                used = min(req_cnt, avail_def[comp_k])
                avail_def[comp_k] -= used
                rem_def = req_cnt - used
                if rem_def > 0:
                    def_ctr[comp_k] = rem_def

        return {
            "missing_c1_bis": missing_c1_bis,
            "missing_c2_bis": missing_c2_bis,
            "missing_other_bis": missing_other_bis,
            "deficit_c1": deficit_c1,
            "deficit_c2": deficit_c2,
            "deficit_other": deficit_other,
            "bench_counts": bench_counts,
            "bench_rem": bench_rem,
            "equipped_loose": equipped_loose,
            "emblem_recipes_by_key": emblem_recipes_by_key,
        }

    def rank_carousel_priorities(
        self,
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
        pandora_items: bool = False,
        top_k: int = 4,
        thief_gloves_priority: bool = False,
        top_n: Any = _CAROUSEL_TOP_UNSET,
        comp_item_plan: Optional[CompItemPlan] = None,
        owned_board_champs: Optional[List[str]] = None,
        target_champs: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank base components (including Frying Pan) to prioritize on Carousel using exact missing-BIS deficits."""
        info = self._compute_missing_bis_and_bench(
            target_comp,
            bench_components,
            equipped_counts=equipped_counts,
            pandora_items=pandora_items,
            comp_item_plan=comp_item_plan,
        )
        missing_c1_bis: Counter[str] = info["missing_c1_bis"]
        missing_c2_bis: Counter[str] = info["missing_c2_bis"]
        missing_other_bis: Counter[str] = info["missing_other_bis"]
        deficit_c1: Counter[str] = info["deficit_c1"]
        deficit_c2: Counter[str] = info["deficit_c2"]
        deficit_other: Counter[str] = info["deficit_other"]
        bench_counts: Counter[str] = info["bench_counts"]
        bench_rem: Counter[str] = info["bench_rem"]
        equipped_loose: Counter[str] = info["equipped_loose"]
        emblem_recipes: Dict[str, Tuple[str, str]] = info["emblem_recipes_by_key"]

        all_missing_bis = missing_c1_bis + missing_c2_bis + missing_other_bis
        role_comp_weights = (
            self._synthesize_role_comp_weights(owned_board_champs, target_champs, target_comp)
            if not all_missing_bis
            else {}
        )
        comp_trait_tokens, comp_traits_lower = self._build_comp_trait_matchers(target_comp)
        craftable_comp_emblems: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for ek, pair in emblem_recipes.items():
            if ek in all_missing_bis or self._matches_comp_emblem(ek, comp_trait_tokens, comp_traits_lower):
                craftable_comp_emblems[pair] = (ek, self._item_display_name(ek))

        comp_uses_pan = any("fryingpan" in pair for pair in craftable_comp_emblems)
        comp_uses_spat = any("spatula" in pair for pair in craftable_comp_emblems)
        bench_set = set(bench_counts.keys())

        flex_weights = {
            "bfsword": 12, "recurvebow": 13, "needlesslylargerod": 11,
            "tearofthegoddess": 10, "giantsbelt": 10, "chainvest": 9,
            "negatroncloak": 8, "sparringgloves": 11, "spatula": 14, "fryingpan": 14,
        }
        rows: List[Dict[str, Any]] = []
        for ck, vi_name in BASE_COMPONENTS_VI.items():
            score = float(flex_weights.get(ck, 6)) + float(role_comp_weights.get(ck, 0.0))
            tag = "ĐA DỤNG"
            reason = "Mảnh mở đầu đa dụng"

            if ck == "spatula" and (pandora_items or comp_uses_spat):
                score += 80.0 if pandora_items else 58.0
                tag = "XẺNG VÀNG"
                reason = "Xẻng Vàng quý (mảnh thường Pandora không xoay ra được)" if pandora_items else "Xẻng Vàng ghép Ấn chuẩn đội hình!"
            elif ck == "fryingpan" and (pandora_items or comp_uses_pan):
                score += 80.0 if pandora_items else 58.0
                tag = "CHẢO VÀNG"
                reason = "Chảo Vàng quý (mảnh thường Pandora không xoay ra được)" if pandora_items else "Chảo Vàng ghép Ấn chuẩn đội hình!"

            # Lucky Gloves: boost Sparring Gloves!
            if thief_gloves_priority and ck == "sparringgloves":
                if "sparringgloves" in bench_set:
                    score += 105.0
                    tag = "GĂNG ĐẠO TẶC"
                    reason = "Đo Ni Đóng Giày — ghép ngay Găng Đạo Tặc!"
                else:
                    score += 48.0
                    tag = "ƯU TIÊN GĂNG"
                    reason = "Đo Ni Đóng Giày — ưu tiên gom Găng Đấu Tập!"

            # Immediate craft check against remaining unreserved bench + loose board components
            best_craft_bonus = 0.0
            if ck in ("spatula", "fryingpan") and ({"spatula", "fryingpan"} & bench_set):
                best_craft_bonus = 172.0
                tag = "VƯƠNG MIỆN +1"
                reason = "Ghép ngay Vương Miện / Chảo Chiến Thuật (+1 Tướng)!"

            for bc, bc_cnt in bench_rem.items():
                if bc_cnt <= 0:
                    continue
                pair = tuple(sorted((ck, bc)))
                rec = CRAFT_RECIPES.get(pair)
                loose_carry_bonus = 15.0 if equipped_loose[bc] > 0 else 0.0
                if rec and rec[0] in TACTICIAN_ITEMS and 172.0 > best_craft_bonus:
                    best_craft_bonus = 172.0
                    tag = "VƯƠNG MIỆN +1"
                    reason = f"Ghép ngay {rec[1]} (+1 Slot)"
                elif rec and missing_c1_bis[rec[0]] > 0:
                    cand_b = (130.0 if pandora_items else 155.0) + loose_carry_bonus
                    if cand_b > best_craft_bonus:
                        best_craft_bonus = cand_b
                        tag = "GHÉP NGAY"
                        reason = (
                            f"Hoàn thiện {rec[1]} đang gắn trên Carry!"
                            if loose_carry_bonus > 0.0
                            else (f"Ghép ngay thành {rec[1]} trong vòng này!" if pandora_items else f"Ghép ngay {rec[1]} (Carry #1)")
                        )
                elif pair in craftable_comp_emblems and 142.0 > best_craft_bonus:
                    best_craft_bonus = 142.0
                    tag = "GHÉP ẤN"
                    reason = f"Ghép ngay {craftable_comp_emblems[pair][1]} chuẩn bài!"
                elif rec and missing_c2_bis[rec[0]] > 0:
                    cand_b = (120.0 if pandora_items else 138.0) + loose_carry_bonus
                    if cand_b > best_craft_bonus:
                        best_craft_bonus = cand_b
                        tag = "GHÉP NGAY"
                        reason = (
                            f"Hoàn thiện {rec[1]} đang gắn trên sân!"
                            if loose_carry_bonus > 0.0
                            else (f"Ghép ngay thành {rec[1]} trong vòng này!" if pandora_items else f"Ghép ngay {rec[1]} (Carry #2/Tank)")
                        )
                elif rec and missing_other_bis[rec[0]] > 0:
                    cand_b = 102.0 if pandora_items else 118.0
                    if cand_b > best_craft_bonus:
                        best_craft_bonus = cand_b
                        tag = "GHÉP NGAY"
                        reason = (
                            f"Ghép ngay thành {rec[1]} trong vòng này!"
                            if pandora_items
                            else f"Ghép ngay {rec[1]} (BIS)"
                        )
            score += best_craft_bonus

            # Exact net missing component deficits (zero-deficit components get 0 BIS bonus!)
            d1 = int(deficit_c1.get(ck, 0))
            d2 = int(deficit_c2.get(ck, 0))
            d_other = int(deficit_other.get(ck, 0))
            total_def = d1 + d2 + d_other
            if total_def > 0:
                if best_craft_bonus <= 0.0:
                    if pandora_items:
                        score += min(45.0, 18.0 * d1 + 12.0 * d2 + 8.0 * d_other)
                    else:
                        def_sc = 0.0
                        if d1 >= 1:
                            def_sc += 64.0 + 16.0 * min(2, d1 - 1)
                        if d2 >= 1:
                            def_sc += 46.0 + 10.0 * min(2, d2 - 1)
                        if d_other >= 1:
                            def_sc += 30.0 + 6.0 * min(2, d_other - 1)
                        score += min(112.0, def_sc)
                    if tag not in ("GHÉP NGAY", "GHÉP ẤN", "VƯƠNG MIỆN +1", "XẺNG VÀNG", "CHẢO VÀNG", "GĂNG ĐẠO TẶC"):
                        tag = "ƯU TIÊN"
                        reason = f"Còn thiếu đúng {total_def} mảnh BIS"
                else:
                    score += min(18.0, 7.0 * d1 + 4.0 * d2 + 2.0 * d_other)
            rows.append({
                "key": ck,
                "name": vi_name,
                "score": round(score, 1),
                "tag": tag,
                "reason": reason,
            })

        rows.sort(key=lambda r: r["score"], reverse=True)
        if top_n is not self._CAROUSEL_TOP_UNSET:
            return rows[: int(top_n)] if (top_n is not None and int(top_n) > 0) else rows
        return rows[: int(top_k)] if int(top_k) > 0 else rows

    def score_carousel_candidates(
        self,
        candidates: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
        stage_num: int = 2,
        directives: Optional[AugmentDirectives] = None,
        owned_copies: Optional[Dict[str, int]] = None,
        tactician_xy: Optional[Tuple[int, int]] = None,
        enemy_tacticians_xy: Optional[List[Tuple[int, int]]] = None,
        scale: float = 1.0,
        locked_track_id: Optional[Any] = None,
        hp: int = 100,
        pandora_items: bool = False,
        comp_item_plan: Optional[CompItemPlan] = None,
        owned_board_champs: Optional[List[str]] = None,
        nav_state: str = "",
        target_champs: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Joint Challenger Carousel scorer: S_total = S_item + S_champ + S_tactical + S_hyst."""
        if not candidates:
            return []

        d = directives or AugmentDirectives()
        eff_pandora = (bool(d.pandora_items) or bool(pandora_items)) and int(hp) > PANDORA_PANIC_HP
        info = self._compute_missing_bis_and_bench(
            target_comp,
            bench_components,
            equipped_counts=equipped_counts,
            pandora_items=eff_pandora,
            comp_item_plan=comp_item_plan,
        )
        missing_c1_bis: Counter[str] = info["missing_c1_bis"]
        missing_c2_bis: Counter[str] = info["missing_c2_bis"]
        missing_other_bis: Counter[str] = info["missing_other_bis"]
        deficit_c1: Counter[str] = info["deficit_c1"]
        deficit_c2: Counter[str] = info["deficit_c2"]
        deficit_other: Counter[str] = info["deficit_other"]
        bench_counts: Counter[str] = info["bench_counts"]
        bench_rem: Counter[str] = info["bench_rem"]
        equipped_loose: Counter[str] = info["equipped_loose"]
        emblem_recipes: Dict[str, Tuple[str, str]] = info["emblem_recipes_by_key"]

        all_missing_bis = missing_c1_bis + missing_c2_bis + missing_other_bis
        role_comp_weights = (
            self._synthesize_role_comp_weights(owned_board_champs, target_champs, target_comp)
            if not all_missing_bis
            else {}
        )
        comp_trait_tokens, comp_traits_lower = self._build_comp_trait_matchers(target_comp)

        # Build craftable Comp Emblem lookup (including Set 19 Spatula / Frying Pan emblem recipes)
        craftable_comp_emblems: Dict[Tuple[str, str], Tuple[str, str]] = {}
        comp_emblem_uses_key: Set[str] = set()
        for ek, pair in emblem_recipes.items():
            if ek in all_missing_bis or self._matches_comp_emblem(ek, comp_trait_tokens, comp_traits_lower):
                craftable_comp_emblems[pair] = (ek, self._item_display_name(ek))
                comp_emblem_uses_key.add(pair[0])
                comp_emblem_uses_key.add(pair[1])

        # Determine top-2 carry roles & comp champion set
        artifact_roles = _ARTIFACT_ROLE_MAP
        top_carry_roles: Set[str] = set()
        all_comp_roles: Set[str] = set()
        comp_champ_set: Set[str] = set()
        if target_comp is not None:
            comp_champ_set = {normalize_champ_key(c) for c in (target_comp.champs or []) if normalize_champ_key(c)}
            carry_keys = (
                list(comp_item_plan.champ_priority[:2])
                if (comp_item_plan is not None and comp_item_plan.champ_priority)
                else [normalize_champ_key(k) for k in (target_comp.items or {}).keys() if normalize_champ_key(k)][:2]
            )
            if not carry_keys:
                sorted_c = sorted(
                    list(comp_champ_set),
                    key=lambda k: self.db.champions[k].cost if k in self.db.champions else 1,
                    reverse=True,
                )
                carry_keys = sorted_c[:2]
            for ck in carry_keys:
                ch = self.db.champions.get(ck)
                if ch and ch.role:
                    top_carry_roles.add(ch.role)
            for ck in comp_champ_set:
                ch = self.db.champions.get(ck)
                if ch and ch.role:
                    all_comp_roles.add(ch.role)
        elif target_champs:
            comp_champ_set = {normalize_champ_key(c) for c in target_champs if normalize_champ_key(c)}
            for ck in comp_champ_set:
                ch = self.db.champions.get(ck)
                if ch and ch.role:
                    all_comp_roles.add(ch.role)

        owned_map: Dict[str, int] = {
            normalize_champ_key(str(k)): max(0, int(v or 0))
            for k, v in (owned_copies or {}).items()
            if normalize_champ_key(str(k))
        }

        tactician_keys = TACTICIAN_ITEMS
        sp_pan_keys = {"spatula", "fryingpan"}
        flex_weights = {
            "bfsword": 12.0,
            "recurvebow": 13.0,
            "needlesslylargerod": 11.0,
            "tearofthegoddess": 10.0,
            "giantsbelt": 10.0,
            "chainvest": 9.0,
            "negatroncloak": 8.0,
            "sparringgloves": 11.0,
            "spatula": 24.0,
            "fryingpan": 24.0,
        }

        # Rebalanced cost_bonus so a dead component on a 4-cost NEVER beats an exact missing Main Carry BIS component!
        # (2.5x only under eff_pandora when components morph freely!)
        cost_bonus_table = {1: 0.0, 2: 3.0, 3: 8.0, 4: 16.0, 5: 28.0}

        eff_scale = max(0.25, float(scale or 1.0))
        v_tac = 310.0 * eff_scale
        aspect = 172.0 / 245.0
        nav_up = str(nav_state or "").strip().upper()
        hyst_bonus = 3.0 if nav_up in ("CAGED_WAIT", "CAGED_PROBE") else 12.0

        scored: List[Dict[str, Any]] = []
        for cand in candidates:
            ik = normalize_item_key(str(cand.get("key") or cand.get("item_key") or ""))
            base_ik = self._base_bis_key(ik) if ik else ""
            cand_name = str(cand.get("name") or "")
            item_disp = ITEM_VI_NAMES.get(ik, cand_name or self._item_display_name(ik) if ik else "")

            # --------------------------------------------------------------
            # 1) S_item: Completed/Emblem/Artifact/Tactician OR Base Component
            # --------------------------------------------------------------
            s_item = 0.0
            item_reason = ""
            if ik and ik not in BASE_COMPONENTS_VI:
                if ik in tactician_keys:
                    s_item = 170.0
                    item_reason = f"{item_disp} (+1 Slot sân)"
                elif missing_c1_bis[ik] > 0 or missing_c1_bis[base_ik] > 0:
                    s_item = 160.0 + (6.0 if base_ik != ik else 0.0)
                    item_reason = f"Chuẩn BIS Carry #1 ({item_disp})"
                elif missing_c2_bis[ik] > 0 or missing_c2_bis[base_ik] > 0:
                    s_item = 144.0 + (5.0 if base_ik != ik else 0.0)
                    item_reason = f"Chuẩn BIS Carry #2/Tank ({item_disp})"
                elif "emblem" in ik and target_comp is not None and self._matches_comp_emblem(
                    ik, comp_trait_tokens, comp_traits_lower, entry={"name": cand_name}
                ):
                    s_item = 140.0
                    item_reason = f"Ấn tộc/hệ chuẩn bài ({item_disp})"
                elif ik in artifact_roles and target_comp is not None and artifact_roles[ik] in top_carry_roles:
                    s_item = 130.0
                    item_reason = f"Tạo Tác Ornn hợp Carry ({artifact_roles[ik].upper()})"
                elif missing_other_bis[ik] > 0 or missing_other_bis[base_ik] > 0:
                    s_item = 122.0 + (4.0 if base_ik != ik else 0.0)
                    item_reason = f"Chuẩn BIS đội hình ({item_disp})"
                else:
                    it_role = ITEM_ROLE_MAP.get(ik) or ITEM_ROLE_MAP.get(base_ik) or artifact_roles.get(ik) or ""
                    if it_role and (it_role in top_carry_roles or it_role == "flex" or (not top_carry_roles and it_role in all_comp_roles)):
                        s_item = 92.0
                        item_reason = f"Trang bị hợp vai trò ({item_disp})"
                    else:
                        s_item = 65.0
                        item_reason = f"Trang bị hoàn chỉnh đa dụng ({item_disp})"
                if d.thief_gloves_priority and ik in ("thiefsgloves", "thiefsglovesradiant"):
                    s_item = max(s_item, 148.0)
                    item_reason = "Đo Ni Đóng Giày: Găng Đạo Tặc siêu mạnh!"
            elif ik in BASE_COMPONENTS_VI:
                d1 = int(deficit_c1.get(ik, 0))
                d2 = int(deficit_c2.get(ik, 0))
                d_other = int(deficit_other.get(ik, 0))
                total_def = d1 + d2 + d_other

                # Check immediate crafts with unreserved bench + loose board components
                immediate_tier = 0.0
                immediate_reason = ""
                if ik in sp_pan_keys and (sp_pan_keys & set(bench_counts.keys())):
                    immediate_tier = 168.0
                    immediate_reason = "Ghép ngay Vương Miện / Chảo Chiến Thuật (+1 Slot)"
                for bc, bc_cnt in bench_rem.items():
                    if bc_cnt <= 0:
                        continue
                    pair = tuple(sorted((ik, bc)))
                    rec = CRAFT_RECIPES.get(pair)
                    loose_b = 10.0 if equipped_loose[bc] > 0 else 0.0
                    if rec and rec[0] in tactician_keys and 168.0 > immediate_tier:
                        immediate_tier = 168.0
                        immediate_reason = f"Ghép ngay {rec[1]} (+1 Slot)"
                    elif rec and missing_c1_bis[rec[0]] > 0:
                        cand_t = 155.0 + loose_b
                        if cand_t > immediate_tier:
                            immediate_tier = cand_t
                            immediate_reason = (
                                f"Hoàn thiện {rec[1]} đang gắn trên Carry!"
                                if loose_b > 0.0
                                else f"Ghép ngay {rec[1]} (Carry #1 BIS)"
                            )
                    elif pair in craftable_comp_emblems and 142.0 > immediate_tier:
                        immediate_tier = 142.0
                        immediate_reason = f"Ghép ngay {craftable_comp_emblems[pair][1]}"
                    elif rec and missing_c2_bis[rec[0]] > 0:
                        cand_t = 138.0 + loose_b
                        if cand_t > immediate_tier:
                            immediate_tier = cand_t
                            immediate_reason = (
                                f"Hoàn thiện {rec[1]} đang gắn trên sân!"
                                if loose_b > 0.0
                                else f"Ghép ngay {rec[1]} (Carry #2/Tank BIS)"
                            )
                    elif rec and missing_other_bis[rec[0]] > 0 and 118.0 > immediate_tier:
                        immediate_tier = 118.0
                        immediate_reason = f"Ghép ngay {rec[1]} (BIS)"

                if immediate_tier > 0.0:
                    # Multi-recipe tie-breaker even when immediate_tier > 0
                    tie_b = min(18.0, 7.0 * d1 + 4.0 * d2 + 2.0 * d_other)
                    s_item = immediate_tier + tie_b
                    item_reason = immediate_reason
                else:
                    # Exact unmet missing component deficit scoring (0 deficit -> 0 BIS bonus!)
                    def_score = 0.0
                    if d1 >= 1:
                        def_score += 64.0 + 16.0 * min(2, d1 - 1)
                    if d2 >= 1:
                        def_score += 46.0 + 10.0 * min(2, d2 - 1)
                    if d_other >= 1:
                        def_score += 30.0 + 6.0 * min(2, d_other - 1)
                    def_score = min(112.0, def_score)

                    flex_base = flex_weights.get(ik, 8.0) + float(role_comp_weights.get(ik, 0.0))
                    s_item = def_score + flex_base
                    if ik in sp_pan_keys and ik in comp_emblem_uses_key:
                        s_item = max(s_item, 76.0 + flex_base)
                        item_reason = f"{item_disp} ghép Ấn tộc/hệ mục tiêu"
                    elif total_def > 0:
                        item_reason = f"{item_disp} (thiếu đúng {total_def} mảnh BIS)"
                    else:
                        item_reason = f"{item_disp} đa dụng"

                # Over-saturation guard when bench already holds >= 2 copies with 0 remaining deficit
                bench_cnt = bench_counts.get(ik, 0)
                if (
                    bench_cnt >= 2
                    and total_def == 0
                    and immediate_tier < 118.0
                    and not (d.thief_gloves_priority and ik == "sparringgloves")
                ):
                    s_item -= 18.0 * (bench_cnt - 1)

                # Augment directives (Lucky Gloves -> prioritize Sparring Gloves)
                if d.thief_gloves_priority and ik == "sparringgloves":
                    s_item += 60.0
                    item_reason = "Đo Ni Đóng Giày: ưu tiên Găng Đấu Tập (+60)"

            if eff_pandora:
                if ik in tactician_keys:
                    pass
                elif ik in sp_pan_keys:
                    s_item = max(s_item, 105.0)
                else:
                    s_item *= 0.30

            # --------------------------------------------------------------
            # 2) S_champ: Champion Cost-Tier pedestal bonus + champ_key synergy
            # --------------------------------------------------------------
            ck = normalize_champ_key(str(cand.get("champ_key") or cand.get("champ") or ""))
            raw_cost = cand.get("champ_cost") if cand.get("champ_cost") is not None else cand.get("cost")
            try:
                champ_cost = int(raw_cost) if raw_cost is not None else 0
            except (TypeError, ValueError):
                champ_cost = 0
            if champ_cost <= 0 and ck and ck in self.db.champions:
                champ_cost = int(self.db.champions[ck].cost)

            cost_tier = min(5, champ_cost) if champ_cost >= 1 else 0
            cost_bonus = cost_bonus_table.get(cost_tier, 0.0)
            if eff_pandora:
                cost_bonus *= 2.5

            champ_syn = 0.0
            champ_reason = ""
            if ck:
                copies = owned_map.get(ck, 0)
                ch_info = self.db.champions.get(ck)
                c_disp = ch_info.name if ch_info else ck.title()
                in_comp = ck in comp_champ_set
                if copies == 8:
                    champ_syn = 110.0
                    champ_reason = f"Chốt {c_disp} 3★!"
                elif in_comp and copies == 0 and cost_tier >= 5:
                    champ_syn = 75.0
                    champ_reason = f"Thiếu {c_disp} 5v của bài"
                elif in_comp and copies == 0 and cost_tier == 4:
                    champ_syn = 55.0
                    champ_reason = f"Thiếu {c_disp} 4v của bài"
                elif (copies in (2, 5)) and (in_comp or not comp_champ_set):
                    champ_syn = 45.0
                    champ_reason = f"Lên {c_disp} 2★"
                elif in_comp:
                    champ_syn = 22.0
                    champ_reason = f"Tướng khung bài ({c_disp})"
            elif cost_tier >= 4:
                champ_reason = f"Tướng {cost_tier} vàng"

            s_champ = cost_bonus + champ_syn

            # --------------------------------------------------------------
            # 3) S_tactical: Reachability tie-breaker + Enemy-Steal Risk
            # --------------------------------------------------------------
            s_tactical = 0.0
            steal_pen = 0.0
            cand_xy = cand.get("xy") or cand.get("pos")
            if tactician_xy is not None and cand_xy is not None:
                dx_u = float(cand_xy[0]) - float(tactician_xy[0])
                dy_u = (float(cand_xy[1]) - float(tactician_xy[1])) / aspect
                eta_us = math.hypot(dx_u, dy_u) / v_tac
                reach_bonus = 12.0 * max(0.0, 1.0 - eta_us / 3.0)
                for ex_xy in (enemy_tacticians_xy or []):
                    if ex_xy is None:
                        continue
                    dx_e = float(cand_xy[0]) - float(ex_xy[0])
                    dy_e = (float(cand_xy[1]) - float(ex_xy[1])) / aspect
                    eta_e = math.hypot(dx_e, dy_e) / v_tac
                    if eta_e < eta_us - 0.35:
                        if eta_e < 0.45:
                            steal_pen += 55.0
                        else:
                            steal_pen += 28.0 * max(0.0, 1.0 - eta_e / 1.2)
                s_tactical = reach_bonus - steal_pen

            # --------------------------------------------------------------
            # 4) S_hyst: Anti-oscillation hysteresis on locked_track_id (12.0 FREE_NAV / 3.0 CAGED)
            # --------------------------------------------------------------
            cand_tid = cand.get("track_id")
            s_hyst = hyst_bonus if (locked_track_id is not None and cand_tid is not None and cand_tid == locked_track_id) else 0.0

            total_score = s_item + s_champ + s_tactical + s_hyst

            reason_parts: List[str] = []
            if item_reason:
                reason_parts.append(item_reason)
            if champ_reason:
                reason_parts.append(champ_reason)
            if steal_pen >= 40.0:
                reason_parts.append("⚠️ Địch sắp cướp!")
            elif steal_pen >= 10.0:
                reason_parts.append("⚠️ Địch đang áp sát")
            reason = " • ".join(reason_parts) or "Lựa chọn Chợ khả dụng"

            scored.append({
                **cand,
                "total_score": round(total_score, 1),
                "item_score": round(s_item, 1),
                "champ_score": round(s_champ, 1),
                "steal_penalty": round(steal_pen, 1),
                "reason": reason,
            })

        scored.sort(
            key=lambda r: (
                float(r["total_score"]),
                float(r["item_score"]),
                float(r["champ_score"]),
            ),
            reverse=True,
        )
        return scored


class ArtifactAdvisor:
    """Recommends optimal Ornn Artifacts for the active team composition."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def recommend(self, target_champs: List[str]) -> List[Dict[str, Any]]:
        if not target_champs:
            return []
        role_champs: Dict[str, List[str]] = {"ad": [], "ap": [], "bruiser": [], "tank": []}
        # Sort carries by cost descending so 4-5 cost carries appear first
        sorted_keys = sorted(
            target_champs,
            key=lambda k: self.db.champions[k].cost if k in self.db.champions else 1,
            reverse=True,
        )
        for ck in sorted_keys:
            ch = self.db.champions.get(ck)
            if not ch:
                continue
            role_champs.setdefault(ch.role, []).append(ch.name)

        results: List[Dict[str, Any]] = []
        seen_names: Set[str] = set()
        for art in ORNN_ARTIFACTS:
            art_key = normalize_item_key(art["key"])
            if art_key in REMOVED_LEGACY_ARTIFACTS or art_key == "statikkshiv":
                continue
            if art["name"] in seen_names:
                continue
            holders = role_champs.get(art["role"], [])
            if not holders:
                continue
            seen_names.add(art["name"])
            results.append({
                "key": art["key"],
                "name": art["name"],
                "role": art["role"].upper(),
                "desc": art["desc"],
                "holders": holders[:3],
                "score": len(holders) * 10 + (15 if art["role"] in ("ad", "ap") else 8),
            })
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:8]


# ---------------------------------------------------------------------------
# 5. Scout 7 Houses & Dynamic Comp Selector + MetaTFT Positioning Counter
# ---------------------------------------------------------------------------
class Scout7Analyzer:
    """Analyzes lobby contested traits, open S-Tier comps, and enemy carry side counter."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def analyze_from_live_pool(
        self,
        live_players: List[Any],
        target_comp: Optional[MetaComp],
        enemy_carry_side: str = "center",
    ) -> Dict[str, Any]:
        alive_enemies = [p for p in live_players if getattr(p, "alive", False) and not getattr(p, "is_me", False)]
        trait_counts: Counter[str] = Counter()
        contested_count = 0
        target_set = set(target_comp.champs if target_comp else [])

        for p in alive_enemies:
            p_champs = [u["key"] for u in getattr(p, "units", [])]
            if target_set and len(set(p_champs) & target_set) >= 2:
                contested_count += 1
            p_traits: Counter[str] = Counter()
            for ck in set(p_champs):
                ch = self.db.champions.get(ck)
                if ch:
                    for t in ch.traits:
                        p_traits[t] += 1
            for t, cnt in p_traits.items():
                if cnt >= 2:
                    trait_counts[t] += 1

        # Find open S-Tier comps (avg <= 4.25, count >= 15000, not Heartsteel, 0 contesters)
        open_s_tier: List[MetaComp] = []
        for comp in self.db.comps:
            if comp.avg_num > 4.25 or (comp.count > 0 and comp.count < 15000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            comp_contesters = sum(
                1 for p in alive_enemies
                if len({u["key"] for u in getattr(p, "units", [])} & set(comp.champs)) >= 2
            )
            if comp_contesters == 0:
                open_s_tier.append(comp)
            if len(open_s_tier) >= 3:
                break

        if enemy_carry_side == "left":
            side_advice = "Địch dồn cánh TRÁI (đáp góc PHẢI sân bạn) → an toàn ở cánh TRÁI"
        elif enemy_carry_side == "right":
            side_advice = "Địch dồn cánh PHẢI (đáp góc TRÁI sân bạn) → an toàn ở cánh PHẢI"
        else:
            side_advice = "Lobby xếp rải đều 2 cánh — giữ nguyên đội hình"

        return {
            "contested_count": contested_count,
            "trait_counts": dict(trait_counts.most_common(6)),
            "open_s_tier": open_s_tier,
            "enemy_side": enemy_carry_side,
            "side_advice": side_advice,
        }


_PURE_AD_ITEMS: Set[str] = {
    "deathblade",
    "infinityedge",
    "lastwhisper",
    "krakensfury",
    "madredsbloodrazor",
}
_PURE_AP_ITEMS: Set[str] = {
    "rabadonsdeathcap",
    "jeweledgauntlet",
    "archangelsstaff",
    "bluebuff",
    "voidstaff",
    "morellonomicon",
    "nashorstooth",
}


class DynamicCompSelector:
    """Suggests TOP 3 S-Tier comps matching current items/augments/units/contesters (1-click Overlay switch & Auto Flex)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    @staticmethod
    def _comp_id(comp: Optional[MetaComp]) -> str:
        if comp is None:
            return ""
        return str(getattr(comp, "cluster_key", "") or getattr(comp, "title", "") or "").strip()

    @staticmethod
    def _comp_slow_roll_lvl(comp: MetaComp) -> int:
        ps = (getattr(comp, "play_style", "") or "").lower()
        for tl in (5, 6, 7):
            if f"lvl {tl}" in ps or f"lv{tl}" in ps or f"lv {tl}" in ps:
                return tl
        return 0

    def _comp_trait_matchers(self, comp: Optional[MetaComp]) -> Tuple[Set[str], Set[str]]:
        comp_trait_tokens: Set[str] = set()
        comp_traits_lower: Set[str] = set()
        if not comp:
            return comp_trait_tokens, comp_traits_lower
        for t in (comp.traits or []):
            tl = strip_accents(str(t)).lower().strip()
            if tl:
                comp_traits_lower.add(tl)
                tok = re.sub(r"[^a-z0-9]", "", tl)
                if len(tok) >= 3:
                    comp_trait_tokens.add(tok)
        for api_t, disp_t in (getattr(self.db, "traits_map", None) or {}).items():
            if strip_accents(str(disp_t)).lower().strip() in comp_traits_lower:
                api_clean = re.sub(r"^(?:da_|tft\d*_)", "", str(api_t).lower())
                api_clean = re.sub(r"\d+$", "", api_clean)
                api_tok = re.sub(r"[^a-z0-9]", "", strip_accents(api_clean).lower())
                if len(api_tok) >= 3:
                    comp_trait_tokens.add(api_tok)
        return comp_trait_tokens, comp_traits_lower

    def _equipped_emblem_traits_norm(self, ik: str) -> Set[str]:
        out: Set[str] = set()
        nk = normalize_item_key(ik)
        if not nk or "emblem" not in nk:
            return out
        items_map = getattr(self.db, "items_map", None) or {}
        traits_map = getattr(self.db, "traits_map", None) or {}
        db_it = items_map.get(nk) or {}
        for t_api in list(db_it.get("associated_traits") or []) + list(db_it.get("incompatible_traits") or []):
            disp = traits_map.get(t_api) or traits_map.get(re.sub(r"\d+$", "", str(t_api))) or str(t_api)
            tn = strip_accents(str(disp)).lower().strip()
            if tn:
                out.add(tn)
        for cand_name in (db_it.get("name", ""), db_it.get("en_name", ""), nk):
            cn = strip_accents(str(cand_name or "")).lower().strip()
            if cn:
                out.add(cn)
        return out

    def _equipped_emblem_matches_comp(
        self,
        ik: str,
        comp_trait_tokens: Set[str],
        comp_traits_lower: Set[str],
    ) -> bool:
        nk = normalize_item_key(ik)
        if not nk or "emblem" not in nk or (not comp_trait_tokens and not comp_traits_lower):
            return False
        emblem_norms = self._equipped_emblem_traits_norm(nk)
        if emblem_norms & comp_traits_lower:
            return True
        flat_haystacks = [re.sub(r"[^a-z0-9]", "", s) for s in emblem_norms if s] + [nk]
        if any(tok in h for tok in comp_trait_tokens for h in flat_haystacks if h):
            return True
        return any(t in rn for t in comp_traits_lower if len(t) >= 3 for rn in emblem_norms if rn)

    def _collect_locked_emblem_traits(
        self,
        current_comp: Optional[MetaComp],
        directives: AugmentDirectives,
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> Set[str]:
        if current_comp is None:
            return set()
        cur_traits = {strip_accents(t).lower().strip() for t in (current_comp.traits or []) if t}
        if not cur_traits:
            return set()
        locked: Set[str] = set()
        for tr in (directives.granted_emblem_traits or []):
            tn = strip_accents(str(tr)).lower().strip()
            if tn and tn in cur_traits:
                locked.add(tn)
        for raw_k, cnt in (equipped_counts or {}).items():
            if not cnt or int(cnt) <= 0:
                continue
            nk = normalize_item_key(str(raw_k))
            if not nk or "emblem" not in nk:
                continue
            emb_norms = self._equipped_emblem_traits_norm(nk)
            for cur_t in cur_traits:
                cur_tok = re.sub(r"[^a-z0-9]", "", cur_t)
                if (
                    cur_t in emb_norms
                    or any(cur_t in en for en in emb_norms if len(cur_t) >= 3)
                    or (len(cur_tok) >= 3 and cur_tok in nk)
                ):
                    locked.add(cur_t)
        return locked

    def _comp_damage_profile(self, comp: MetaComp) -> str:
        """Classify comp primary carry damage type as 'ad' | 'ap' | 'mixed'."""
        ad_sig = 0
        ap_sig = 0
        for raw_ck, raw_items in ((comp.items or {}).items()):
            ck = normalize_champ_key(raw_ck)
            ch = self.db.champions.get(ck) if (self.db and getattr(self.db, "champions", None)) else None
            if ch and ch.role == "ad":
                ad_sig += 2
            elif ch and ch.role == "ap":
                ap_sig += 2
            for raw_it in (raw_items or []):
                base_k = ItemCraftPlanner._base_bis_key(raw_it)
                if base_k in _PURE_AD_ITEMS:
                    ad_sig += 1
                elif base_k in _PURE_AP_ITEMS:
                    ap_sig += 1
        if ad_sig == 0 and ap_sig == 0:
            non_tanks = []
            for raw_ck in (comp.champs or []):
                ck = normalize_champ_key(raw_ck)
                ch = self.db.champions.get(ck) if (self.db and getattr(self.db, "champions", None)) else None
                if ch and ch.role in ("ad", "ap"):
                    non_tanks.append((int(ch.cost), ch.role))
            non_tanks.sort(key=lambda x: x[0], reverse=True)
            for _cost, role in non_tanks[:2]:
                if role == "ad":
                    ad_sig += 1
                elif role == "ap":
                    ap_sig += 1
        if ad_sig > 0 and ap_sig == 0:
            return "ad"
        if ap_sig > 0 and ad_sig == 0:
            return "ap"
        return "mixed"

    def _count_item_direction_mismatch(
        self,
        comp: MetaComp,
        equipped_counts: Optional[Dict[str, int]],
    ) -> int:
        if not equipped_counts:
            return 0
        profile = self._comp_damage_profile(comp)
        if profile == "mixed":
            return 0
        mismatches = 0
        for raw_k, cnt in equipped_counts.items():
            c_val = max(0, int(cnt or 0))
            if c_val <= 0:
                continue
            base_k = ItemCraftPlanner._base_bis_key(str(raw_k))
            if profile == "ap" and base_k in _PURE_AD_ITEMS:
                mismatches += c_val
            elif profile == "ad" and base_k in _PURE_AP_ITEMS:
                mismatches += c_val
        return mismatches

    def _count_live_contesters(self, comp: MetaComp, live_players: Optional[List[Any]]) -> int:
        if not live_players:
            return 0
        comp_set = {normalize_champ_key(c) for c in (comp.champs or []) if normalize_champ_key(c)}
        if not comp_set:
            return 0
        core_set: Set[str] = set()
        for s in (getattr(comp, "stars", None) or getattr(comp, "star_targets", None) or []):
            ns = normalize_champ_key(s)
            if ns:
                core_set.add(ns)
        for k in ((comp.items or {}).keys()):
            nk = normalize_champ_key(k)
            if nk:
                core_set.add(nk)
        for ck in comp_set:
            ch = self.db.champions.get(ck) if (self.db and getattr(self.db, "champions", None)) else None
            if ch is not None and int(ch.cost) >= 4:
                core_set.add(ck)

        cnt = 0
        for p in live_players:
            if not getattr(p, "alive", False) or getattr(p, "is_me", False):
                continue
            p_keys = {
                normalize_champ_key(u.get("key", ""))
                for u in (getattr(p, "units", None) or [])
                if isinstance(u, dict) and u.get("key")
            }
            overlap = p_keys & comp_set
            if len(overlap) >= 3 or (len(overlap) >= 2 and bool(overlap & core_set)):
                cnt += 1
        return cnt

    def _score_comp(
        self,
        comp: MetaComp,
        bench_components: List[str],
        owned_champs: List[str],
        contested_titles: Optional[set[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        picked_augments: Optional[List[str]] = None,
        live_players: Optional[List[Any]] = None,
    ) -> Tuple[float, str, int]:
        owned_set = {normalize_champ_key(c) for c in owned_champs if c}
        norm_bench = [normalize_item_key(c) for c in bench_components if normalize_item_key(c)]
        bench_set = set(norm_bench)
        contested = contested_titles or set()

        score = (4.50 - comp.avg_num) * 40.0
        contesters = self._count_live_contesters(comp, live_players)
        if contesters > 0:
            score -= contesters * 30.0
        elif comp.title in contested:
            score -= 22.0

        overlap_units = len(owned_set & set(comp.champs))
        score += overlap_units * 14.0

        # Normalize equipped items via _base_bis_key (Radiant -> base BIS!) + track equipped Emblems
        eq_rem: Counter[str] = Counter()
        eq_emblems: List[str] = []
        for raw_k, cnt in (equipped_counts or {}).items():
            c_val = max(0, int(cnt or 0))
            nk = normalize_item_key(raw_k)
            if nk and c_val > 0:
                base_k = ItemCraftPlanner._base_bis_key(nk)
                eq_rem[base_k] += c_val
                if "emblem" in nk:
                    eq_emblems.extend([nk] * c_val)

        comp_bis: List[str] = []
        for items in comp.items.values():
            for raw_it in items:
                ik = ItemCraftPlanner._base_bis_key(raw_it)
                if ik and ik not in BASE_COMPONENTS_VI:
                    comp_bis.append(ik)

        equipped_bis_hits = 0
        remaining_bis: List[str] = []
        matched_bis_emblems: Counter[str] = Counter()
        for ik in comp_bis:
            if eq_rem[ik] > 0:
                equipped_bis_hits += 1
                eq_rem[ik] -= 1
                if "emblem" in ik:
                    matched_bis_emblems[ik] += 1
            else:
                remaining_bis.append(ik)
        score += equipped_bis_hits * 28.0

        # +26.0 for equipped matching Emblem (not already double-counted in comp_bis)
        comp_trait_tokens, comp_traits_lower = self._comp_trait_matchers(comp)
        eq_emblem_hits = 0
        for emb_k in eq_emblems:
            base_emb = ItemCraftPlanner._base_bis_key(emb_k)
            if matched_bis_emblems[base_emb] > 0:
                matched_bis_emblems[base_emb] -= 1
                continue
            if self._equipped_emblem_matches_comp(emb_k, comp_trait_tokens, comp_traits_lower):
                eq_emblem_hits += 1
                score += 26.0

        # Penalize AD/AP completed item direction mismatch (-22.0 per mismatched completed item)
        mismatch_cnt = self._count_item_direction_mismatch(comp, equipped_counts)
        if mismatch_cnt > 0:
            score -= mismatch_cnt * 22.0

        bench_rem: Counter[str] = Counter(norm_bench)
        craftable_bis_hits = 0
        partial_hits = 0
        for ik in remaining_bis:
            rec = ITEM_TO_RECIPE.get(ik)
            if not rec:
                continue
            c1, c2 = rec
            can_craft = (c1 == c2 and bench_rem[c1] >= 2) or (c1 != c2 and bench_rem[c1] >= 1 and bench_rem[c2] >= 1)
            if can_craft:
                craftable_bis_hits += 1
                bench_rem[c1] -= 1
                bench_rem[c2] -= 1
            elif c1 in bench_set or c2 in bench_set:
                partial_hits += 1
        score += craftable_bis_hits * 16.0 + partial_hits * 7.0

        # Augment synergy: live comp_augments S/A + Hero Augment fit + trait synergy
        aug_synergy_hits = 0
        hero_match_label = ""
        if picked_augments:
            directives_p = AugmentDirectives.from_augments(picked_augments, db=self.db)
            comp_champs_set = set(comp.champs)
            if directives_p.hero_augment_champ:
                if directives_p.hero_augment_champ in comp_champs_set:
                    score += 42.0
                    ch_h = self.db.champions.get(directives_p.hero_augment_champ)
                    hero_match_label = f"Lõi Tướng {ch_h.name if ch_h else directives_p.hero_augment_champ.title()}"
                else:
                    score -= 35.0

            comp_augs_raw = getattr(comp, "comp_augments", None) or {}
            if not comp_augs_raw and not (getattr(comp, "recommended_augments", None) or []):
                bp_c = _lookup_tier_s_blueprint(comp)
                if isinstance(bp_c, dict) and bp_c.get("fallback_augments"):
                    comp_augs_raw = _normalize_fallback_augments(bp_c.get("fallback_augments"))
            comp_augs_tok: Dict[str, str] = {}
            if isinstance(comp_augs_raw, dict):
                for k_ca, g_ca in comp_augs_raw.items():
                    ct = _canonical_token(str(k_ca))
                    if ct:
                        comp_augs_tok[ct] = str(g_ca or "").upper().strip()

            comp_traits_norm = comp_traits_lower
            comp_trait_api_tokens = comp_trait_tokens

            for raw_aug in picked_augments:
                pa_s = str(raw_aug or "").strip()
                if not pa_s:
                    continue
                aug_info = _resolve_augment_from_db(self.db, pa_s)
                pa_toks = {_canonical_token(pa_s)}
                if aug_info is not None:
                    pa_toks.update({_canonical_token(aug_info.api_name), _canonical_token(aug_info.name), _canonical_token(aug_info.en_name)})
                pa_toks.discard("")

                matched_grade = next((comp_augs_tok[t] for t in pa_toks if t in comp_augs_tok), "")
                if matched_grade in ("S+", "S"):
                    score += 32.0
                    aug_synergy_hits += 1
                    continue
                if matched_grade == "A":
                    score += 22.0
                    aug_synergy_hits += 1
                    continue

                matched_aug_trait = False
                if aug_info is not None and comp_traits_norm:
                    aug_tr = {strip_accents(t).lower().strip() for t in (aug_info.traits or []) if t}
                    if aug_tr & comp_traits_norm:
                        matched_aug_trait = True
                if not matched_aug_trait and comp_trait_api_tokens:
                    pa_flat = re.sub(r"[^a-z0-9]", "", strip_accents(pa_s).lower())
                    matched_aug_trait = any(tok in pa_flat for tok in comp_trait_api_tokens)
                if matched_aug_trait:
                    score += 24.0
                    aug_synergy_hits += 1

        parts = [f"Hạng TB {comp.avg_place}"]
        if hero_match_label:
            parts.append(hero_match_label)
        if eq_emblem_hits:
            parts.append(f"{eq_emblem_hits} Ấn chuẩn")
        if equipped_bis_hits:
            parts.append(f"{equipped_bis_hits} BIS")
        if craftable_bis_hits:
            parts.append(f"Ghép {craftable_bis_hits} BIS")
        elif partial_hits:
            parts.append(f"Khớp {partial_hits} mảnh")
        if aug_synergy_hits:
            parts.append(f"Hợp {aug_synergy_hits} Lõi")
        if contesters:
            parts.append(f"Tranh {contesters} nhà")
        return round(score, 1), " • ".join(parts), contesters

    def evaluate_augment_pivot(
        self,
        aug: AugmentInfo,
        current_comp: Optional[MetaComp],
        ctx: AugmentContext,
    ) -> Optional[Tuple[MetaComp, float, str]]:
        """Evaluate whether an off-comp Hero or Trait/Emblem augment justifies pivoting at 2-1 / 3-2."""
        st = parse_stage(ctx.stage)
        if st is None or st > (3, 2):
            return None

        directives = AugmentDirectives.from_augments(
            ctx.picked_augments,
            equipped_items=ctx.equipped_counts,
            db=self.db,
            item_bench=ctx.item_bench,
        )
        if directives.lock_board_units or directives.hero_augment_champ:
            return None

        aug_toks = {t for t in (_canonical_token(aug.api_name), _canonical_token(aug.name), _canonical_token(aug.en_name)) if t}
        hero_ck = _detect_hero_champ_from_tokens(aug_toks, aug=aug)
        aug_traits_norm = {strip_accents(t).lower().strip() for t in (aug.traits or []) if t}
        if not hero_ck and not aug_traits_norm:
            return None

        all_units = list(ctx.board_units or []) + list(ctx.bench_units or [])
        owned_champs: List[str] = []
        cur_comp_set = {normalize_champ_key(c) for c in (current_comp.champs or [])} if current_comp else set()
        cur_star_targets = {
            normalize_champ_key(s)
            for s in ((getattr(current_comp, "stars", None) or getattr(current_comp, "star_targets", None) or []) if current_comp else [])
            if normalize_champ_key(s)
        }
        copy_counts: Counter[str] = Counter()
        for u in all_units:
            uk = normalize_champ_key(u.get("key", ""))
            if uk and uk != "unknown":
                owned_champs.append(uk)
                star = max(1, int(u.get("star", 1) or 1))
                copy_counts[uk] += (9 if star >= 3 else (3 if star == 2 else 1))
                if current_comp is not None and uk in cur_comp_set:
                    ch = self.db.champions.get(uk)
                    cost = int(ch.cost) if ch else 1
                    if star >= 3 or (star >= 2 and cost >= 4):
                        return None
        if current_comp is not None and cur_star_targets:
            if any(copy_counts[st_k] >= 6 for st_k in cur_star_targets):
                return None

        # Commitment check: don't pivot off >=2 equipped BIS (including Radiant!) for current_comp
        if current_comp is not None and ctx.equipped_counts:
            eq_rem: Counter[str] = Counter()
            for raw_k, cnt in ctx.equipped_counts.items():
                base_k = ItemCraftPlanner._base_bis_key(raw_k)
                if base_k and int(cnt or 0) > 0:
                    eq_rem[base_k] += int(cnt)
            cur_bis = 0
            for items in current_comp.items.values():
                for raw_it in items:
                    ik = ItemCraftPlanner._base_bis_key(raw_it)
                    if ik and eq_rem[ik] > 0:
                        cur_bis += 1
                        eq_rem[ik] -= 1
            if cur_bis >= 2:
                return None

        # Emblem commitment lock: if granted/equipped emblem matches current_comp, candidates must share it!
        locked_emblem_traits = self._collect_locked_emblem_traits(current_comp, directives, ctx.equipped_counts)

        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (ctx.item_bench or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        aug_id_str = aug.api_name or aug.name
        picked_with_cand = list(ctx.picked_augments) + [aug_id_str]
        cur_id = self._comp_id(current_comp)
        cur_level = max(1, int(ctx.level or 1))

        cur_score = 0.0
        if current_comp is not None:
            cur_score, _, _ = self._score_comp(
                current_comp,
                bench_components=bench_comps,
                owned_champs=owned_champs,
                equipped_counts=dict(ctx.equipped_counts),
                picked_augments=list(ctx.picked_augments),
                live_players=ctx.live_players,
            )

        best_cand: Optional[MetaComp] = None
        best_score = -1e9
        best_reason = ""
        best_contesters = 99
        allow_heartsteel = any("heartsteel" in t for t in aug_traits_norm)

        for comp in self.db.comps:
            if current_comp is not None and self._comp_id(comp) == cur_id:
                continue
            if comp.avg_num > 4.42:
                continue
            if "heartsteel" in comp.title.lower() and not allow_heartsteel:
                continue
            # Slow-roll level lock: never pivot to slow-roll comp we already out-leveled (or lvl 5 at 3-2+)
            cand_sr = self._comp_slow_roll_lvl(comp)
            if cand_sr > 0 and (cur_level > cand_sr or (cand_sr == 5 and st >= (3, 2))):
                continue
            # AD/AP item direction lock: never pivot into comp with >=2 mismatched completed items!
            if self._count_item_direction_mismatch(comp, ctx.equipped_counts) >= 2:
                continue

            comp_champs = set(comp.champs)
            comp_traits = {strip_accents(t).lower().strip() for t in (comp.traits or []) if t}
            if locked_emblem_traits and not (comp_traits & locked_emblem_traits):
                continue
            comp_augs = getattr(comp, "comp_augments", None) or {}
            in_comp_augs = isinstance(comp_augs, dict) and any(
                _canonical_token(str(k)) in aug_toks for k in comp_augs.keys()
            )
            if hero_ck:
                if hero_ck not in comp_champs and hero_ck not in set(comp.stars or []):
                    continue
            else:
                if not ((aug_traits_norm & comp_traits) or in_comp_augs):
                    continue

            sc, rsn, cnt = self._score_comp(
                comp,
                bench_components=bench_comps,
                owned_champs=owned_champs,
                equipped_counts=dict(ctx.equipped_counts),
                picked_augments=picked_with_cand,
                live_players=ctx.live_players,
            )
            max_cnt = 1 if hero_ck else 0
            if cnt > max_cnt:
                continue
            if sc > best_score:
                best_score = sc
                best_cand = comp
                best_reason = rsn
                best_contesters = cnt

        if best_cand is None:
            return None
        delta = best_score - cur_score if current_comp is not None else best_score
        min_delta = 6.0 if hero_ck else 14.0
        if current_comp is not None and delta < min_delta:
            return None

        pivot_bonus = max(14.0, min(28.0, 16.0 + max(0.0, delta) * 0.25))
        open_txt = "rộng bài (0 nhà tranh)" if best_contesters == 0 else f"ít tranh ({best_contesters} nhà)"
        return best_cand, round(pivot_bonus, 1), f"{open_txt} • {best_reason}"

    def suggest_top_s_tier(
        self,
        bench_components: List[str],
        owned_champs: List[str],
        contested_titles: Optional[set[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        picked_augments: Optional[List[str]] = None,
        live_players: Optional[List[Any]] = None,
    ) -> List[Tuple[MetaComp, float, str]]:
        scored: List[Tuple[MetaComp, float, str]] = []
        for comp in self.db.comps:
            if comp.avg_num > 4.28 or (comp.count > 0 and comp.count < 12000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            sc, reason, _cnt = self._score_comp(
                comp,
                bench_components=bench_components,
                owned_champs=owned_champs,
                contested_titles=contested_titles,
                equipped_counts=equipped_counts,
                picked_augments=picked_augments,
                live_players=live_players,
            )
            scored.append((comp, sc, reason))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:3]

    def find_auto_pivot(
        self,
        current_comp: Optional[MetaComp],
        live_players: List[Any],
        state_dict: Dict[str, Any],
        stage: str,
        pivots_used: int = 0,
    ) -> Optional[Tuple[MetaComp, str]]:
        """Recommend an automatic pivot to an uncontested S-Tier comp when heavily contested early-mid game."""
        if current_comp is None or int(pivots_used) >= 2:
            return None
        st = parse_stage(stage)
        if st is None or st > (3, 5):
            return None

        # Collect units & equipped items first so Emblem & BIS commitment checks have complete state
        board_vals = list((state_dict.get("board") or {}).values())
        bench_vals = list((state_dict.get("bench") or {}).values())
        all_units = board_vals + bench_vals
        cur_comp_set = {normalize_champ_key(c) for c in (current_comp.champs or [])}
        cur_star_targets = {
            normalize_champ_key(s)
            for s in (getattr(current_comp, "stars", None) or getattr(current_comp, "star_targets", None) or [])
            if normalize_champ_key(s)
        }
        equipped_counts: Counter[str] = Counter()
        owned_champs: List[str] = []
        copy_counts: Counter[str] = Counter()

        for u in all_units:
            uk = normalize_champ_key(u.get("key", ""))
            if uk and uk != "unknown":
                owned_champs.append(uk)
                star = max(1, int(u.get("star", 1) or 1))
                copy_counts[uk] += (9 if star >= 3 else (3 if star == 2 else 1))
                ch = self.db.champions.get(uk)
                cost = int(ch.cost) if ch else 1
                if uk in cur_comp_set and (star >= 3 or (star >= 2 and cost >= 4)):
                    return None  # Committed to 3★ comp unit or 2★ 4-cost carry!
            for raw_it in (u.get("items") or []):
                ik = normalize_item_key(raw_it)
                if ik:
                    equipped_counts[ik] += 1

        if cur_star_targets and any(copy_counts[st_k] >= 6 for st_k in cur_star_targets):
            return None  # Committed with >= 6 copies of a star_target!

        # Never auto-pivot when locked by No Scout No Pivot or a Hero Augment already inside current_comp!
        picked_augs_pre = list(state_dict.get("augments") or [])
        directives_pre = AugmentDirectives.from_augments(
            picked_augs_pre,
            equipped_items=dict(equipped_counts),
            db=self.db,
            item_bench=state_dict.get("item_bench"),
        )
        if directives_pre.lock_board_units:
            return None
        if directives_pre.hero_augment_champ and directives_pre.hero_augment_champ in cur_comp_set:
            return None

        current_contesters = self._count_live_contesters(current_comp, live_players)
        if current_contesters < 2:
            return None

        # Commitment check: never pivot if >= 2 equipped BIS (including Radiant!) match current_comp
        cur_bis_rem: Counter[str] = Counter()
        for raw_k, cnt in equipped_counts.items():
            base_k = ItemCraftPlanner._base_bis_key(raw_k)
            if base_k and cnt > 0:
                cur_bis_rem[base_k] += cnt
        cur_equipped_bis = 0
        for items in current_comp.items.values():
            for raw_it in items:
                ik = ItemCraftPlanner._base_bis_key(raw_it)
                if ik and cur_bis_rem[ik] > 0:
                    cur_equipped_bis += 1
                    cur_bis_rem[ik] -= 1
        if cur_equipped_bis >= 2:
            return None  # Already committed with >=2 BIS items!

        # Emblem commitment lock
        locked_emblem_traits = self._collect_locked_emblem_traits(current_comp, directives_pre, dict(equipped_counts))

        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (state_dict.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        picked_augs = list(state_dict.get("augments") or [])
        cur_id = self._comp_id(current_comp)
        cur_level = max(1, int(state_dict.get("level") or 1))
        eq_dict = dict(equipped_counts)

        cur_score, _, _ = self._score_comp(
            current_comp,
            bench_components=bench_comps,
            owned_champs=owned_champs,
            equipped_counts=eq_dict,
            picked_augments=picked_augs,
            live_players=live_players,
        )

        best_cand: Optional[MetaComp] = None
        best_score = cur_score + 18.0 - 1e-9
        best_reason = ""
        for comp in self.db.comps:
            if self._comp_id(comp) == cur_id:
                continue
            if comp.avg_num > 4.45 or (comp.count > 0 and comp.count < 12000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            # Slow-roll level lock
            cand_sr = self._comp_slow_roll_lvl(comp)
            if cand_sr > 0 and (cur_level > cand_sr or (cand_sr == 5 and st >= (3, 2))):
                continue
            # Emblem commitment lock
            if locked_emblem_traits:
                cand_traits = {strip_accents(t).lower().strip() for t in (comp.traits or []) if t}
                if not (cand_traits & locked_emblem_traits):
                    continue
            # AD/AP item direction lock
            if self._count_item_direction_mismatch(comp, eq_dict) >= 2:
                continue

            sc, rsn, cnt = self._score_comp(
                comp,
                bench_components=bench_comps,
                owned_champs=owned_champs,
                equipped_counts=eq_dict,
                picked_augments=picked_augs,
                live_players=live_players,
            )
            if cnt == 0 and sc >= best_score:
                best_score = sc
                best_cand = comp
                best_reason = rsn

        if best_cand is not None:
            delta = best_score - cur_score
            return (
                best_cand,
                f"Tránh tranh bài ({current_contesters} nhà tranh {current_comp.title}) → xoay sang {best_cand.title} (+{delta:.0f}đ • {best_reason})",
            )
        return None


_FRONTLINE_TRAIT_KEYWORDS: Tuple[str, ...] = (
    "bodyguard", "vesi",
    "juggernaut", "dungsi",
    "bruiser", "dausi",
    "sentinel", "hove",
    "bastion",
    "frontman", "chuluc",
    "dote", "mosher", "hatchinh",
    "slayer", "daophu",
    "fighter", "chienbinh",
    "warden", "vanguard", "brawler",
)


def is_frontline_champ(
    champ_key: str,
    db: Optional[MetaTFTDatabase],
    items: Optional[Sequence[str]] = None,
) -> bool:
    """Return True if a champion is frontline by attack_range<=2, role ('tank'/'bruiser'), or frontline traits (respecting range extenders)."""
    if db is None or not getattr(db, "champions", None):
        return False
    ck = normalize_champ_key(champ_key)
    ch = db.champions.get(ck) or db.champions.get(champ_key)
    if ch is None:
        return False
    role_low = str(getattr(ch, "role", "") or "").lower()
    if items:
        norm_its = {ItemCraftPlanner._base_bis_key(str(it)) for it in items if it}
        if (norm_its & RANGE_EXTENDER_ITEMS) and role_low != "tank":
            return False
    atk_range = int(getattr(ch, "attack_range", 0) or 0)
    if 0 < atk_range <= 2:
        return True
    if role_low in ("tank", "bruiser"):
        return True
    raw_traits = list(getattr(ch, "traits", None) or []) + list(getattr(ch, "trait_api_names", None) or [])
    for tr in raw_traits:
        norm_t = re.sub(r"[^a-z0-9]", "", strip_accents(str(tr or "")).lower())
        if not norm_t:
            continue
        if any(kw in norm_t for kw in _FRONTLINE_TRAIT_KEYWORDS):
            return True
    return False


def build_counter_positioning(
    comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    mirror_side: bool = False,
    enemy_side: str = "center",
    anti_aoe_spread: bool = True,
    directives: Optional[AugmentDirectives] = None,
    board_items: Optional[Dict[str, Sequence[str]]] = None,
    board_state: Optional[Dict[Any, Any]] = None,
    live_players: Optional[List[Any]] = None,
) -> Dict[Tuple[int, int], str]:
    """Build tactical board map {(row, col): champ_key}, delegating to PositioningEngine when available with full Challenger fallback."""
    exiles_active = bool(directives and (directives.exiles or directives.exiles_isolated))

    try:
        from .positioning import PositioningEngine

        engine = PositioningEngine(db)
        units: Any = None
        if board_state:
            try:
                units = engine.build_unit_specs_from_board(board_state, target_comp=comp)
            except TypeError:
                units = engine.build_unit_specs_from_board(board_state)
        if not units and comp is not None:
            try:
                units = engine.build_unit_specs_from_comp(comp, board_items=board_items)
            except TypeError:
                units = engine.build_unit_specs_from_comp(comp)

        if units is not None:
            # Apply explicit board_items overrides when provided
            if board_items is not None:
                norm_bi: Dict[str, Tuple[str, ...]] = {}
                for k_bi, its_bi in (board_items or {}).items():
                    nk_bi = normalize_champ_key(str(k_bi))
                    if nk_bi:
                        norm_bi[nk_bi] = tuple(
                            ik for ik in (normalize_item_key(str(x)) for x in (its_bi or ())) if ik
                        )
                for sp in units:
                    sp_key = normalize_champ_key(getattr(sp, "key", ""))
                    if sp_key in norm_bi:
                        sp.items = norm_bi[sp_key]
                    elif not board_state:
                        sp.items = ()

            # Keep PositioningEngine 100% consistent with is_frontline_champ & range extenders (RFC / Sniper's Focus / Fishbones)
            for sp in units:
                sp_key = normalize_champ_key(getattr(sp, "key", ""))
                sp_items_raw = getattr(sp, "items", ()) or ()
                sp_items_base = {ItemCraftPlanner._base_bis_key(str(it)) for it in sp_items_raw if it}
                sp_role = str(getattr(sp, "role", "") or "").lower()
                if (sp_items_base & RANGE_EXTENDER_ITEMS) and sp_role != "tank":
                    if int(getattr(sp, "attack_range", 4) or 4) <= 2:
                        sp.attack_range = 4
                    if str(getattr(sp, "archetype", "") or "") in ("bruiser", "assassin_diver", "midrange"):
                        sp.archetype = "backline_carry"
                elif sp_key and is_frontline_champ(sp_key, db, items=sp_items_raw) and not getattr(sp, "is_frontline_archetype", False):
                    sp.attack_range = min(int(getattr(sp, "attack_range", 1) or 1), 2)
                    if str(getattr(sp, "archetype", "") or "") not in ("tank", "bruiser", "assassin_diver", "midrange"):
                        sp.archetype = "tank" if sp_role == "tank" else "bruiser"

            if board_items is not None and hasattr(engine, "_annotate_roles_and_priorities"):
                try:
                    for sp in units:
                        sp.is_primary_carry = False
                        sp.is_main_tank = False
                    engine._annotate_roles_and_priorities(units, target_comp=comp)
                except Exception:
                    pass

            plan = engine.solve_board(
                units,
                target_comp=comp,
                directives=directives,
                live_players=live_players,
                visual_enemy_side=enemy_side,
                mirror_side=mirror_side,
                anti_aoe_spread=anti_aoe_spread,
                stability_weight=1.8 if board_state else 0.0,
            )
            # Audit Fix C1: PositioningPlan exposes `assignments` (and keep `board_map` compatibility)
            bmap = getattr(plan, "assignments", None)
            if not isinstance(bmap, dict) or (not bmap and units):
                bmap = getattr(plan, "board_map", None)
            if isinstance(bmap, dict) and (bmap or not units):
                board_res = dict(bmap)
                # Ensure 180-deg enemy_side Main Tank counter-shift (enemy left -> OUR right col 4; right -> col 2)
                # whenever no conflicting positioning directive / isolation / solo Gargoyle override applies.
                if (
                    enemy_side in ("left", "right")
                    and not (
                        directives
                        and (
                            directives.solo_plate
                            or directives.twin_guardians
                            or directives.strange_duet
                            or exiles_active
                        )
                    )
                ):
                    pref_col = 4 if enemy_side == "left" else 2
                    front = [(rc, ck) for rc, ck in board_res.items() if rc[0] == 0]
                    if front:
                        comp_items_k = {
                            normalize_champ_key(k)
                            for k, v in ((comp.items if comp else {}) or {}).items()
                            if normalize_champ_key(k) and v
                        }
                        spec_by_key = {normalize_champ_key(getattr(sp, "key", "")): sp for sp in units}

                        def _rank_tank(item: Tuple[Tuple[int, int], str]) -> Tuple[int, int, int, int]:
                            ck_t = normalize_champ_key(item[1])
                            sp_t = spec_by_key.get(ck_t)
                            ch_t = db.champions.get(ck_t) if (db is not None and getattr(db, "champions", None)) else None
                            role_t = str(getattr(sp_t, "role", "") or (ch_t.role if ch_t else "")).lower()
                            cost_t = int(getattr(sp_t, "cost", 0) or (ch_t.cost if ch_t else 1))
                            return (
                                1 if getattr(sp_t, "is_main_tank", False) else 0,
                                1 if ck_t in comp_items_k else 0,
                                1 if role_t == "tank" else 0,
                                cost_t,
                            )

                        front.sort(key=_rank_tank, reverse=True)
                        main_rc, main_ck = front[0]
                        target_rc = (0, pref_col)
                        if main_rc != target_rc:
                            sp_m = spec_by_key.get(normalize_champ_key(main_ck))
                            m_items = {
                                ItemCraftPlanner._base_bis_key(str(it))
                                for it in (getattr(sp_m, "items", None) or ())
                                if it
                            }
                            is_iso_m = (normalize_champ_key(main_ck) == "amumu") or ("hullcrusher" in m_items)
                            is_solo_garg = (len(front) == 1) and ("gargoylestoneplate" in m_items)
                            if not is_solo_garg:
                                if target_rc not in board_res:
                                    adj_conflict = is_iso_m and any(
                                        (0, pref_col + dc) in board_res and (0, pref_col + dc) != main_rc
                                        for dc in (-1, 1)
                                    )
                                    if not adj_conflict:
                                        del board_res[main_rc]
                                        board_res[target_rc] = main_ck
                                else:
                                    other_ck = board_res[target_rc]
                                    sp_o = spec_by_key.get(normalize_champ_key(other_ck))
                                    o_items = {
                                        ItemCraftPlanner._base_bis_key(str(it))
                                        for it in (getattr(sp_o, "items", None) or ())
                                        if it
                                    }
                                    is_iso_o = (normalize_champ_key(other_ck) == "amumu") or ("hullcrusher" in o_items)
                                    if not is_iso_m and not is_iso_o:
                                        board_res[target_rc] = main_ck
                                        board_res[main_rc] = other_ck
                return board_res
    except Exception:
        pass

    # Graceful legacy fallback when PositioningEngine is unavailable
    if comp is None:
        return {}
    comp_items_norm: Dict[str, List[str]] = {
        normalize_champ_key(k): [ItemCraftPlanner._base_bis_key(str(x)) for x in (v or []) if x]
        for k, v in ((comp.items or {}).items())
        if normalize_champ_key(k)
    }
    has_explicit_board_items = board_items is not None
    norm_board_items: Dict[str, List[str]] = {}
    for k, its in (board_items or {}).items():
        nk = normalize_champ_key(k)
        if nk:
            norm_board_items[nk] = [ItemCraftPlanner._base_bis_key(str(x)) for x in (its or []) if x]

    def _champ_items(ck: str) -> List[str]:
        nk = normalize_champ_key(ck)
        if has_explicit_board_items:
            return norm_board_items.get(nk, [])
        return comp_items_norm.get(nk, [])

    def _has_comp_bis(ck: str) -> int:
        nk = normalize_champ_key(ck)
        return 1 if bool(comp_items_norm.get(nk)) else 0

    def _cost(ck: str) -> int:
        ch = db.champions.get(normalize_champ_key(ck)) if (db is not None and getattr(db, "champions", None)) else None
        return int(ch.cost) if ch else 1

    def _role(ck: str) -> str:
        ch = db.champions.get(normalize_champ_key(ck)) if (db is not None and getattr(db, "champions", None)) else None
        return str(ch.role).lower() if ch and ch.role else "ad"

    def _is_isolated_tank(ck: str) -> bool:
        nk = normalize_champ_key(ck)
        return nk == "amumu" or ("hullcrusher" in _champ_items(nk))

    frontline_keys = {ck for ck in comp.champs if is_frontline_champ(ck, db, items=_champ_items(ck))}
    if comp.positioning:
        try:
            board = assign_unique_board_slots(
                comp.positioning,
                comp.champs,
                mirror_side=mirror_side,
                frontline_keys=frontline_keys,
                db=db,
            )
        except TypeError:
            try:
                board = assign_unique_board_slots(
                    comp.positioning,
                    comp.champs,
                    mirror_side=mirror_side,
                    frontline_keys=frontline_keys,
                )
            except TypeError:
                try:
                    board = assign_unique_board_slots(
                        comp.positioning,
                        comp.champs,
                        mirror_side=mirror_side,
                        db=db,
                    )
                except TypeError:
                    board = assign_unique_board_slots(
                        comp.positioning,
                        comp.champs,
                        mirror_side=mirror_side,
                    )
        # If range-extender turned a non-tank melee into backline, pull them off Row 0/1 to backline
        for rc, ck in list(board.items()):
            if rc[0] <= 1 and ck not in frontline_keys and (set(_champ_items(ck)) & RANGE_EXTENDER_ITEMS):
                back_pref = [6, 0, 5, 1, 4, 2, 3] if (mirror_side or (directives and directives.its_me_baby)) else [0, 6, 1, 5, 2, 4, 3]
                new_rc = next(((r, c) for r in (3, 2) for c in back_pref if (r, c) not in board), None)
                if new_rc is not None:
                    del board[rc]
                    board[new_rc] = ck
    else:
        # Role-based default layout sorted by (has_comp_bis, cost) desc so Main Carry gets corner & Main Tank gets (0, 3)
        board = {}
        tanks, bruisers, carries = [], [], []
        for ck in comp.champs:
            role = _role(ck)
            if role == "tank":
                tanks.append(ck)
            elif role == "bruiser" or is_frontline_champ(ck, db, items=_champ_items(ck)):
                bruisers.append(ck)
            else:
                carries.append(ck)
        tanks.sort(key=lambda ck: (_has_comp_bis(ck), _cost(ck)), reverse=True)
        bruisers.sort(key=lambda ck: (_has_comp_bis(ck), _cost(ck)), reverse=True)
        carries.sort(key=lambda ck: (_has_comp_bis(ck), _cost(ck)), reverse=True)
        front_cols = [3, 2, 4, 1, 5, 0, 6]
        if directives and directives.its_me_baby:
            back_cols = [6, 0, 5, 1, 4, 2, 3]
        else:
            back_cols = [6, 0, 5, 1, 4, 2, 3] if mirror_side else [0, 6, 1, 5, 2, 4, 3]
        for idx, ck in enumerate(tanks[:7]):
            board[(0, front_cols[idx])] = ck
        for idx, ck in enumerate(bruisers[:7]):
            board[(1, front_cols[idx])] = ck
        for idx, ck in enumerate(carries[:7]):
            board[(3, back_cols[idx])] = ck

    # It's Me Baby: place Main Carry at bottom-right spotlight hex (3, 6)
    if directives and directives.its_me_baby:
        back_cands = [(rc, ck) for rc, ck in board.items() if rc[0] in (2, 3) and ck not in frontline_keys]
        if back_cands:
            back_cands.sort(key=lambda x: (_has_comp_bis(x[1]), _cost(x[1]), 1 if x[0][0] == 3 else 0), reverse=True)
            mc_rc, mc_ck = back_cands[0]
            if mc_rc != (3, 6):
                if (3, 6) in board:
                    board[mc_rc] = board[(3, 6)]
                else:
                    del board[mc_rc]
                board[(3, 6)] = mc_ck

    # Solo Plate: keep 1 main tank solo on Row 0 at (0, 3); overflow frontline shifts to Row 1
    if directives and directives.solo_plate and not directives.twin_guardians:
        row0 = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
        if row0:
            row0.sort(
                key=lambda x: (
                    1 if "gargoylestoneplate" in set(_champ_items(x[1])) else 0,
                    _has_comp_bis(x[1]),
                    1 if _role(x[1]) == "tank" else 0,
                    _cost(x[1]),
                ),
                reverse=True,
            )
            solo_rc, solo_ck = row0[0]
            for ov_rc, ov_ck in row0[1:]:
                dst = next(((r, c) for r in (1, 2) for c in (3, 2, 4, 1, 5, 0, 6) if (r, c) not in board), None)
                if dst is not None:
                    del board[ov_rc]
                    board[dst] = ov_ck
            if solo_rc != (0, 3) and (0, 3) not in board:
                del board[solo_rc]
                board[(0, 3)] = solo_ck

    # Twin Guardians: at most 2 Main Tanks on Row 0; overflow tanks shift to Row 1
    if directives and directives.twin_guardians:
        row0 = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
        if len(row0) > 2:
            row0.sort(key=lambda x: (_has_comp_bis(x[1]), 1 if _role(x[1]) == "tank" else 0, _cost(x[1])), reverse=True)
            for ov_rc, ov_ck in row0[2:]:
                dst = next(((r, c) for r in (1, 2) for c in (3, 2, 4, 1, 5, 0, 6) if (r, c) not in board), None)
                if dst is not None:
                    del board[ov_rc]
                    board[dst] = ov_ck

    # Ionic Spark / Evenshroud (spectralgauntlet) holder priority at center frontline (0, 3)
    if not exiles_active:
        aura_holders = [
            (rc, ck) for rc, ck in board.items()
            if rc[0] in (0, 1) and bool({"ionicspark", "spectralgauntlet"} & set(_champ_items(ck)))
        ]
        if aura_holders:
            aura_holders.sort(key=lambda x: (1 if x[0][0] == 0 else 0, _has_comp_bis(x[1]), _cost(x[1])), reverse=True)
            a_rc, a_ck = aura_holders[0]
            if a_rc != (0, 3):
                # Respect Twin Guardians / Solo Plate cap if pulling from Row 1 onto Row 0
                row0_count = sum(1 for rc in board if rc[0] == 0)
                if (0, 3) in board:
                    board[a_rc] = board[(0, 3)]
                    board[(0, 3)] = a_ck
                elif not (directives and directives.twin_guardians and a_rc[0] != 0 and row0_count >= 2) and not (
                    directives and directives.solo_plate and a_rc[0] != 0 and row0_count >= 1
                ):
                    del board[a_rc]
                    board[(0, 3)] = a_ck

    # Hullcrusher / Amumu / Exiles: isolated spacing on Row 0 [0, 2, 4, 6]
    iso_row0_units = [(rc, ck) for rc, ck in board.items() if rc[0] == 0 and _is_isolated_tank(ck)]
    if exiles_active:
        row0_all = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
        if row0_all:
            iso_cols = [2, 4, 0, 6]
            row0_all.sort(
                key=lambda x: (1 if _is_isolated_tank(x[1]) else 0, _has_comp_bis(x[1]), _cost(x[1])),
                reverse=True,
            )
            for old_rc, _ in row0_all:
                del board[old_rc]
            for idx, (_old_rc, ck) in enumerate(row0_all):
                if idx < len(iso_cols):
                    board[(0, iso_cols[idx])] = ck
                else:
                    dst = next(((r, c) for r in (1, 2) for c in (1, 3, 5, 0, 2, 4, 6) if (r, c) not in board), None)
                    if dst is not None:
                        board[dst] = ck
        row3_all = [(rc, ck) for rc, ck in board.items() if rc[0] == 3]
        if 2 <= len(row3_all) <= 4:
            has_adj_r3 = any((3, rc[1] + 1) in board for rc, _ in row3_all)
            if has_adj_r3:
                r3_cols = [6, 4, 2, 0] if ((directives and directives.its_me_baby) or mirror_side) else [0, 2, 4, 6]
                row3_all.sort(key=lambda x: (_has_comp_bis(x[1]), _cost(x[1])), reverse=True)
                for old_rc, _ in row3_all:
                    del board[old_rc]
                for idx, (_old_rc, ck) in enumerate(row3_all):
                    board[(3, r3_cols[idx])] = ck
    elif iso_row0_units:
        row0_all = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
        iso_cks = {ck for _, ck in iso_row0_units}
        other_r0 = [ck for _, ck in row0_all if ck not in iso_cks]
        for old_rc, _ in row0_all:
            del board[old_rc]
        # Keep Ionic Spark/Evenshroud holder at (0, 3) when isolating a single Amumu/Hullcrusher at corner (0, 0)!
        if len(iso_row0_units) == 1 and len(other_r0) <= 5:
            board[(0, 0)] = iso_row0_units[0][1]
            other_r0.sort(
                key=lambda ck: (
                    1 if bool({"ionicspark", "spectralgauntlet"} & set(_champ_items(ck))) else 0,
                    _has_comp_bis(ck),
                    _cost(ck),
                ),
                reverse=True,
            )
            # Leave (0, 1) empty so (0, 0) stays completely isolated!
            for idx, ck in enumerate(other_r0):
                rem_cols = (3, 4, 2, 5, 6)
                if idx < len(rem_cols):
                    board[(0, rem_cols[idx])] = ck
                else:
                    dst = next(((r, c) for r in (1, 2) for c in (3, 2, 4, 1, 5, 0, 6) if (r, c) not in board), None)
                    if dst is not None:
                        board[dst] = ck
        else:
            ordered_r0 = [ck for _, ck in iso_row0_units] + other_r0
            iso_cols = [0, 6, 2, 4]
            for idx, ck in enumerate(ordered_r0):
                if idx < len(iso_cols):
                    board[(0, iso_cols[idx])] = ck
                else:
                    dst = next(((r, c) for r in (1, 2) for c in (3, 2, 4, 1, 5, 0, 6) if (r, c) not in board), None)
                    if dst is not None:
                        board[dst] = ck

    # Optional anti-AoE spread if 2 backline carries sit directly adjacent
    # NEVER break Zeke's Herald / Chalice of Power / Group Hug / Unified Resistance clusters!
    preserve_back_cluster = bool(
        (directives and directives.group_hug)
        or any(
            bool({"zekesherald", "chaliceofpower", "chalice"} & set(_champ_items(ck)))
            for rc, ck in board.items()
            if rc[0] == 3
        )
    )
    if anti_aoe_spread and not preserve_back_cluster:
        back_units = [(rc, ck) for rc, ck in board.items() if rc[0] == 3]
        if len(back_units) >= 2:
            back_units.sort(key=lambda x: x[0][1])
            (r1, c1), ck1 = back_units[0]
            (r2, c2), ck2 = back_units[1]
            if abs(c1 - c2) <= 1:
                # Don't yank Main Carry off (3, 6) when It's Me Baby is active
                move_rc, move_ck = ((r1, c1), ck1) if (directives and directives.its_me_baby and (r2, c2) == (3, 6)) else ((r2, c2), ck2)
                alt_col = 6 - move_rc[1]
                if (3, alt_col) not in board:
                    del board[move_rc]
                    board[(3, alt_col)] = move_ck

    # Frontline Main Tank counter-shift toward enemy carry landing side (180° rotated TFT board!)
    # enemy_side == "left" -> enemy carry lands on OUR RIGHT -> Main Tank at col 4; "right" -> col 2!
    if enemy_side in ("left", "right") and not (directives and directives.solo_plate):
        pref_col = 4 if enemy_side == "left" else 2
        front = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
        if front:
            front.sort(
                key=lambda item: (
                    _has_comp_bis(item[1]),
                    1 if _role(item[1]) == "tank" else 0,
                    _cost(item[1]),
                ),
                reverse=True,
            )
            main_rc, main_ck = front[0]
            target_rc = (0, pref_col)
            if main_rc != target_rc:
                if target_rc not in board:
                    adj_conflict = (
                        (exiles_active or _is_isolated_tank(main_ck))
                        and any((0, pref_col + dc) in board and (0, pref_col + dc) != main_rc for dc in (-1, 1))
                    )
                    if not adj_conflict:
                        del board[main_rc]
                        board[target_rc] = main_ck
                else:
                    # Swap Main Tank into (0, pref_col) when occupied by a weaker tank!
                    other_ck = board[target_rc]
                    board[target_rc] = main_ck
                    board[main_rc] = other_ck

    return board


def plan_carousel_orbit(
    tactician_xy: Tuple[int, int],
    target_xy: Tuple[int, int],
    center_xy: Tuple[int, int],
    obstacles_xy: List[Tuple[int, int]],
    scale: float = 1.0,
    apply_lead: bool = True,
    omega: float = -0.33,
    tactician_speed: Optional[float] = None,
    ring_radii: Optional[Tuple[float, float]] = None,
    prev_orbit_dir: int = 0,
    latency_s: float = 0.08,
) -> Tuple[str, Tuple[int, int]]:
    """Exact-TOF intercept & dynamic swept-time collision-avoidance Carousel navigator ('orbit' | 'grab')."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    tx, ty = float(tactician_xy[0]), float(tactician_xy[1])
    gx, gy = float(target_xy[0]), float(target_xy[1])
    s = max(0.25, float(scale or 1.0))

    if ring_radii is not None and len(ring_radii) == 2 and ring_radii[0] > 1.0 and ring_radii[1] > 1.0:
        rx = float(ring_radii[0])
        ry = float(ring_radii[1])
    else:
        rx = 245.0 * s
        ry = 172.0 * s

    aspect = max(0.35, min(1.5, ry / max(1.0, rx)))
    v_tac = (
        float(tactician_speed)
        if (tactician_speed is not None and float(tactician_speed) > 1.0)
        else (310.0 * s)
    )
    lat = max(0.0, float(latency_s))
    w = float(omega)

    def _world_dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        dx = p1[0] - p2[0]
        dy = (p1[1] - p2[1]) / aspect
        return math.hypot(dx, dy)

    def _wrap_angle(ang: float) -> float:
        return (ang + math.pi) % (2.0 * math.pi) - math.pi

    # Elliptical normalized polar coordinates on champion ring (rx, ry)
    tx_n, ty_n = (tx - cx) / rx, (ty - cy) / ry
    r_norm_t = math.hypot(tx_n, ty_n)
    theta_t = math.atan2(ty_n, tx_n)

    gx_n, gy_n = (gx - cx) / rx, (gy - cy) / ry
    rho_g = math.hypot(gx_n, gy_n)
    theta_g = math.atan2(gy_n, gx_n)

    # 1) 3-iteration Exact Time-of-Flight (TOF) Intercept
    t_star = max(0.05, min(1.80, _world_dist((tx, ty), (gx, gy)) / v_tac + lat))
    if apply_lead:
        theta_lead = theta_g
        p_lead = (gx, gy)
        for _ in range(3):
            theta_lead = theta_g + w * t_star
            p_lead = (
                cx + 0.94 * rho_g * rx * math.cos(theta_lead),
                cy + 0.94 * rho_g * ry * math.sin(theta_lead),
            )
            t_star = max(0.05, min(1.80, _world_dist(p_lead, (tx, ty)) / v_tac + lat))
        grab_wp = (int(round(p_lead[0])), int(round(p_lead[1])))
    else:
        theta_lead = theta_g
        p_lead = (gx, gy)
        grab_wp = (int(round(gx)), int(round(gy)))

    # Precompute obstacle elliptical polar coordinates
    obs_polar: List[Tuple[float, float]] = []
    for ox, oy in (obstacles_xy or []):
        ox_n = (float(ox) - cx) / rx
        oy_n = (float(oy) - cy) / ry
        obs_polar.append((math.hypot(ox_n, oy_n), math.atan2(oy_n, ox_n)))

    # 2) 7-Sample Dynamic Swept-Time Perspective-Corrected Obstacle Clearance
    _samples_u = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00)

    def _min_swept_clearance(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        travel_t: float,
    ) -> float:
        if not obs_polar:
            return 1e9
        min_d = 1e9
        for u in _samples_u:
            px = p0[0] + u * (p1[0] - p0[0])
            py = p0[1] + u * (p1[1] - p0[1])
            dt = u * travel_t
            for rho_j, theta_j in obs_polar:
                ang_u = theta_j + w * dt
                ox_u = cx + rho_j * rx * math.cos(ang_u)
                oy_u = cy + rho_j * ry * math.sin(ang_u)
                d = _world_dist((px, py), (ox_u, oy_u))
                if d < min_d:
                    min_d = d
        return min_d

    # 3) Clear-to-Grab check
    ang_diff_lead = _wrap_angle(theta_lead - theta_t)
    min_d = _min_swept_clearance((tx, ty), p_lead, t_star)
    if min_d >= 68.0 * s and (r_norm_t < 0.82 or abs(ang_diff_lead) <= 0.52):
        return "grab", grab_wp

    # 4) Inner-Ring Safe Wait / Orbit (NEVER click outward across the ring of champions!)
    if r_norm_t < 0.82:
        rx_in = 0.42 * rx
        ry_in = 0.42 * ry
        if r_norm_t < 0.15:
            step_ang_in = theta_lead
        else:
            step_ang_in = theta_t + max(-0.55, min(0.55, ang_diff_lead))
        wp_in = (
            int(round(cx + rx_in * math.cos(step_ang_in))),
            int(round(cy + ry_in * math.sin(step_ang_in))),
        )
        return "orbit", wp_in

    # 5) Time-Optimal Outer-Ring Orbit (exact rendezvous T_+ vs T_-, head-on preference + 0.20s hysteresis)
    rx_out = 1.40 * rx
    ry_out = 1.40 * ry
    omega_tac = v_tac / max(1.0, rx_out)

    delta_pos = (theta_g - theta_t) % (2.0 * math.pi)
    delta_neg = (theta_t - theta_g) % (2.0 * math.pi)
    rate_pos = omega_tac - w
    rate_neg = omega_tac + w
    t_pos = (delta_pos / rate_pos) if rate_pos > 1e-6 else float("inf")
    t_neg = (delta_neg / rate_neg) if rate_neg > 1e-6 else float("inf")

    if prev_orbit_dir > 0:
        orbit_dir = 1 if t_pos <= t_neg + 0.20 else -1
    elif prev_orbit_dir < 0:
        orbit_dir = -1 if t_neg <= t_pos + 0.20 else 1
    else:
        if abs(t_pos - t_neg) <= 1e-6:
            orbit_dir = 1 if w <= 0.0 else -1
        else:
            orbit_dir = 1 if t_pos < t_neg else -1

    step_ang_out = theta_t + orbit_dir * 0.45
    wp_out = (cx + rx_out * math.cos(step_ang_out), cy + ry_out * math.sin(step_ang_out))
    t_chord = max(0.05, min(1.50, _world_dist((tx, ty), wp_out) / v_tac + lat))
    chord_clear = _min_swept_clearance((tx, ty), wp_out, t_chord)

    if chord_clear < 62.0 * s:
        if r_norm_t < 1.24:
            # Step radially outward first before orbiting so chord never clips champion ring
            wp_rad = (cx + rx_out * math.cos(theta_t), cy + ry_out * math.sin(theta_t))
            return "orbit", (int(round(wp_rad[0])), int(round(wp_rad[1])))
        # Already on outer ring: try shorter step at wider radius vs radial escape, choose safer
        wp_wide = (
            cx + 1.46 * rx * math.cos(theta_t + orbit_dir * 0.28),
            cy + 1.46 * ry * math.sin(theta_t + orbit_dir * 0.28),
        )
        t_wide = max(0.05, min(1.50, _world_dist((tx, ty), wp_wide) / v_tac + lat))
        if _min_swept_clearance((tx, ty), wp_wide, t_wide) >= chord_clear:
            wp_out = wp_wide

    return "orbit", (int(round(wp_out[0])), int(round(wp_out[1])))
