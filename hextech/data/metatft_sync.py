"""Live MetaTFT Set 19 data sync, lookups, comps, comp_details, Team Planner codes, and icon cache."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests
from requests.adapters import HTTPAdapter

from ..config import CACHE_DIR, ICONS_AUGMENT_DIR, ICONS_CHAMP_DIR, ICONS_ITEM_DIR, ensure_dirs
from .augment_data import AugmentCatalog, AugmentInfo, CompAugmentRec, META_TIER_RANK
from .game_constants import (
    BASE_COMPONENTS_VI,
    POOL_SIZES,
    classify_champion_role,
    classify_positioning_archetype,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from .tier_s_plans import TIER_S_BLUEPRINTS, TIER_S_CLUSTER_ORDER, get_tier_s_blueprint

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) HextechTFT/2.1.7"}
METATFT_COMPS_URL = "https://api-hc.metatft.com/tft-comps-api/comps_data"
METATFT_COMP_DETAILS_URL = "https://api-hc.metatft.com/tft-comps-api/comp_details"
METATFT_LOOKUP_URL = "https://data.metatft.com/lookups/TFTSet{season}_latest_{locale}.json"
METATFT_AUGMENT_TIERS_URL = "https://api-hc.metatft.com/tft-stat-api/augments_tiers"
METATFT_COMP_AUGMENTS_URL = "https://api-hc.metatft.com/tft-comps-api/comp_augment_tiers"
CDN_CHAMP_URL = "https://cdn.metatft.com/file/metatft/champions/{asset}.png"
CDN_ITEM_URL = "https://cdn.metatft.com/file/metatft/items/{asset}.png"

_STAGE_ORDER_MAP: Dict[str, str] = {"0": "2-1", "1": "3-2", "2": "4-2"}


def _merge_comp_augment_tier(target: Dict[str, str], api_name: str, tier: str) -> None:
    """Insert or upgrade a comp augment recommendation keeping strictly better tier (S > A > B > C > D)."""
    aid = (api_name or "").strip()
    t = (tier or "").strip().upper()
    if not aid or t not in META_TIER_RANK:
        return
    prev = target.get(aid)
    if prev is None or META_TIER_RANK[t] < META_TIER_RANK.get(prev, 99):
        target[aid] = t


@dataclass
class ChampionInfo:
    key: str
    api_name: str
    asset_name: str
    name: str
    en_name: str
    cost: int
    pool_size: int
    traits: List[str] = field(default_factory=list)
    trait_api_names: List[str] = field(default_factory=list)
    role: str = "ad"
    attack_range: int = 1
    planner_code: str = ""
    icon_path: Optional[Path] = None
    raw_role: str = ""
    pos_archetype: str = ""
    unlock_rule: str = ""


@dataclass
class MetaComp:
    title: str
    champs: List[str]
    play_style: str = "Fast 8"
    avg_place: str = "#4.20"
    avg_num: float = 4.20
    count: int = 0
    is_trending: bool = False
    pick_change: float = 0.0
    items: Dict[str, List[str]] = field(default_factory=dict)
    cluster_id: str = ""
    cluster_key: str = ""
    tft_set: str = "TFTSet19"
    source: str = "metatft"  # 'metatft' | 'riot_ingame' | 'yaml' | 'code'
    stars: List[str] = field(default_factory=list)
    traits: List[str] = field(default_factory=list)
    early_options: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    positioning: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    positioning_weights: Dict[str, Dict[Tuple[int, int], int]] = field(default_factory=dict)
    pro_positioning: Dict[Tuple[int, int], str] = field(default_factory=dict)
    comp_augments: Dict[str, str] = field(default_factory=dict)
    comp_augment_distance: float = 1.0
    recommended_augments: List[CompAugmentRec] = field(default_factory=list)
    comp_augment_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    level_timings: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    reroll_curve: Dict[int, float] = field(default_factory=dict)
    cap_options: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    pro_variations: List[Dict[str, Any]] = field(default_factory=list)
    pro_notes: List[str] = field(default_factory=list)
    unit_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    alt_builds: Dict[str, List[List[str]]] = field(default_factory=dict)
    is_tier_s_pinned: bool = False
    tier_s_rank: int = 0
    top4_pct: float = 0.0
    win_pct: float = 0.0

    @property
    def tier(self) -> str:
        if self.is_tier_s_pinned or self.avg_num <= 4.21:
            return "S"
        if self.avg_num <= 4.35:
            return "A"
        if self.avg_num <= 4.55:
            return "B"
        return "C"


def cell_id_to_row_col(cell_id: str) -> Optional[Tuple[int, int]]:
    """Convert MetaTFT cell_1..cell_28 to board (row, col).

    Verified convention:
        cell_1..cell_7   -> row=3 (backline), col=0..6
        cell_8..cell_14  -> row=2,            col=0..6
        cell_15..cell_21 -> row=1,            col=0..6
        cell_22..cell_28 -> row=0 (front),    col=0..6
    """
    m = re.match(r"cell_(\d+)", str(cell_id))
    if not m:
        return None
    idx = int(m.group(1))
    if not (1 <= idx <= 28):
        return None
    zero = idx - 1
    row = 3 - (zero // 7)
    col = zero % 7
    return (row, col)


def _unit_api_season_rank(unit_api: str, season: str = "19") -> int:
    """Rank a MetaTFT unit apiName against target season: 2=target season, 1=untagged, 0=legacy/other season."""
    s = str(unit_api or "").strip()
    if not s:
        return 0
    target = str(season or "19").strip()
    m = (
        re.match(r"^(?:DA_|TFT)(\d+)_", s, flags=re.I)
        or re.search(r"(?:^|[A-Za-z_])(\d{2})(?:_[A-Za-z0-9_]+)?$", s)
    )
    if not m:
        return 1
    return 2 if m.group(1) == target else 0


def _is_legacy_set18_api(unit_api: str, season: str = "19") -> bool:
    """Return True when target season is 19 and unit_api explicitly belongs to legacy Set 18 (e.g. Draven18, DA_18_Leona)."""
    if str(season or "19").strip() != "19":
        return False
    s = str(unit_api or "").strip()
    if not s:
        return False
    m = (
        re.match(r"^(?:DA_|TFT)(\d+)_", s, flags=re.I)
        or re.search(r"(?:^|[A-Za-z_])(\d{2})(?:_[A-Za-z0-9_]+)?$", s)
    )
    return bool(m and m.group(1) == "18")


def parse_metatft_positioning_weights(
    positioning_raw: Dict[str, Any],
    season: str = "19",
) -> Dict[str, Dict[Tuple[int, int], int]]:
    """Parse MetaTFT comp_details['positioning'] into {champ_key: {(r, c): total_count}}.

    - Filters out legacy Set 18 unit positioning (DA_18_* or *18 such as Draven18, Leona18,
      Lillia18, Kayle18, Yorick18, Yunara18) when Set 19 is active so legacy coordinates never
      clobber Set 19 champions.
    - Rejects any legacy-season entry whenever a target-season entry exists for the same champ.
    - Aggregates counts across same-set variants (e.g. Seraphine19_*, Sona19_*).
    """
    units_map = positioning_raw.get("units", {}) if isinstance(positioning_raw, dict) else {}
    grouped: Dict[str, List[Tuple[int, str, Dict[str, Any]]]] = {}
    has_target_season = False
    for unit_api, udata in units_map.items():
        if not isinstance(udata, dict):
            continue
        if _is_legacy_set18_api(unit_api, season=season):
            continue
        ck = normalize_champ_key(unit_api)
        if not ck:
            continue
        rank = _unit_api_season_rank(unit_api, season=season)
        if rank == 2:
            has_target_season = True
        grouped.setdefault(ck, []).append((rank, str(unit_api), udata))

    weights: Dict[str, Dict[Tuple[int, int], int]] = {}
    for ck, entries in grouped.items():
        max_rank = max(r for r, _, _ in entries)
        agg: Dict[Tuple[int, int], int] = {}
        for rank, _, udata in entries:
            # Drop legacy season (rank 0) whenever target season is present or any current/untagged entry exists
            if rank == 0 and (max_rank >= 1 or has_target_season):
                continue
            if max_rank == 2 and rank < 2:
                continue
            for entry in udata.get("positions") or []:
                if not isinstance(entry, dict):
                    continue
                rc = cell_id_to_row_col(entry.get("cell", ""))
                if rc is None:
                    continue
                raw_cnt = entry.get("count")
                cnt = int(raw_cnt) if raw_cnt is not None else 1
                if cnt <= 0:
                    continue
                agg[rc] = agg.get(rc, 0) + cnt
        if agg:
            weights[ck] = agg
    return weights


def parse_metatft_positioning(
    positioning_raw: Dict[str, Any],
    season: str = "19",
) -> Dict[str, List[Tuple[int, int]]]:
    """Parse MetaTFT comp_details['positioning'] into {champ_key: [(r, c), ...]} sorted by aggregated count."""
    weights = parse_metatft_positioning_weights(positioning_raw, season=season)
    return {
        ck: sorted(w_map.keys(), key=lambda rc: (-w_map[rc], rc))
        for ck, w_map in weights.items()
    }


def parse_pro_comp_positioning(pro_comps: Any, season: str = "19") -> Dict[Tuple[int, int], str]:
    """Parse MetaTFT proComps[0].content[.content].unit_positions (flat 0..27 -> (idx // 7, idx % 7))."""
    if not isinstance(pro_comps, list):
        return {}
    for pc in pro_comps:
        if not isinstance(pc, dict):
            continue
        outer = pc.get("content") if isinstance(pc.get("content"), dict) else pc
        inner = outer.get("content") if isinstance(outer.get("content"), dict) else outer
        unit_positions: Any = None
        if isinstance(inner, dict) and isinstance(inner.get("unit_positions"), dict):
            unit_positions = inner.get("unit_positions")
        elif isinstance(outer, dict) and isinstance(outer.get("unit_positions"), dict):
            unit_positions = outer.get("unit_positions")
        if not isinstance(unit_positions, dict) or not unit_positions:
            continue

        out: Dict[Tuple[int, int], str] = {}
        for idx_k, val in unit_positions.items():
            try:
                idx = int(idx_k)
            except (TypeError, ValueError):
                continue
            if not (0 <= idx <= 27):
                continue
            if isinstance(val, dict):
                vtype = str(val.get("type") or "").strip().lower()
                if vtype and vtype != "unit":
                    continue
                raw_api = str(val.get("apiName") or val.get("character_id") or val.get("unit") or "").strip()
            else:
                raw_api = str(val or "").strip()
            if _is_legacy_set18_api(raw_api, season=season):
                continue
            ck = normalize_champ_key(raw_api)
            if ck:
                out[(idx // 7, idx % 7)] = ck
        if out:
            return out
    return {}


def assign_unique_board_slots(
    pos_map: Dict[str, List[Tuple[int, int]]],
    champs: List[str],
    mirror_side: bool = False,
    frontline_keys: Optional[Set[str]] = None,
    db: Optional["MetaTFTDatabase"] = None,
) -> Dict[Tuple[int, int], str]:
    """Assign non-overlapping legal hex cells for a comp's champions (priority-ordered + role-range row bounds)."""
    used: Set[Tuple[int, int]] = set()
    assigned: Dict[Tuple[int, int], str] = {}
    norm_frontline: Optional[Set[str]] = None
    if frontline_keys is not None:
        norm_frontline = set(frontline_keys) | {normalize_champ_key(k) for k in frontline_keys}
    champ_map = getattr(db, "champions", None) if db is not None else None

    if champ_map:
        def _priority_key(item: Tuple[int, str]) -> Tuple[int, int, int]:
            idx, raw_ck = item
            ck_n = normalize_champ_key(raw_ck)
            ch = champ_map.get(ck_n)
            if ch is None:
                return (0, 0, -idx)
            is_explicit_ranged = (
                norm_frontline is not None
                and raw_ck not in norm_frontline
                and ck_n not in norm_frontline
            )
            arch = getattr(ch, "pos_archetype", "") or ""
            if is_explicit_ranged or arch == "backline_carry" or ch.role in ("ad", "ap"):
                tier = 3
            elif ch.role == "tank":
                tier = 2
            else:
                tier = 1
            return (tier, int(ch.cost), -idx)

        ordered = [ck for _, ck in sorted(enumerate(champs), key=_priority_key, reverse=True)]
    else:
        ordered = list(champs)

    front_cols = (3, 2, 4, 1, 5, 0, 6)
    back_cols = (6, 0, 5, 1, 4, 2, 3) if mirror_side else (0, 6, 1, 5, 2, 4, 3)

    for raw_ck in ordered:
        ck = normalize_champ_key(raw_ck) or raw_ck
        ch = champ_map.get(ck) if champ_map else None
        atk_range = int(ch.attack_range) if ch is not None else 0

        if norm_frontline is not None:
            is_melee_or_tank = (raw_ck in norm_frontline) or (ck in norm_frontline)
            is_ranged = not is_melee_or_tank
        elif ch is not None:
            is_melee_or_tank = atk_range <= 2 or ch.role in ("tank", "bruiser")
            is_ranged = atk_range >= 3 and ch.role not in ("tank", "bruiser")
        else:
            is_melee_or_tank = False
            is_ranged = False

        def _row_legal(r: int) -> bool:
            if is_melee_or_tank:
                return r != 3
            if is_ranged:
                return r != 0
            return True

        candidates = pos_map.get(ck) or pos_map.get(raw_ck) or []
        chosen: Optional[Tuple[int, int]] = None
        for r, c in candidates:
            if not _row_legal(r):
                continue
            mc = (6 - c) if mirror_side else c
            if (r, mc) not in used:
                chosen = (r, mc)
                break

        if chosen is None:
            if is_melee_or_tank:
                fallback_rows: Tuple[int, ...] = (0, 1, 2)
                fallback_cols = front_cols
            elif is_ranged:
                fallback_rows = (3, 2, 1)
                fallback_cols = back_cols
            else:
                prefers_back = bool(candidates and candidates[0][0] >= 2)
                fallback_rows = (3, 2, 1, 0) if prefers_back else (0, 1, 2, 3)
                fallback_cols = back_cols if prefers_back else front_cols

            for r in fallback_rows:
                for c in fallback_cols:
                    if (r, c) not in used:
                        chosen = (r, c)
                        break
                if chosen is not None:
                    break

            # Degenerate >21-unit overflow safety only
            if chosen is None:
                for r in range(4):
                    for c in range(7):
                        if (r, c) not in used:
                            chosen = (r, c)
                            break
                    if chosen is not None:
                        break

        if chosen is not None:
            used.add(chosen)
            assigned[chosen] = ck
    return assigned


def _clean_desc(desc: str) -> str:
    if not desc:
        return ""
    s = re.sub(r"<[^>]+>", "", desc)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_unlock_rule(raw_unlock: Any) -> str:
    """Extract a clean human-readable unlock rule string from MetaTFT lookup unit['unlock']."""
    if not raw_unlock:
        return ""
    if isinstance(raw_unlock, str):
        return _clean_desc(raw_unlock)
    if not isinstance(raw_unlock, dict):
        return ""
    text = _clean_desc(str(raw_unlock.get("manual_conditions") or ""))
    if not text:
        parts: List[str] = []
        for cond in raw_unlock.get("conditions") or []:
            if not isinstance(cond, dict):
                continue
            ct = _clean_desc(str(cond.get("text") or cond.get("description") or cond.get("en_description") or ""))
            if ct and ct not in parts:
                parts.append(ct)
        text = " / ".join(parts)
    lvl_req = raw_unlock.get("levelRequired")
    if lvl_req is not None:
        try:
            lvl_i = int(lvl_req)
            if lvl_i > 1 and text:
                low = text.lower()
                if f"lv{lvl_i}" not in low and f"level {lvl_i}" not in low and f"cấp {lvl_i}" not in low:
                    text = f"[Lv{lvl_i}+] {text}"
            elif lvl_i > 1:
                text = f"Lv{lvl_i}+"
        except (TypeError, ValueError):
            pass
    return text


def _normalize_levelling_style(raw_levelling: Any) -> str:
    """Map authoritative MetaTFT entry['levelling'] to canonical play_style (returns '' if missing/unknown)."""
    s = str(raw_levelling or "").strip()
    if not s:
        return ""
    low = re.sub(r"\s+", " ", s).lower()
    if low in ("standard", "fast 8", "fast8"):
        return "Fast 8"
    if low in ("fast 9", "fast9"):
        return "Fast 9"
    if low in ("lvl 5", "lvl5", "level 5"):
        return "lvl 5"
    if low in ("lvl 6", "lvl6", "level 6"):
        return "lvl 6"
    if low in ("lvl 7", "lvl7", "level 7"):
        return "lvl 7"
    return ""


def parse_level_timings(levels_raw: Any) -> Dict[int, Tuple[int, int]]:
    """Parse MetaTFT comp_details['levels'] into {level: (stage, round)}."""
    out: Dict[int, Tuple[int, int]] = {}
    if isinstance(levels_raw, list):
        entries = levels_raw
    elif isinstance(levels_raw, dict):
        entries = [
            {"level": k, **(v if isinstance(v, dict) else {})}
            for k, v in levels_raw.items()
        ]
    else:
        return out
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_lvl = entry.get("level")
        raw_st = entry.get("stage")
        raw_rd = entry.get("round")
        if raw_lvl is None or raw_st in (None, "") or raw_rd in (None, ""):
            continue
        try:
            lvl = int(raw_lvl)
            st = int(raw_st)
            rd = int(raw_rd)
        except (TypeError, ValueError):
            continue
        if 2 <= lvl <= 10 and st >= 1 and rd >= 1:
            out[lvl] = (st, rd)
    return out


def parse_reroll_curve(rerolls_raw: Any) -> Dict[int, float]:
    """Parse MetaTFT comp_details['rerolls'] into {level: rerolls_per_match}."""
    out: Dict[int, float] = {}
    if not isinstance(rerolls_raw, dict):
        return out
    for lvl_k, val in rerolls_raw.items():
        try:
            lvl = int(str(lvl_k).strip())
        except (TypeError, ValueError):
            continue
        if not (1 <= lvl <= 10) or not isinstance(val, dict):
            continue
        try:
            rerolls = float(val.get("rerolls") or 0.0)
            matches = float(val.get("matches") or 0.0)
        except (TypeError, ValueError):
            continue
        if matches <= 0.0:
            continue
        rpm = max(0.0, rerolls / matches)
        out[lvl] = round(rpm, 2)
    return out


def parse_cap_options(options_raw: Any) -> Dict[int, List[Dict[str, Any]]]:
    """Parse MetaTFT comp_details['options']['7'..'10'] into top 5 distinct cap boards per level."""
    out: Dict[int, List[Dict[str, Any]]] = {}
    if not isinstance(options_raw, dict):
        return out
    for lvl in (7, 8, 9, 10):
        raw_list = options_raw.get(str(lvl)) or options_raw.get(lvl) or []
        if not isinstance(raw_list, list) or not raw_list:
            continue
        ranked = sorted(
            [o for o in raw_list if isinstance(o, dict)],
            key=lambda o: (
                -float(o.get("score") or 0.0),
                float(o.get("avg") or 5.0),
                -int(o.get("count") or 0),
            ),
        )
        seen: Set[Tuple[str, ...]] = set()
        boards: List[Dict[str, Any]] = []
        for o in ranked:
            raw_units = str(o.get("units_list") or o.get("unit_list") or "")
            champs: List[str] = []
            for part in raw_units.split("&"):
                ck = normalize_champ_key(part.strip())
                if ck and ck not in champs:
                    champs.append(ck)
            if not champs:
                continue
            sig = tuple(sorted(champs))
            if sig in seen:
                continue
            seen.add(sig)
            boards.append({
                "champs": champs,
                "avg": float(o.get("avg") or 4.5),
                "count": int(o.get("count") or 0),
            })
            if len(boards) >= 5:
                break
        if boards:
            out[lvl] = boards
    return out


def _parse_variation_board(
    raw_unit_positions: Any,
    title: str,
    explicit_level: Any = None,
    season: str = "19",
) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_unit_positions, dict) or not raw_unit_positions:
        return None
    unit_positions: Dict[Tuple[int, int], str] = {}
    unit_items: Dict[str, List[str]] = {}
    unit_tiers: Dict[str, int] = {}

    for idx_k, val in raw_unit_positions.items():
        try:
            idx = int(idx_k)
        except (TypeError, ValueError):
            continue
        if not (0 <= idx <= 27):
            continue
        if isinstance(val, dict):
            vtype = str(val.get("type") or "").strip().lower()
            if vtype and vtype != "unit":
                continue
            raw_api = str(val.get("apiName") or val.get("character_id") or val.get("unit") or "").strip()
            if _is_legacy_set18_api(raw_api, season=season):
                continue
            ck = normalize_champ_key(raw_api)
            if not ck:
                continue
            unit_positions[(idx // 7, idx % 7)] = ck
            raw_items = val.get("items") or []
            if isinstance(raw_items, list) and raw_items:
                parsed_items: List[str] = []
                for it in raw_items:
                    if isinstance(it, dict):
                        it_raw = str(it.get("apiName") or it.get("id") or it.get("name") or "").strip()
                    else:
                        it_raw = str(it or "").strip()
                    ik = normalize_item_key(it_raw)
                    if ik:
                        parsed_items.append(ik)
                if parsed_items:
                    unit_items[ck] = parsed_items[:3]
            if val.get("tier") is not None:
                try:
                    t_val = int(val["tier"])
                    if t_val >= 1:
                        unit_tiers[ck] = max(unit_tiers.get(ck, 0), t_val)
                except (TypeError, ValueError):
                    pass
        else:
            raw_api = str(val or "").strip()
            if _is_legacy_set18_api(raw_api, season=season):
                continue
            ck = normalize_champ_key(raw_api)
            if ck:
                unit_positions[(idx // 7, idx % 7)] = ck

    if not unit_positions:
        return None

    level: Optional[int] = None
    if explicit_level is not None:
        try:
            level = int(explicit_level)
        except (TypeError, ValueError):
            level = None
    if level is None and title:
        m = re.search(r"\b(?:lvl|level|lv)\.?\s*(\d{1,2})\b", title, flags=re.I)
        if m:
            level = int(m.group(1))
    if level is None or level <= 0:
        level = len(unit_positions)

    return {
        "title": title.strip() if title else f"Lvl {level}",
        "level": level,
        "unit_positions": unit_positions,
        "unit_items": unit_items,
        "unit_tiers": unit_tiers,
    }


def parse_pro_comp_variations_and_notes(
    pro_comps: Any,
    season: str = "19",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse MetaTFT proComps variations (boards with positions/items/tiers) and deduplicated pro notes."""
    variations: List[Dict[str, Any]] = []
    notes: List[str] = []
    if not isinstance(pro_comps, list):
        return variations, notes

    seen_vars: Set[Tuple[str, int, Tuple[Tuple[Tuple[int, int], str], ...]]] = set()
    seen_notes: Set[str] = set()

    def _add_notes(raw_notes: Any) -> None:
        if not raw_notes:
            return
        chunks = raw_notes if isinstance(raw_notes, list) else [raw_notes]
        for chunk in chunks:
            if not isinstance(chunk, str):
                continue
            for line in chunk.splitlines():
                cleaned = re.sub(r"^[\s\-•*]+", "", line).strip()
                if cleaned and cleaned not in seen_notes:
                    seen_notes.add(cleaned)
                    notes.append(cleaned)

    def _add_variation(vdict: Optional[Dict[str, Any]]) -> None:
        if not vdict:
            return
        sig = (
            vdict["title"],
            int(vdict["level"]),
            tuple(sorted(vdict["unit_positions"].items())),
        )
        if sig in seen_vars:
            return
        seen_vars.add(sig)
        variations.append(vdict)

    for pc in pro_comps:
        if not isinstance(pc, dict):
            continue
        outer = pc.get("content") if isinstance(pc.get("content"), dict) else pc
        inner = outer.get("content") if isinstance(outer.get("content"), dict) else outer
        if not isinstance(inner, dict):
            continue
        _add_notes(outer.get("notes"))
        _add_notes(inner.get("notes"))

        default_title = str(inner.get("default_variation_name") or "").strip()
        if isinstance(inner.get("unit_positions"), dict):
            _add_variation(
                _parse_variation_board(
                    inner.get("unit_positions"),
                    title=default_title,
                    explicit_level=inner.get("level"),
                    season=season,
                )
            )

        for var in inner.get("variations") or []:
            if not isinstance(var, dict):
                continue
            _add_notes(var.get("notes"))
            vtype = str(var.get("type") or "").strip().lower()
            if vtype == "tierlist":
                continue
            v_up = var.get("unit_positions")
            if not isinstance(v_up, dict) or not v_up:
                continue
            _add_variation(
                _parse_variation_board(
                    v_up,
                    title=str(var.get("title") or "").strip(),
                    explicit_level=var.get("level"),
                    season=season,
                )
            )

    return variations, notes


def parse_unit_stats(unit_stats_raw: Any, season: str = "19") -> Dict[str, Dict[str, float]]:
    """Parse MetaTFT comp_details['unit_stats'] into {champ_key: {'star3_rate', 'star2_rate', 'item3_rate'}}."""
    out: Dict[str, Dict[str, float]] = {}
    best_counts: Dict[str, int] = {}
    if isinstance(unit_stats_raw, list):
        entries = unit_stats_raw
    elif isinstance(unit_stats_raw, dict):
        entries = [
            {"unit": k, **(v if isinstance(v, dict) else {})}
            for k, v in unit_stats_raw.items()
        ]
    else:
        return out

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_unit = str(entry.get("unit") or entry.get("apiName") or "").strip()
        if not raw_unit or _is_legacy_set18_api(raw_unit, season=season):
            continue
        ck = normalize_champ_key(raw_unit)
        if not ck:
            continue
        cnt = int(entry.get("count") or 0)
        if ck in best_counts and cnt <= best_counts[ck]:
            continue

        star3_rate = 0.0
        star2_rate = 0.0
        for t_row in entry.get("tiers") or []:
            if not isinstance(t_row, dict):
                continue
            try:
                tier_num = int(t_row.get("tier") or 0)
                pcnt = float(t_row.get("pcnt") or 0.0)
            except (TypeError, ValueError):
                continue
            if tier_num >= 3:
                star3_rate += pcnt
            elif tier_num == 2:
                star2_rate += pcnt

        item3_rate = 0.0
        for i_row in entry.get("num_items") or []:
            if not isinstance(i_row, dict):
                continue
            try:
                n_items = int(i_row.get("num_items") or 0)
                pcnt = float(i_row.get("pcnt") or 0.0)
            except (TypeError, ValueError):
                continue
            if n_items >= 3:
                item3_rate += pcnt

        best_counts[ck] = cnt
        out[ck] = {
            "star3_rate": round(min(1.0, max(0.0, star3_rate)), 5),
            "star2_rate": round(min(1.0, max(0.0, star2_rate)), 5),
            "item3_rate": round(min(1.0, max(0.0, item3_rate)), 5),
        }
    return out


def parse_alt_builds(builds_raw: Any, season: str = "19") -> Dict[str, List[List[str]]]:
    """Parse MetaTFT comp_details['builds'] into top 3 three-item builds per champion."""
    grouped: Dict[str, List[Tuple[float, int, float, List[str]]]] = {}
    if not isinstance(builds_raw, list):
        return {}
    for b in builds_raw:
        if not isinstance(b, dict):
            continue
        raw_unit = str(b.get("unit") or "").strip()
        if not raw_unit or _is_legacy_set18_api(raw_unit, season=season):
            continue
        uk = normalize_champ_key(raw_unit)
        if not uk:
            continue
        bnames = [normalize_item_key(x) for x in (b.get("buildName") or []) if x]
        bnames = [x for x in bnames if x]
        if len(bnames) != 3:
            continue
        score_raw = b.get("adjusted_score")
        if score_raw is None:
            score_raw = b.get("score")
        score = float(score_raw or 0.0)
        cnt = int(b.get("count") or 0)
        avg = float(b.get("avg") or 5.0)
        grouped.setdefault(uk, []).append((score, cnt, avg, bnames))

    out: Dict[str, List[List[str]]] = {}
    for uk, rows in grouped.items():
        rows.sort(key=lambda r: (-r[0], -r[1], r[2]))
        seen: Set[Tuple[str, ...]] = set()
        top_builds: List[List[str]] = []
        for _, _, _, bnames in rows:
            sig = tuple(sorted(bnames))
            if sig in seen:
                continue
            seen.add(sig)
            top_builds.append(bnames)
            if len(top_builds) >= 3:
                break
        if top_builds:
            out[uk] = top_builds
    return out


class MetaTFTDatabase:
    """Manages Set 19 champions, traits, items, augments, meta comps, and icon cache."""

    def __init__(self, season: str = "19", lang: str = "vi") -> None:
        ensure_dirs()
        self.season = season
        self.lang = lang
        self.champions: Dict[str, ChampionInfo] = {}
        self.code_to_champ: Dict[str, str] = {}
        self.traits_map: Dict[str, str] = {}  # apiName -> display name
        self.trait_breakpoints: Dict[str, List[int]] = {}  # trait name / apiName -> sorted [minUnits >= 1]
        self.all_traits_vi: List[str] = []
        self.items_map: Dict[str, Dict[str, Any]] = {}
        self.augment_catalog: AugmentCatalog = AugmentCatalog()
        self.augments: List[AugmentInfo] = []
        self.comps: List[MetaComp] = []
        self.cluster_id: str = ""
        self.tft_set: str = f"TFTSet{season}"
        self._comp_details_cache: Dict[str, Dict[str, Any]] = {}
        self._session = requests.Session()
        self._session.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
        self._session.mount("http://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
        self._session.headers.update(HEADERS)

    # ---- Cache paths ----
    def _lookup_cache_path(self) -> Path:
        locale = "vi_vn" if self.lang == "vi" else "en_us"
        return CACHE_DIR / f"lookup_s{self.season}_{locale}.json"

    def _comps_cache_path(self) -> Path:
        return CACHE_DIR / f"comps_s{self.season}.json"

    def _augment_tiers_cache_path(self) -> Path:
        return CACHE_DIR / f"augment_tiers_s{self.season}.json"

    def _comp_augments_cache_path(self) -> Path:
        return CACHE_DIR / f"comp_augments_s{self.season}_{self.cluster_id}.json"

    # ---- Load / Sync ----
    def load_or_sync(self, force_online: bool = False) -> Tuple[bool, str]:
        """Load local cache or fetch fresh MetaTFT lookups, comps, and augment tiers."""
        lookup_ok = self._load_lookups(force_online=force_online)
        comps_ok = self._load_comps(force_online=force_online)
        if lookup_ok:
            self._load_augment_tiers(force_online=force_online)
        if comps_ok:
            self._load_comp_augment_tiers(force_online=force_online)
        if lookup_ok and comps_ok:
            return True, f"Mùa {self.season}: {len(self.champions)} tướng, {len(self.comps)} đội hình MetaTFT, {len(self.augments)} lõi."
        if lookup_ok:
            return True, f"Đã nạp {len(self.champions)} tướng (chưa đồng bộ được danh sách MetaTFT)."
        return False, "Không thể tải dữ liệu MetaTFT — kiểm tra kết nối mạng."

    def _load_lookups(self, force_online: bool = False) -> bool:
        cache_p = self._lookup_cache_path()
        raw: Optional[Dict[str, Any]] = None
        if not force_online and cache_p.exists():
            try:
                age_s = time.time() - cache_p.stat().st_mtime
                if age_s < 3600 * 24:
                    raw = json.loads(cache_p.read_text(encoding="utf-8"))
            except Exception:
                raw = None

        if raw is None:
            locale = "vi_vn" if self.lang == "vi" else "en_us"
            url = METATFT_LOOKUP_URL.format(season=self.season, locale=locale)
            try:
                r = self._session.get(url, timeout=15)
                r.raise_for_status()
                raw = r.json()
                cache_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            except Exception:
                if cache_p.exists():
                    try:
                        raw = json.loads(cache_p.read_text(encoding="utf-8"))
                    except Exception:
                        return False
                else:
                    return False

        self._parse_lookups(raw)
        return len(self.champions) > 0

    def _parse_lookups(self, raw: Dict[str, Any]) -> None:
        new_champs: Dict[str, ChampionInfo] = {}
        new_code_to_champ: Dict[str, str] = {}
        new_traits_map: Dict[str, str] = {}
        new_trait_breakpoints: Dict[str, List[int]] = {}
        new_items_map: Dict[str, Dict[str, Any]] = {}

        # Traits
        trait_names_set: set[str] = set()
        trait_disp_to_api: Dict[str, str] = {}
        for t in raw.get("traits", []):
            api = t.get("apiName", "")
            name = t.get("name", api)
            en_name = t.get("en_name", "")
            if api:
                new_traits_map[api] = name
                # Also index without trailing season digits
                short_api = re.sub(r"\d+$", "", api)
                new_traits_map.setdefault(short_api, name)
                if name:
                    trait_disp_to_api.setdefault(strip_accents(str(name)).lower().strip(), api)
                if en_name:
                    trait_disp_to_api.setdefault(strip_accents(str(en_name)).lower().strip(), api)
            if name:
                trait_names_set.add(name)
            bps = sorted({
                int(eff.get("minUnits") or 0)
                for eff in (t.get("effects") or [])
                if isinstance(eff, dict) and int(eff.get("minUnits") or 0) >= 1
            })
            if bps:
                if name:
                    new_trait_breakpoints[name] = bps
                if en_name:
                    new_trait_breakpoints.setdefault(en_name, bps)
                if api:
                    new_trait_breakpoints.setdefault(api, bps)
                    new_trait_breakpoints.setdefault(re.sub(r"\d+$", "", api), bps)
        new_all_traits_vi = sorted(trait_names_set)

        # Units (keep shop units with cost >= 1; skip non-shop summons/forms like nidaleecougar)
        for u in raw.get("units", []):
            if "shopUnit" in u and u.get("shopUnit") is False:
                continue
            cost = int(u.get("cost") or 0)
            traits = u.get("traits") or []
            if cost < 1 or not traits:
                continue
            api_name = u.get("apiName") or u.get("characterName") or ""
            asset_names = u.get("assetNames") or []
            asset = (asset_names[0] if asset_names else api_name).lower()
            ck = normalize_champ_key(api_name or asset)
            if not ck:
                continue
            code = str(u.get("code") or "").lower().strip()
            raw_trait_apis: List[str] = [str(ta).strip() for ta in (u.get("traitApiNames") or []) if str(ta).strip()]
            if not raw_trait_apis and traits:
                for tr_disp in traits:
                    tr_s = str(tr_disp).strip()
                    if not tr_s:
                        continue
                    mapped_api = (
                        tr_s
                        if tr_s in new_traits_map
                        else trait_disp_to_api.get(strip_accents(tr_s).lower())
                    )
                    if mapped_api and mapped_api not in raw_trait_apis:
                        raw_trait_apis.append(mapped_api)
            unlock_rule = _extract_unlock_rule(u.get("unlock"))
            prev = new_champs.get(ck)
            if prev is not None:
                # Dual-form champions (e.g. DA_AkaliKDA19 + DA_Akali_TrueDamage19 sharing key 'akali'):
                # preserve order-preserving union of traits & trait_api_names instead of discarding first form.
                merged_traits = list(prev.traits)
                for tr in traits:
                    if tr and tr not in merged_traits:
                        merged_traits.append(tr)
                merged_trait_apis = list(prev.trait_api_names)
                for ta in raw_trait_apis:
                    if ta and ta not in merged_trait_apis:
                        merged_trait_apis.append(ta)
                merged_unlock = prev.unlock_rule
                if unlock_rule:
                    if not merged_unlock:
                        merged_unlock = unlock_rule
                    elif unlock_rule not in merged_unlock:
                        merged_unlock = f"{merged_unlock} / {unlock_rule}"
                if not u.get("shopUnit", False):
                    prev.traits = merged_traits
                    prev.trait_api_names = merged_trait_apis
                    prev.unlock_rule = merged_unlock
                    if code:
                        new_code_to_champ[code] = ck
                    continue
                traits = merged_traits
                raw_trait_apis = merged_trait_apis
                unlock_rule = merged_unlock
            stats = u.get("stats") or {}
            atk_range = int(stats.get("range") or 1)
            raw_role = str(u.get("role") or "")
            role = classify_champion_role(raw_role, traits, atk_range)
            pos_archetype = classify_positioning_archetype(raw_role, traits, atk_range, champ_key=ck)
            icon_p = ICONS_CHAMP_DIR / f"{ck}.png"
            info = ChampionInfo(
                key=ck,
                api_name=api_name,
                asset_name=asset,
                name=u.get("name") or u.get("en_name") or ck.title(),
                en_name=u.get("en_name") or u.get("name") or ck.title(),
                cost=cost,
                pool_size=int(u.get("poolCount") or POOL_SIZES.get(cost, 9)),
                traits=list(traits),
                trait_api_names=raw_trait_apis,
                role=role,
                attack_range=atk_range,
                planner_code=code or (prev.planner_code if prev is not None else ""),
                icon_path=icon_p if icon_p.exists() else (prev.icon_path if prev is not None else None),
                raw_role=raw_role,
                pos_archetype=pos_archetype,
                unlock_rule=unlock_rule,
            )
            new_champs[ck] = info
            if code:
                new_code_to_champ[code] = ck

        # Items
        for it in raw.get("items", []):
            api = it.get("apiName", "")
            ik = normalize_item_key(api)
            if not ik:
                continue
            new_items_map[ik] = {
                "apiName": api,
                "key": ik,
                "name": it.get("name") or it.get("en_name") or ik,
                "en_name": it.get("en_name") or it.get("name") or ik,
                "desc": _clean_desc(it.get("desc") or ""),
                "composition": [normalize_item_key(c) for c in (it.get("composition") or []) if normalize_item_key(c)],
                "incompatible_traits": list(it.get("incompatibleTraits") or it.get("incompatible_traits") or []),
                "associated_traits": list(it.get("associatedTraits") or it.get("associated_traits") or []),
                "tags": list(it.get("tags") or []),
                "unique": bool(it.get("unique", False)),
                "asset": api.lower(),
            }

        # Augments (exact rarity, curve-resolved descriptions, hero/semantic flags & O(1) catalog)
        new_catalog = AugmentCatalog.from_lookup(
            raw,
            traits_map=new_traits_map,
            icons_dir=ICONS_AUGMENT_DIR,
        )
        new_augments = list(new_catalog.selectable)

        # Atomic reference swaps so concurrent reader threads never observe cleared/partial state
        self.traits_map = new_traits_map
        self.trait_breakpoints = new_trait_breakpoints
        self.all_traits_vi = new_all_traits_vi
        self.champions = new_champs
        self.code_to_champ = new_code_to_champ
        self.items_map = new_items_map
        self.augment_catalog = new_catalog
        self.augments = new_augments

    def _load_augment_tiers(self, force_online: bool = False) -> bool:
        """Load or sync live MetaTFT global augment tier list (6h disk cache, non-fatal offline fallback)."""
        cache_p = self._augment_tiers_cache_path()
        raw: Optional[Dict[str, Any]] = None
        if not force_online and cache_p.exists():
            age_s = time.time() - cache_p.stat().st_mtime
            if age_s < 3600 * 6:
                try:
                    raw = json.loads(cache_p.read_text(encoding="utf-8"))
                except Exception:
                    raw = None

        if raw is None:
            try:
                r = self._session.get(METATFT_AUGMENT_TIERS_URL, timeout=15)
                r.raise_for_status()
                raw = r.json()
                cache_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            except Exception:
                if cache_p.exists():
                    try:
                        raw = json.loads(cache_p.read_text(encoding="utf-8"))
                    except Exception:
                        return False
                else:
                    return False

        updated = self.augment_catalog.apply_meta_tiers(raw)
        return updated > 0

    def _load_comp_augment_tiers(self, force_online: bool = False) -> bool:
        """Load or sync MetaTFT per-comp augment tier recommendations (6h disk cache, non-fatal offline fallback)."""
        if not self.comps:
            return False
        cache_p = self._comp_augments_cache_path()
        raw: Optional[Dict[str, Any]] = None
        if not force_online and cache_p.exists():
            age_s = time.time() - cache_p.stat().st_mtime
            if age_s < 3600 * 6:
                try:
                    raw = json.loads(cache_p.read_text(encoding="utf-8"))
                except Exception:
                    raw = None

        if raw is None:
            try:
                r = self._session.get(METATFT_COMP_AUGMENTS_URL, timeout=15)
                r.raise_for_status()
                raw = r.json()
                cache_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            except Exception:
                if cache_p.exists():
                    try:
                        raw = json.loads(cache_p.read_text(encoding="utf-8"))
                    except Exception:
                        return False
                else:
                    return False

        results = raw.get("results") if isinstance(raw, dict) else None
        if not isinstance(results, dict):
            return False

        attached = 0
        for comp in self.comps:
            entry = results.get(comp.cluster_key)
            if not isinstance(entry, dict):
                continue
            dist = float(entry.get("distance") if entry.get("distance") is not None else 1.0)
            aug_map: Dict[str, str] = dict(comp.comp_augments)
            for item in entry.get("augments") or []:
                if not isinstance(item, dict):
                    continue
                raw_id = str(item.get("id") or item.get("apiName") or "").strip()
                tier_lbl = str(item.get("tier") or "A").strip().upper()
                if not raw_id:
                    continue
                resolved = self.augment_catalog.resolve(raw_id)
                canon_id = resolved.api_name if resolved else raw_id
                _merge_comp_augment_tier(aug_map, canon_id, tier_lbl)
            comp.comp_augments = aug_map
            comp.comp_augment_distance = dist
            if aug_map:
                attached += 1
        return attached > 0

    def resolve_augment(self, raw: str, stage: str = "", rarity: str = "") -> Optional[AugmentInfo]:
        """Resolve an augment by uid, apiName, legacy TFT*_Augment_* ID, or VI/EN title (stage-aware)."""
        hit = self.augment_catalog.resolve(raw, stage=stage, tier=rarity)
        if hit is not None or not self.augments:
            return hit
        # Stage-aware fallback when self.augments is populated directly without rebuilding self.augment_catalog
        raw_s = (raw or "").strip()
        if not raw_s:
            return None
        raw_low = raw_s.lower()
        st_s = (stage or "").strip()
        rar_low = (rarity or "").strip().lower()
        st_bucket = ""
        m_st = re.match(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$", st_s)
        if m_st:
            s_num = int(m_st.group(1))
            st_bucket = "2-1" if s_num <= 2 else ("3-2" if s_num == 3 else "4-2")
        cands = [
            a for a in self.augments
            if (getattr(a, "uid", "") or "").lower() == raw_low
            or (a.api_name or "").lower() == raw_low
            or (a.name or "").strip().lower() == raw_low
            or (a.en_name or "").strip().lower() == raw_low
        ]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]

        def _cand_key(a: AugmentInfo) -> Tuple[int, int, int]:
            st_score = 0
            if st_s:
                stages = list(getattr(a, "available_stages", None) or getattr(a, "rounds", None) or [])
                if st_s in stages:
                    st_score = 3
                elif st_bucket and st_bucket in stages:
                    st_score = 2
                elif callable(getattr(a, "available_at_stage", None)) and a.available_at_stage(st_s):
                    st_score = 1
                elif stages:
                    st_score = -1
            rar_score = 1 if (rar_low and (a.tier or "").lower() == rar_low) else 0
            elig = 1 if getattr(a, "is_catalog_eligible", True) else 0
            return (elig, rar_score, st_score)

        cands.sort(key=_cand_key, reverse=True)
        return cands[0]

    def get_emblem_incompatible_traits(self, item_key: str) -> Set[str]:
        """Return Riot trait API names incompatible with equipping this item (e.g. Emblem trait)."""
        ik = normalize_item_key(item_key)
        if not ik:
            return set()
        it = self.items_map.get(ik)
        if not it:
            return set()
        incompat = [str(t).strip() for t in (it.get("incompatible_traits") or []) if str(t).strip()]
        if not incompat:
            tags = [str(tag).lower() for tag in (it.get("tags") or [])]
            is_emblem = "emblem" in ik or any("emblem" in tag for tag in tags)
            if is_emblem:
                incompat = [str(t).strip() for t in (it.get("associated_traits") or []) if str(t).strip()]
        return set(incompat)

    def champ_has_incompatible_trait(self, champ_key: str, item_key: str) -> bool:
        """Return True if champion already natively has a trait incompatible with item_key (e.g. same Emblem)."""
        incompat = self.get_emblem_incompatible_traits(item_key)
        if not incompat:
            return False
        ck = normalize_champ_key(champ_key)
        ch = self.champions.get(ck) or self.champions.get(champ_key)
        if ch is None:
            return False

        # 1) Direct case-insensitive Riot trait API name intersection
        incompat_low = {t.lower() for t in incompat}
        champ_apis_low = {str(t).strip().lower() for t in (ch.trait_api_names or []) if str(t).strip()}
        if champ_apis_low & incompat_low:
            return True

        # 2) Localized display-name fallback via traits_map (works even when champion only stores display traits)
        champ_disp_norm = {
            strip_accents(str(t)).lower().strip()
            for t in (ch.traits or [])
            if str(t).strip()
        }
        if not champ_disp_norm:
            return False

        traits_map_ci: Optional[Dict[str, str]] = None
        for t_api in incompat:
            disp = self.traits_map.get(t_api)
            if not disp:
                short_api = re.sub(r"\d+$", "", t_api)
                disp = self.traits_map.get(short_api)
            if not disp:
                if traits_map_ci is None:
                    traits_map_ci = {str(k).lower(): str(v) for k, v in self.traits_map.items()}
                disp = traits_map_ci.get(t_api.lower()) or traits_map_ci.get(re.sub(r"\d+$", "", t_api).lower())
            if disp and strip_accents(str(disp)).lower().strip() in champ_disp_norm:
                return True
            if strip_accents(t_api).lower().strip() in champ_disp_norm:
                return True
        return False

    def get_dynamic_emblem_recipes(self) -> Dict[Tuple[str, str], str]:
        """Extract all 2-component craftable Emblem recipes {(comp_a, comp_b): item_key} from items_map."""
        recipes: Dict[Tuple[str, str], str] = {}
        for ik, it in self.items_map.items():
            comp = [normalize_item_key(c) for c in (it.get("composition") or []) if normalize_item_key(c)]
            if len(comp) != 2 or comp[0] not in BASE_COMPONENTS_VI or comp[1] not in BASE_COMPONENTS_VI:
                continue
            tags = [str(tag).lower() for tag in (it.get("tags") or [])]
            is_emblem = (
                "emblem" in ik
                or any("emblem" in tag for tag in tags)
                or bool(it.get("incompatible_traits"))
                or bool(it.get("associated_traits"))
            )
            if not is_emblem:
                continue
            pair = (comp[0], comp[1]) if comp[0] <= comp[1] else (comp[1], comp[0])
            recipes[pair] = ik
        return recipes

    def _enrich_tier_s_comp(self, comp: MetaComp, bp: Dict[str, Any]) -> None:
        """Apply curated Patch 19.2 Tier S metadata & safe fallbacks onto a MetaComp."""
        comp.is_tier_s_pinned = True
        comp.tier_s_rank = int(bp.get("tier_s_rank") or 0)
        if not comp.top4_pct:
            comp.top4_pct = float(bp.get("top4_pct") or 0.0)
        if not comp.win_pct:
            comp.win_pct = float(bp.get("win_pct") or 0.0)
        if not comp.level_timings and bp.get("level_timings"):
            comp.level_timings = dict(bp["level_timings"])
        if not comp.alt_builds and bp.get("alt_builds"):
            comp.alt_builds = {
                ck: [list(build) for build in builds]
                for ck, builds in bp["alt_builds"].items()
            }
        if not comp.comp_augments and bp.get("fallback_augments"):
            aug_map: Dict[str, str] = {}
            for tier_lbl, aug_ids in bp["fallback_augments"].items():
                for raw_id in aug_ids or []:
                    resolved = self.augment_catalog.resolve(raw_id)
                    canon_id = resolved.api_name if resolved else str(raw_id).strip()
                    _merge_comp_augment_tier(aug_map, canon_id, str(tier_lbl))
            comp.comp_augments = aug_map

    def _synthesize_tier_s_comp(
        self,
        ckey: str,
        bp: Dict[str, Any],
        cluster_id: str = "",
        tft_set: str = "",
    ) -> MetaComp:
        """Synthesize a clean MetaComp from TIER_S_BLUEPRINTS when offline or missing from cache."""
        title = str(bp.get("title_vi") if self.lang == "vi" else bp.get("title_en") or bp.get("title") or f"Comp {ckey}")
        champs = list(bp.get("champs_core") or [])
        avg_num = float(bp.get("web_avg") or 4.15)
        stars: List[str] = []
        for ck in list(bp.get("mandatory_3stars") or []) + list(bp.get("optional_3stars") or []):
            if ck and ck not in stars:
                stars.append(ck)
        # Derive localized traits from loaded champions if available, else curated fallback
        trait_counts: Dict[str, int] = {}
        for ck in champs:
            ch = self.champions.get(ck)
            if ch:
                for tr in ch.traits:
                    trait_counts[tr] = trait_counts.get(tr, 0) + 1
        if trait_counts:
            comp_traits = [t for t, _ in sorted(trait_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
        else:
            comp_traits = list(bp.get("traits_vi") or [])

        early_opts: Dict[str, List[Dict[str, Any]]] = {}
        stage_boards = bp.get("stage_boards") or {}
        for lvl in (4, 5, 6, 7):
            board = stage_boards.get(lvl)
            if board:
                early_opts[str(lvl)] = [{
                    "champs": list(board),
                    "avg": avg_num,
                    "win": float(bp.get("win_pct") or 0.0) / 100.0,
                    "count": 1000,
                }]

        pro_hints: Dict[Tuple[int, int], str] = dict(bp.get("pro_hex_hints") or {})
        pos_fallback: Dict[str, List[Tuple[int, int]]] = {}
        for rc, ck in pro_hints.items():
            pos_fallback.setdefault(ck, []).append(rc)

        comp = MetaComp(
            title=title,
            champs=champs,
            play_style=str(bp.get("play_style") or "lvl 6"),
            avg_place=f"#{avg_num:.2f}",
            avg_num=avg_num,
            count=0,
            is_trending=True,
            pick_change=0.0,
            items={k: list(v) for k, v in (bp.get("bis_items") or {}).items()},
            cluster_id=cluster_id or self.cluster_id or "431",
            cluster_key=str(ckey),
            tft_set=tft_set or self.tft_set or f"TFTSet{self.season}",
            source="metatft",
            stars=stars[:5],
            traits=comp_traits,
            early_options=early_opts,
            positioning=pos_fallback,
            pro_positioning=pro_hints,
        )
        self._enrich_tier_s_comp(comp, bp)
        return comp

    def _load_comps(self, force_online: bool = False) -> bool:
        cache_p = self._comps_cache_path()
        raw: Optional[Dict[str, Any]] = None
        if not force_online and cache_p.exists():
            age_s = time.time() - cache_p.stat().st_mtime
            if age_s < 3600 * 6:
                try:
                    raw = json.loads(cache_p.read_text(encoding="utf-8"))
                except Exception:
                    raw = None

        if raw is None:
            try:
                r = self._session.get(METATFT_COMPS_URL, timeout=15)
                r.raise_for_status()
                raw = r.json()
                cache_p.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            except Exception:
                if cache_p.exists():
                    try:
                        raw = json.loads(cache_p.read_text(encoding="utf-8"))
                    except Exception:
                        raw = None
                if raw is None:
                    if str(self.season) == "19" and not self.comps:
                        self.comps = [
                            self._synthesize_tier_s_comp(ckey, TIER_S_BLUEPRINTS[ckey])
                            for ckey in TIER_S_CLUSTER_ORDER
                        ]
                    return False

        self._parse_comps(raw)
        return len(self.comps) > 0

    def _parse_comps(self, raw: Dict[str, Any]) -> None:
        data = (raw.get("results") or {}).get("data") or {}
        new_cluster_id = str(data.get("cluster_id") or "")
        new_tft_set = str(data.get("tft_set") or f"TFTSet{self.season}")
        cluster_details = data.get("cluster_details") or {}
        traits_map = self.traits_map
        champions = self.champions

        parsed_comps: List[MetaComp] = []
        for ckey, entry in cluster_details.items():
            units_str = entry.get("units_string") or ""
            champs: List[str] = []
            for part in units_str.split(","):
                ck = normalize_champ_key(part.strip())
                if ck and ck not in champs:
                    champs.append(ck)
            if not champs:
                continue

            # Build readable comp title from entry['name']
            title_parts: List[str] = []
            for item in (entry.get("name") or [])[:2]:
                nm = item.get("name", "")
                if item.get("type") == "trait":
                    title_parts.append(traits_map.get(nm, normalize_champ_key(nm).title()))
                else:
                    ck = normalize_champ_key(nm)
                    ch = champions.get(ck)
                    title_parts.append(ch.name if ch else ck.title())
            title = " ".join(p for p in title_parts if p).strip() or f"Comp {ckey}"

            overall = entry.get("overall") or {}
            avg_num = float(overall.get("avg") or 4.5)
            count = int(overall.get("count") or 0)

            # Deduplicated star-priority targets (keep top 5 so 4-5 unit rerolls like 431005 never truncate kennen)
            stars_keys: List[str] = []
            for s in entry.get("stars") or []:
                sk = normalize_champ_key(s)
                if sk and sk not in stars_keys:
                    stars_keys.append(sk)

            # Prefer authoritative MetaTFT entry['levelling']; fallback to star/cost heuristic ONLY if missing
            play_style = _normalize_levelling_style(entry.get("levelling"))
            if not play_style:
                costs = [champions[c].cost for c in champs if c in champions]
                high_cost = sum(1 for c in costs if c >= 4)
                star_costs = [champions[c].cost for c in stars_keys[:3] if c in champions]
                if any(c == 1 for c in star_costs[:2]):
                    play_style = "lvl 5"
                elif any(c == 2 for c in star_costs[:2]):
                    play_style = "lvl 6"
                elif any(c == 3 for c in star_costs[:2]) and high_cost <= 2:
                    play_style = "lvl 7"
                elif sum(1 for c in costs if c >= 5) >= 3:
                    play_style = "Fast 9"
                else:
                    play_style = "Fast 8"

            # BIS items per carry
            items_map: Dict[str, List[str]] = {}
            for b in entry.get("builds") or []:
                uk = normalize_champ_key(b.get("unit", ""))
                bnames = [normalize_item_key(x) for x in (b.get("buildName") or []) if x]
                if uk and bnames and uk not in items_map:
                    items_map[uk] = bnames[:3]

            # Traits list
            traits_str = entry.get("traits_string") or ""
            comp_traits: List[str] = []
            for tp in traits_str.split(","):
                t_clean = re.sub(r"_\d+$", "", tp.strip())
                t_name = traits_map.get(t_clean)
                if t_name and t_name not in comp_traits:
                    comp_traits.append(t_name)

            raw_pick = entry.get("diff_pick")
            if raw_pick is None:
                raw_pick = entry.get("pick_change")
            pick_change = float(raw_pick or 0.0)
            parsed_comps.append(
                MetaComp(
                    title=title,
                    champs=champs,
                    play_style=play_style,
                    avg_place=f"#{avg_num:.2f}",
                    avg_num=avg_num,
                    count=count,
                    is_trending=pick_change >= 0.008 or (count >= 25000 and avg_num <= 4.21),
                    pick_change=pick_change,
                    items=items_map,
                    cluster_id=new_cluster_id,
                    cluster_key=str(ckey),
                    tft_set=new_tft_set,
                    source="metatft",
                    stars=stars_keys[:5],
                    traits=comp_traits,
                )
            )

        # Pin & enrich the 3 curated Set 19 Patch 19.2 Tier S comps at indices 0, 1, 2
        if str(self.season) == "19":
            matched_bp_keys: Set[str] = set()
            # 1) Exact cluster_key matches first
            for comp in parsed_comps:
                if comp.cluster_key in TIER_S_BLUEPRINTS and comp.cluster_key not in matched_bp_keys:
                    self._enrich_tier_s_comp(comp, TIER_S_BLUEPRINTS[comp.cluster_key])
                    matched_bp_keys.add(comp.cluster_key)
            # 2) Fallback title-keyword match if MetaTFT rotated cluster_id
            if len(matched_bp_keys) < len(TIER_S_CLUSTER_ORDER):
                for comp in sorted(parsed_comps, key=lambda c: (c.avg_num, -c.count)):
                    if comp.is_tier_s_pinned:
                        continue
                    bp = get_tier_s_blueprint(comp)
                    if bp is not None and bp["cluster_key"] not in matched_bp_keys:
                        self._enrich_tier_s_comp(comp, bp)
                        matched_bp_keys.add(bp["cluster_key"])
            # 3) Offline/missing Tier S comp synthesis so all 3 ALWAYS appear on the selector bar
            for ckey in TIER_S_CLUSTER_ORDER:
                if ckey not in matched_bp_keys:
                    parsed_comps.append(
                        self._synthesize_tier_s_comp(
                            ckey,
                            TIER_S_BLUEPRINTS[ckey],
                            cluster_id=new_cluster_id,
                            tft_set=new_tft_set,
                        )
                    )

        parsed_comps.sort(
            key=lambda c: (
                0 if (c.is_tier_s_pinned and c.tier_s_rank > 0) else 1,
                c.tier_s_rank if (c.is_tier_s_pinned and c.tier_s_rank > 0) else 999,
                c.avg_num,
                -c.count,
            )
        )
        self.cluster_id = new_cluster_id
        self.tft_set = new_tft_set
        self.comps = parsed_comps

    def fetch_comp_details(self, comp: MetaComp) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, List[Dict[str, Any]]]]:
        """Fetch live MetaTFT build guide (positioning, early lines, timings, rerolls, cap boards, pro variations, unit stats, alt builds)."""
        if not comp.cluster_key or not comp.cluster_id:
            return comp.positioning, comp.early_options
        cache_key = f"{comp.cluster_id}_{comp.cluster_key}"
        if cache_key in self._comp_details_cache:
            res = self._comp_details_cache[cache_key]
        else:
            cache_file = CACHE_DIR / f"detail_{cache_key}.json"
            res = None
            if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 3600 * 12:
                try:
                    cached_res = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(cached_res, dict) and cached_res:
                        res = cached_res
                except Exception:
                    res = None
            if res is None:
                try:
                    url = f"{METATFT_COMP_DETAILS_URL}?comp={comp.cluster_key}&cluster_id={comp.cluster_id}"
                    r = self._session.get(url, timeout=12)
                    r.raise_for_status()
                    raw_payload = r.json() or {}
                    if not isinstance(raw_payload, dict):
                        raw_payload = {}
                    raw_results = raw_payload.get("results")
                    has_results = isinstance(raw_results, dict) and bool(raw_results)
                    raw_pro_comps = raw_payload.get("proComps")
                    has_top_pro = isinstance(raw_pro_comps, list) and bool(raw_pro_comps)
                    if has_results:
                        res = dict(raw_results)
                        if not res.get("proComps") and has_top_pro:
                            res["proComps"] = raw_pro_comps
                    elif has_top_pro:
                        res = {"proComps": raw_pro_comps}
                    else:
                        res = None

                    if res is not None:
                        tmp_path = ""
                        try:
                            ensure_dirs()
                            with tempfile.NamedTemporaryFile(
                                mode="w",
                                encoding="utf-8",
                                dir=str(cache_file.parent),
                                prefix=f".{cache_file.name}.",
                                suffix=".tmp",
                                delete=False,
                            ) as tf:
                                tmp_path = tf.name
                                json.dump(res, tf, ensure_ascii=False)
                            os.replace(tmp_path, str(cache_file))
                        except Exception:
                            if tmp_path:
                                try:
                                    os.unlink(tmp_path)
                                except OSError:
                                    pass
                    else:
                        # Empty payload: fall back to existing valid disk cache without poisoning cache or wiping comp fields
                        if cache_file.exists():
                            try:
                                cached_res = json.loads(cache_file.read_text(encoding="utf-8"))
                                if isinstance(cached_res, dict) and cached_res:
                                    res = cached_res
                            except Exception:
                                res = None
                        if res is None:
                            return comp.positioning, comp.early_options
                except Exception:
                    if cache_file.exists():
                        try:
                            cached_res = json.loads(cache_file.read_text(encoding="utf-8"))
                            if isinstance(cached_res, dict) and cached_res:
                                res = cached_res
                            else:
                                return comp.positioning, comp.early_options
                        except Exception:
                            return comp.positioning, comp.early_options
                    else:
                        return comp.positioning, comp.early_options
            if isinstance(res, dict) and res:
                self._comp_details_cache[cache_key] = res

        pos_weights = parse_metatft_positioning_weights(res.get("positioning") or {}, season=self.season)
        pos = {
            ck: sorted(w_map.keys(), key=lambda rc: (-w_map[rc], rc))
            for ck, w_map in pos_weights.items()
        }
        pro_pos = parse_pro_comp_positioning(res.get("proComps") or [], season=self.season)
        if not pro_pos:
            if comp.pro_positioning:
                pro_pos = dict(comp.pro_positioning)
            else:
                bp = get_tier_s_blueprint(comp)
                if bp and bp.get("pro_hex_hints"):
                    pro_pos = dict(bp["pro_hex_hints"])

        early_raw = res.get("early_options") or {}
        early_clean: Dict[str, List[Dict[str, Any]]] = {}
        for lvl_str in ("4", "5", "6", "7"):
            opts = early_raw.get(lvl_str) or []
            filtered = [o for o in opts if int(o.get("count") or 0) >= 80] or opts[:3]
            filtered.sort(
                key=lambda o: float(o.get("avg") or 5.0)
                - 0.18 * math.log1p(max(0, int(o.get("count") or 0)) / 500.0)
            )
            lvl_lines: List[Dict[str, Any]] = []
            seen_early: Set[Tuple[str, ...]] = set()
            for o in filtered:
                ulist: List[str] = []
                for x in str(o.get("unit_list") or "").split("&"):
                    uk = normalize_champ_key(x)
                    if uk and uk not in ulist:
                        ulist.append(uk)
                if not ulist:
                    continue
                sig = tuple(sorted(ulist))
                if sig in seen_early:
                    continue
                seen_early.add(sig)
                lvl_lines.append({
                    "champs": ulist,
                    "avg": float(o.get("avg") or 4.5),
                    "win": float(o.get("win") or 0.0),
                    "count": int(o.get("count") or 0),
                })
                if len(lvl_lines) >= 3:
                    break
            if lvl_lines:
                early_clean[lvl_str] = lvl_lines

        if pos:
            comp.positioning = pos
            comp.positioning_weights = pos_weights
        if pro_pos:
            comp.pro_positioning = pro_pos
        if early_clean:
            comp.early_options = early_clean

        # Parse full MetaTFT build-guide fields
        parsed_timings = parse_level_timings(res.get("levels"))
        if parsed_timings:
            merged_timings = dict(comp.level_timings)
            merged_timings.update(parsed_timings)
            comp.level_timings = merged_timings

        parsed_rerolls = parse_reroll_curve(res.get("rerolls"))
        if parsed_rerolls:
            comp.reroll_curve = parsed_rerolls

        parsed_caps = parse_cap_options(res.get("options"))
        if parsed_caps:
            comp.cap_options = parsed_caps

        pro_vars, pro_notes = parse_pro_comp_variations_and_notes(
            res.get("proComps") or [],
            season=self.season,
        )
        if pro_vars:
            comp.pro_variations = pro_vars
        if pro_notes:
            comp.pro_notes = pro_notes

        parsed_unit_stats = parse_unit_stats(res.get("unit_stats"), season=self.season)
        if parsed_unit_stats:
            comp.unit_stats = parsed_unit_stats

        parsed_alt_builds = parse_alt_builds(res.get("builds"), season=self.season)
        if parsed_alt_builds:
            merged_alt = dict(comp.alt_builds)
            merged_alt.update(parsed_alt_builds)
            comp.alt_builds = merged_alt

        # Parse proComps recommended augments (top-level augments/augments2, variations[*].augments/augments2, & tierlist variations)
        pro_best: Dict[str, str] = {}

        def _ingest_pro_aug(item: Any, default_tier: str = "A") -> None:
            raw_id = ""
            tier_lbl = default_tier
            if isinstance(item, str):
                raw_id = item.strip()
            elif isinstance(item, dict):
                itype = str(item.get("type") or "").strip().lower()
                if itype and itype != "augment":
                    return
                raw_id = str(item.get("apiName") or "").strip()
                if not raw_id:
                    cand_id = str(item.get("id") or "").strip()
                    if cand_id and not cand_id.startswith("item-"):
                        raw_id = cand_id
                if item.get("tier"):
                    tier_lbl = str(item.get("tier")).strip().upper()
            if not raw_id:
                return
            resolved = self.augment_catalog.resolve(raw_id)
            canon_id = resolved.api_name if resolved else raw_id
            _merge_comp_augment_tier(pro_best, canon_id, tier_lbl)

        for pc in res.get("proComps") or []:
            if not isinstance(pc, dict):
                continue
            outer = pc.get("content") if isinstance(pc.get("content"), dict) else pc
            inner = outer.get("content") if isinstance(outer.get("content"), dict) else outer
            if not isinstance(inner, dict):
                continue
            for key_name in ("augments", "augments2"):
                for entry in inner.get(key_name) or []:
                    _ingest_pro_aug(entry, default_tier="A")
            for var in inner.get("variations") or []:
                if not isinstance(var, dict):
                    continue
                for key_name in ("augments", "augments2"):
                    for entry in var.get(key_name) or []:
                        _ingest_pro_aug(entry, default_tier="A")
                for tier_row in var.get("tiers") or []:
                    if not isinstance(tier_row, dict):
                        continue
                    row_tier = str(tier_row.get("label") or "A").strip().upper()
                    if row_tier not in META_TIER_RANK:
                        continue
                    for entry in tier_row.get("content") or []:
                        _ingest_pro_aug(entry, default_tier=row_tier)

        if pro_best:
            recs = [
                CompAugmentRec(api_name=aid, tier=t, source="pro_comp")
                for aid, t in sorted(pro_best.items(), key=lambda kv: (META_TIER_RANK.get(kv[1], 99), kv[0]))
            ]
            comp.recommended_augments = recs
            merged_comp_augs = dict(comp.comp_augments)
            for aid, t in pro_best.items():
                _merge_comp_augment_tier(merged_comp_augs, aid, t)
            comp.comp_augments = merged_comp_augs

        # Parse non-empty detail['augments'] entries into per-comp stats (avoid polluting shared AugmentInfo)
        comp_aug_stats: Dict[str, Dict[str, Any]] = dict(comp.comp_augment_stats)
        for aentry in res.get("augments") or []:
            if not isinstance(aentry, dict):
                continue
            aug_raw = str(aentry.get("aug") or "").strip()
            if not aug_raw:
                continue
            aug_info = self.augment_catalog.resolve(aug_raw)
            if aug_info is None:
                continue
            stat_entry: Dict[str, Any] = dict(comp_aug_stats.get(aug_info.api_name) or {})
            stage_map: Dict[str, float] = dict(stat_entry.get("stage_avg") or {})
            if aentry.get("avg") is not None:
                try:
                    avg_val = float(aentry["avg"])
                    stat_entry["avg"] = avg_val
                    stat_entry["avg_place"] = avg_val
                except (TypeError, ValueError):
                    pass
            orders = aentry.get("orders")
            if isinstance(orders, dict):
                for ord_k, ord_v in orders.items():
                    stage_lbl = _STAGE_ORDER_MAP.get(str(ord_k))
                    if stage_lbl and isinstance(ord_v, dict) and ord_v.get("avg") is not None:
                        try:
                            s_avg = float(ord_v["avg"])
                            stage_map[stage_lbl] = s_avg
                        except (TypeError, ValueError):
                            pass
            if stage_map:
                stat_entry["stage_avg"] = stage_map
            if stat_entry:
                comp_aug_stats[aug_info.api_name] = stat_entry

        if comp_aug_stats:
            comp.comp_augment_stats = comp_aug_stats

        return comp.positioning, comp.early_options

    def match_closest_meta_comp(self, champs: List[str]) -> Optional[MetaComp]:
        """Find the closest MetaTFT comp for an arbitrary custom/in-game champion list."""
        cset = {normalize_champ_key(c) for c in champs if c}
        if not cset or not self.comps:
            return None
        best: Optional[MetaComp] = None
        best_score = 0.0
        for comp in self.comps:
            mset = set(comp.champs)
            overlap = len(cset & mset)
            if overlap == 0:
                continue
            jaccard = overlap / max(1, len(cset | mset))
            score = overlap * 1.5 + jaccard * 4.0 - (comp.avg_num - 4.0) * 0.4
            if score > best_score:
                best_score = score
                best = comp
        return best

    # ---- Team Planner Code Decoder / Encoder ----
    def decode_team_code(self, code_str: str) -> List[str]:
        """Decode Riot TFT Team Planner code (e.g. '023e93ea...TFTSet19') or comma-separated names."""
        s = (code_str or "").strip()
        if not s:
            return []
        # Riot Team Planner format: starts with '02', 3-hex-char unit codes, optional 'TFTSetXX' suffix
        if s.startswith("02") and len(s) >= 14:
            body = re.sub(r"TFTSet\d+.*$", "", s, flags=re.I)[2:]
            body = re.sub(r"[^0-9a-fA-F]", "", body).lower()
            found: List[str] = []
            for i in range(0, len(body) - 2, 3):
                chunk = body[i : i + 3]
                if chunk == "000":
                    continue
                ck = self.code_to_champ.get(chunk)
                if ck and ck not in found:
                    found.append(ck)
            if found:
                return found

        # Fallback: comma / newline / space separated champion names
        tokens = re.split(r"[,;\n/|]+", s)
        matched: List[str] = []
        for tok in tokens:
            t_norm = strip_accents(tok).lower().strip()
            t_clean = re.sub(r"[^a-z0-9]", "", t_norm)
            if not t_clean:
                continue
            if t_clean in self.champions:
                if t_clean not in matched:
                    matched.append(t_clean)
                continue
            for ck, info in self.champions.items():
                if t_clean == re.sub(r"[^a-z0-9]", "", strip_accents(info.name).lower()):
                    if ck not in matched:
                        matched.append(ck)
                    break
        return matched

    def encode_team_code(self, champs: List[str]) -> str:
        """Encode up to 10 champions into Riot TFT Team Planner code."""
        chunks: List[str] = []
        for ck in champs[:10]:
            info = self.champions.get(ck)
            if info and info.planner_code and len(info.planner_code) == 3:
                chunks.append(info.planner_code.lower())
        while len(chunks) < 10:
            chunks.append("000")
        return "02" + "".join(chunks) + f"TFTSet{self.season}"

    # ---- Icon Cache Downloader ----
    def prefetch_icons(self, max_workers: int = 8) -> int:
        """Download missing champion & core item icons from MetaTFT public CDN in parallel."""
        tasks: List[Tuple[str, Path]] = []
        for ck, info in self.champions.items():
            dst = ICONS_CHAMP_DIR / f"{ck}.png"
            if dst.exists() and dst.stat().st_size > 200:
                info.icon_path = dst
                continue
            if info.asset_name:
                tasks.append((CDN_CHAMP_URL.format(asset=info.asset_name), dst))

        # Core craftable & component items
        for ik, it in self.items_map.items():
            dst = ICONS_ITEM_DIR / f"{ik}.png"
            dst_art = ICONS_ITEM_DIR / f"artifact{ik}.png"
            if (dst.exists() and dst.stat().st_size > 200) or (dst_art.exists() and dst_art.stat().st_size > 200):
                continue
            asset = it.get("asset", "")
            if asset:
                tasks.append((CDN_ITEM_URL.format(asset=asset), dst))

        # Official MetaTFT + CommunityDragon consumable icons (Remover, Reforger, 3x Anvils, 3x Duplicators, Masterwork)
        cdragon = "https://raw.communitydragon.org/latest/plugins/rcp-be-lol-game-data/global/default"
        consumable_urls: Tuple[Tuple[str, str], ...] = (
            ("magneticremover", CDN_ITEM_URL.format(asset="tft_consumable_itemremover")),
            ("reforger", f"{cdragon}/assets/maps/tft/icons/items/hexcore/tft_consumable_itemreroller.png"),
            ("componentanvil", f"{cdragon}/assets/characters/tft_armorykeycomponent/hud/icons2d/tft_armorykeycomponent_square.png"),
            ("itemanvil", f"{cdragon}/assets/characters/tft_armorykeycompleted/hud/icons2d/tft_armorykeycompleted_square.png"),
            ("artifactanvil", f"{cdragon}/assets/characters/tft_armorykeyornn/hud/icons2d/tft_armorykeyornn_square.png"),
            ("goldenitemremover", f"{cdragon}/assets/maps/tft/icons/items/hexcore/tft9_consumable_goldenitemremover.png"),
            ("championduplicator", CDN_ITEM_URL.format(asset="tft_consumable_neekoshelp")),
            ("lesserchampionduplicator", CDN_ITEM_URL.format(asset="tft_consumable_championduplicator_iii")),
            ("smallchampionduplicator", CDN_ITEM_URL.format(asset="tft_consumable_championduplicator_i")),
            ("masterworkupgrade", CDN_ITEM_URL.format(asset="tft_consumable_masterworkupgrade")),
        )
        for ck_item, icon_url in consumable_urls:
            dst = ICONS_ITEM_DIR / f"{ck_item}.png"
            if not (dst.exists() and dst.stat().st_size > 200):
                tasks.append((icon_url, dst))

        if not tasks:
            return 0

        downloaded = 0

        def _dl(item: Tuple[str, Path]) -> bool:
            url, dst = item
            try:
                r = self._session.get(url, timeout=8)
                if r.status_code == 200 and len(r.content) > 200:
                    dst.write_bytes(r.content)
                    return True
            except Exception:
                pass
            return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for ok in pool.map(_dl, tasks):
                if ok:
                    downloaded += 1

        for ck, info in self.champions.items():
            dst = ICONS_CHAMP_DIR / f"{ck}.png"
            if dst.exists() and dst.stat().st_size > 200:
                info.icon_path = dst
        return downloaded

    def get_champ_icon_path(self, ck: str) -> Optional[Path]:
        p = ICONS_CHAMP_DIR / f"{ck}.png"
        return p if p.exists() and p.stat().st_size > 200 else None

    def get_item_icon_path(self, ik: str) -> Optional[Path]:
        nk = normalize_item_key(ik)
        p = ICONS_ITEM_DIR / f"{nk}.png"
        if p.exists() and p.stat().st_size > 200:
            return p
        p_art = ICONS_ITEM_DIR / f"artifact{nk}.png"
        return p_art if p_art.exists() and p_art.stat().st_size > 200 else None

    def get_augment_icon_path(self, icon_or_api: str) -> Optional[Path]:
        aug = self.augment_catalog.resolve(icon_or_api)
        key = aug.icon_key if (aug and aug.icon_key) else (icon_or_api or "").strip().lower()
        if not key:
            return None
        p = ICONS_AUGMENT_DIR / f"{key}.png"
        return p if p.exists() and p.stat().st_size > 200 else None
