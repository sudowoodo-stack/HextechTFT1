"""Canonical shared Tier S UI formatting, ranking, ordering, and Set 19 unlock-text helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..data.metatft_sync import MetaComp

try:
    from ..data.tier_s_plans import get_tier_s_blueprint
except ImportError:
    def get_tier_s_blueprint(_comp_or_key: Any) -> Optional[Dict[str, Any]]:
        return None


__all__ = [
    "is_tier_s_comp",
    "get_tier_s_rank",
    "order_teams_tier_s_first",
    "extract_unlock_text",
    "fmt_rate_pct",
]


def is_tier_s_comp(comp: Optional[MetaComp]) -> bool:
    """Return True when `comp` is a pinned Tier S blueprint or an S-tier meta comp."""
    if comp is None:
        return False
    return bool(getattr(comp, "is_tier_s_pinned", False) or getattr(comp, "tier", "") == "S")


def get_tier_s_rank(comp: Optional[MetaComp], fallback_rank: int) -> int:
    """Resolve positive 1-based Tier S rank from comp/build_path metadata, else `fallback_rank`."""
    if comp is None:
        return max(1, int(fallback_rank))
    bp = getattr(comp, "build_path", None) or getattr(comp, "build_plan", None)
    for src in (comp, bp):
        if src is None:
            continue
        for attr in ("tier_s_rank", "pin_rank", "s_rank", "rank"):
            raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
            if raw is not None and not isinstance(raw, bool):
                try:
                    val = int(raw)
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
    return max(1, int(fallback_rank))


def order_teams_tier_s_first(teams: List[MetaComp]) -> List[MetaComp]:
    """Pin Tier S comps at the very top while preserving relative order inside each bucket."""
    pinned: List[Tuple[int, int, MetaComp]] = []
    tier_s_meta: List[Tuple[int, MetaComp]] = []
    rest: List[MetaComp] = []
    for idx, comp in enumerate(teams):
        if getattr(comp, "is_tier_s_pinned", False):
            pinned.append((get_tier_s_rank(comp, 90 + idx), idx, comp))
        elif getattr(comp, "tier", "") == "S" and getattr(comp, "source", "") not in ("riot_ingame", "yaml", "code"):
            tier_s_meta.append((idx, comp))
        else:
            rest.append(comp)
    pinned.sort(key=lambda item: (item[0], item[1]))
    return [c for _, _, c in pinned] + [c for _, c in tier_s_meta] + rest


def fmt_rate_pct(val: Any) -> str:
    """Format a rate (0..1 fraction, 0..100 float, or '59.2%' string) as a clean percentage string."""
    if val is None or val == "" or isinstance(val, bool):
        return ""
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return ""
        if s.endswith("%"):
            return s
        try:
            val = float(s)
        except ValueError:
            return s
    try:
        f = float(val)
    except (TypeError, ValueError):
        return ""
    if f <= 0.0:
        return ""
    if f <= 1.0:
        f *= 100.0
    return f"{f:.1f}%"


def extract_unlock_text(comp: Optional[MetaComp], compact: bool = False) -> str:
    """Extract the primary Set 19 champion unlock requirement string for `comp`."""
    if comp is None:
        return ""
    bp = (
        getattr(comp, "build_path", None)
        or getattr(comp, "build_plan", None)
        or getattr(comp, "comp_build_path", None)
    )
    tier_bp = get_tier_s_blueprint(comp)
    for src in (comp, bp, tier_bp):
        if src is None:
            continue
        for attr in (
            "unlock_badge_vi",
            "unlock_rule_vi",
            "unlock_rule",
            "unlock_summary",
            "unlock_mission_vi",
            "unlock_mission",
            "unlock_vi",
            "unlock_tip",
        ):
            raw = src.get(attr) if isinstance(src, dict) else getattr(src, attr, None)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        missions = src.get("unlock_missions") if isinstance(src, dict) else getattr(src, "unlock_missions", None)
        if isinstance(missions, (list, tuple)) and missions:
            for m in missions[:2]:
                if isinstance(m, str) and m.strip():
                    return m.strip()
                if isinstance(m, dict):
                    ch = str(m.get("champ_name") or m.get("champ") or "").strip().title()
                    if compact:
                        m_type = str(m.get("type") or "")
                        if m_type == "stage2_rerolls":
                            req = int(m.get("required_rolls") or 4)
                            return f"{ch}: 0/{req} roll <2-4" if ch else f"0/{req} roll <2-4"
                        if m_type == "equip_trait_items":
                            mi = int(m.get("min_items") or 2)
                            return f"{ch}: {mi} đồ Beach Pop" if ch else f"{mi} đồ Beach Pop"
                        if m_type == "field_trait_count":
                            mu = int(m.get("min_unique") or 3)
                            return f"{ch}: {mu} K/DA·Ngoại Đạo" if ch else f"{mu} K/DA·Ngoại Đạo"
                    txt = str(
                        m.get("badge_vi")
                        or m.get("desc_vi")
                        or m.get("summary_vi")
                        or m.get("rule_vi")
                        or m.get("condition_vi")
                        or m.get("description_vi")
                        or m.get("text")
                        or m.get("title")
                        or ""
                    ).strip()
                    if txt:
                        return f"{ch}: {txt}" if ch and ch.lower() not in txt.lower() else txt
                else:
                    txt = str(
                        getattr(m, "badge_vi", "")
                        or getattr(m, "desc_vi", "")
                        or getattr(m, "summary_vi", "")
                        or getattr(m, "rule_vi", "")
                        or getattr(m, "condition_vi", "")
                        or getattr(m, "description_vi", "")
                        or ""
                    ).strip()
                    ch = str(getattr(m, "champ_name", "") or getattr(m, "champ", "") or "").strip().title()
                    if txt:
                        return f"{ch}: {txt}" if ch and ch.lower() not in txt.lower() else txt
    return ""
