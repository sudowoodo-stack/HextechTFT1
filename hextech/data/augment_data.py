"""Set 19 Augment data model, curve-table description resolver, catalog indexing, and OCR matching."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .game_constants import normalize_champ_key, strip_accents

CDN_AUGMENT_URL = "https://cdn.metatft.com/file/metatft/augments/{icon}.png"
CDN_METATFT_BASE = "https://cdn.metatft.com/file/metatft/"
RARITY_TO_RANK: Dict[str, int] = {"Silver": 1, "Gold": 2, "Prismatic": 3}
META_TIER_RANK: Dict[str, int] = {"S": 0, "A": 1, "B": 2, "C": 3, "D": 4}
VALID_ARCHETYPES: Tuple[str, ...] = ("econ", "combat", "items", "trait", "hero", "reroll", "xp", "scaling")
_ARCHETYPE_ORDER: Tuple[str, ...] = ("hero", "trait", "econ", "reroll", "xp", "items", "combat", "scaling")

_RE_CURVE_TAG = re.compile(r"<TFTCurveTable\b([^>]*)/?>", re.I)
_RE_ATTR_TAG = re.compile(r"<TFTAttribute\b([^>]*)/?>", re.I)
_RE_XML_ATTRS = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_RE_RULES_BLOCK = re.compile(r"<rules\b[^>]*>(.*?)(?:</rules>|</\s*>|$)", re.I | re.S)
_RE_ANY_TAG = re.compile(r"<[^>]+>")
_RE_STAGE_NUM = re.compile(r"(\d+)\s*[-:]\s*(\d+)")
_RE_HERO_API = re.compile(r"^DA_([A-Za-z0-9_]+?)(?:19|\d+)?_HeroAugment", re.I)
_RE_HERO_VARIANT = re.compile(r"^Augment\.Variant\.(?:19|\d+)?([A-Za-z0-9_]+?)HeroAugment$", re.I)

_DELAYED_RISK_APIS = {
    "DA_GoldenEgg",
    "DA_CursedCrown",
    "DA_CruelPact",
    "DA_CalculatedLoss",
    "DA_CapitalGainsI",
    "DA_CapitalGainsII",
    "DA_LateGameSpecialist",
    "DA_LateGameScaling",
    "DA_Expedition",
    "DA_ForwardThinking",
    "DA_BirthdayPresent",
    "DA_HardBargain",
    "DA_NoScoutNoPivot",
    "DA_Recombobulator",
    "DA_CallToChaos",
    "DA_19_PyramidScheme",
    "DA_PatientStudy",
    "DA_ClearMind",
    "DA_ClutteredMind",
    "DA_LatentForge",
    "DA_Pilfer",
    "DA_InvestedPlus",
    "DA_InvestedPlusPlus",
    "DA_RiskyMoves",
    "DA_Renegade19_HighRolling",
    "DA_AdvancedLoan",
    "DA_AdvancedLoanPlus",
}

_INSTANT_CASHOUT_APIS = {
    "DA_AdvancedLoan",
    "DA_AdvancedLoanPlus",
    "DA_HedgeFund",
    "DA_RainingGold",
    "DA_RainingGoldPlus",
    "DA_Windfall",
    "DA_WindfallPlus",
    "DA_WindfallPlusPlus",
    "DA_RichGetRicher",
    "DA_RichGetRicherPlus",
    "DA_BundleOShrooms",
    "DA_BigGrabBag",
    "DA_CallToChaos",
    "DA_EpicRolldown",
    "DA_CognitiveTax",
    "DA_CognitiveTaxPlus",
}

_EMBLEM_APIS = {
    "DA_BranchingOut",
    "DA_BranchingOutPlus",
    "DA_SpreadingRoots",
    "DA_SpreadingRootsPlus",
    "DA_TheTraitTree",
    "DA_TheTraitTreePlus",
    "DA_Flexible",
    "DA_StarOfTheShow",
}


def normalize_tier_name(tier: str) -> str:
    """Normalize rarity string into 'Silver' | 'Gold' | 'Prismatic' | ''."""
    t = (tier or "").strip().lower()
    if t in ("silver", "1", "bac", "bạc"):
        return "Silver"
    if t in ("gold", "2", "vang", "vàng"):
        return "Gold"
    if t in ("prismatic", "3", "kim cuong", "kim cương", "prism"):
        return "Prismatic"
    return ""


def stage_to_augment_round(stage: str) -> str:
    """Map any stage string (e.g. '2-1', '2-5', '3-2', '4-2', '5-1') to Set 19 augment round bucket."""
    s = (stage or "").strip()
    if not s:
        return ""
    if s in ("2-1", "3-2", "4-2"):
        return s
    m = _RE_STAGE_NUM.search(s)
    if m:
        major = int(m.group(1))
    else:
        m_num = re.search(r"(\d+)", s)
        if not m_num:
            return ""
        major = int(m_num.group(1))
    if major <= 2:
        return "2-1"
    if major == 3:
        return "3-2"
    return "4-2"


def normalize_augment_token(raw: str) -> str:
    """Normalize DA_*, TFT19_Augment_*, TFT_Augment_* IDs to a canonical alphanumeric token."""
    if not raw:
        return ""
    s = str(raw).strip()
    s = s.replace("++", "PlusPlus").replace("+", "Plus")
    s = re.sub(r"^(?:DA_(?:\d+_)?|TFT\d*_Augment_|TFT_Augment_)", "", s, flags=re.I)
    s = strip_accents(s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def _normalize_ocr_text(raw: str, map_six_to_o: bool = False) -> str:
    """Normalize VI/EN augment title or noisy OCR text with Roman numeral recovery."""
    if not raw:
        return ""
    s = str(raw).strip()
    # Recover CJK/OCR Roman numeral & '+' confusions commonly emitted by ddddocr / PaddleOCR
    s = s.replace("川", " iii ").replace("山", " ii ").replace("十", "+")
    s = strip_accents(s).lower()
    if map_six_to_o:
        s = s.replace("6", "o")
    # Preserve '+' / '++' tokens while stripping general punctuation
    s = s.replace("+", " + ")
    s = re.sub(r"[^a-z0-9+\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Collapse spaced plus signs back to suffix form ('vay tam ung + +' -> 'vay tam ung++')
    s = re.sub(r"\s*\+\s*\+", "++", s)
    s = re.sub(r"\s*\+", "+", s)
    return s


def _lookup_curve_value(
    row: str,
    column: Optional[str],
    curve_values: Optional[Dict[str, Any]],
    curve_table: Optional[Dict[str, Any]],
) -> Optional[float]:
    """Resolve numeric value for a TFTCurveTable row/column from curveValues or curveTable."""
    if not row:
        return None
    entry: Any = None
    for src in (curve_values, curve_table):
        if not isinstance(src, dict):
            continue
        if row in src and src[row] is not None:
            entry = src[row]
            break
        row_l = row.lower()
        for k, v in src.items():
            if k.lower() == row_l and v is not None:
                entry = v
                break
        if entry is not None:
            break

    if entry is None:
        return None
    if isinstance(entry, (int, float)):
        return float(entry)
    if isinstance(entry, str):
        try:
            return float(entry)
        except ValueError:
            return None
    if not isinstance(entry, list) or not entry:
        return None

    # List of [x, y] pairs (standard MetaTFT Set 19 curve format)
    if isinstance(entry[0], (list, tuple)) and len(entry[0]) >= 2:
        pts: List[Tuple[float, float]] = []
        for pt in entry:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    pts.append((float(pt[0]), float(pt[1])))
                except (TypeError, ValueError):
                    continue
        if not pts:
            return None
        if column is None or column == "":
            return pts[0][1]
        try:
            col_f = float(column)
        except ValueError:
            return pts[0][1]
        for x, y in pts:
            if abs(x - col_f) < 1e-6:
                return y
        pts_sorted = sorted(pts, key=lambda p: p[0])
        if col_f <= pts_sorted[0][0]:
            return pts_sorted[0][1]
        if col_f >= pts_sorted[-1][0]:
            return pts_sorted[-1][1]
        for (x0, y0), (x1, y1) in zip(pts_sorted, pts_sorted[1:]):
            if x0 <= col_f <= x1 and abs(x1 - x0) > 1e-9:
                t = (col_f - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)
        return pts_sorted[-1][1]

    # List of scalar values
    if column is not None and column != "":
        try:
            idx = max(0, min(len(entry) - 1, int(float(column))))
            return float(entry[idx])
        except (TypeError, ValueError):
            pass
    try:
        return float(entry[0])
    except (TypeError, ValueError):
        return None


def _format_curve_number(val: float, fmt: str = "", precision: Optional[str] = None) -> str:
    """Format a resolved curve number according to UE 5.7 TFTCurveTable format & precision."""
    fmt_l = (fmt or "").strip().lower()
    is_percent = False
    if fmt_l in ("percent", "p"):
        num = val * 100.0
        is_percent = True
    elif fmt_l == "percentminusone":
        num = (val - 1.0) * 100.0
        is_percent = True
    elif fmt_l == "invertedpercent":
        num = (1.0 - val) * 100.0
        is_percent = True
    else:
        num = val

    if precision is not None and str(precision).strip() != "":
        try:
            prec = max(0, int(precision))
        except ValueError:
            prec = 0
        if prec == 0:
            s = str(int(round(num)))
        else:
            s = f"{num:.{prec}f}"
    else:
        if abs(num - round(num)) < 1e-5:
            s = str(int(round(num)))
        else:
            s = f"{num:.2f}".rstrip("0").rstrip(".")

    return f"{s}%" if is_percent else s


def resolve_augment_desc(
    desc_raw: str,
    curve_values: Optional[Dict[str, Any]] = None,
    curve_table: Optional[Dict[str, Any]] = None,
    attribute_values: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Resolve all <TFTCurveTable/> & <TFTAttribute/> tags and split <rules>...</> notes.

    Returns:
        (clean_desc, rules_note) with 0 leftover HTML/XML tags.
    """
    if not desc_raw:
        return "", ""

    text = str(desc_raw).replace("\xa0", " ")

    def _sub_curve(m: re.Match[str]) -> str:
        attrs = dict(_RE_XML_ATTRS.findall(m.group(1)))
        val = _lookup_curve_value(
            attrs.get("row", ""),
            attrs.get("column"),
            curve_values,
            curve_table,
        )
        if val is None:
            return "?"
        return _format_curve_number(val, attrs.get("format", ""), attrs.get("precision"))

    def _sub_attr(m: re.Match[str]) -> str:
        attrs = dict(_RE_XML_ATTRS.findall(m.group(1)))
        attr_id = attrs.get("attributeId") or attrs.get("id") or ""
        if isinstance(attribute_values, dict) and attr_id in attribute_values:
            raw_v = attribute_values[attr_id]
            if isinstance(raw_v, (list, tuple)) and raw_v:
                raw_v = raw_v[0]
            try:
                return _format_curve_number(float(raw_v), attrs.get("format", ""), attrs.get("precision"))
            except (TypeError, ValueError):
                return str(raw_v)
        # Runtime counter placeholder (e.g., Woven Magic '0/3')
        return "0"

    text = _RE_CURVE_TAG.sub(_sub_curve, text)
    text = _RE_ATTR_TAG.sub(_sub_attr, text)

    rules_parts: List[str] = []

    def _collect_rules(m: re.Match[str]) -> str:
        inner = _RE_ANY_TAG.sub("", m.group(1))
        inner = re.sub(r"\s+", " ", inner).strip()
        if inner:
            rules_parts.append(inner)
        return " "

    text = _RE_RULES_BLOCK.sub(_collect_rules, text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = _RE_ANY_TAG.sub("", text)
    clean_desc = re.sub(r"\s+", " ", text).strip()
    rules_note = " ".join(rules_parts).strip()
    return clean_desc, rules_note


def _cdn_relative_url(rel: Optional[str]) -> str:
    if not rel:
        return ""
    s = str(rel).strip()
    if not s:
        return ""
    if s.startswith(("http://", "https://")):
        return s
    return f"{CDN_METATFT_BASE}{s.lstrip('/')}"


@dataclass
class AugmentTierStyle:
    tier: str
    rarity_rank: int
    size: str
    outer_glow: str = ""
    inner_glow: str = ""
    highlight: str = ""
    highlight_strength: float = 0.0
    overlay_url: str = ""
    mask_url: str = ""


@dataclass
class CompAugmentRec:
    api_name: str
    tier: str
    source: str = "pro_comp"


@dataclass
class AugmentInfo:
    # Legacy 6 fields (exact positional & keyword compatibility)
    api_name: str
    name: str
    en_name: str
    desc: str
    traits: List[str] = field(default_factory=list)
    tier: str = "Gold"

    # Extended Set 19 fields
    uid: str = ""
    rarity_rank: int = 2
    variant_family: str = ""
    desc_raw: str = ""
    rules_note: str = ""
    curve_values: Dict[str, Any] = field(default_factory=dict)
    icon: str = ""
    icon_key: str = ""
    icon_url: str = ""
    icon_path: Optional[Path] = None
    rounds: List[str] = field(default_factory=list)
    round_variants: List[str] = field(default_factory=list)
    aug_type: str = "regular"
    trait_api_names: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    manual_tags: List[str] = field(default_factory=list)
    is_catalog_eligible: bool = True
    is_hero: bool = False
    hero_champ: str = ""
    grants_emblem: bool = False
    is_reroll: bool = False
    grants_items: bool = False
    grants_xp: bool = False
    grants_artifact: bool = False
    positioning_tag: str = ""
    is_instant_cashout: bool = False
    is_sustain_combat: bool = False
    is_delayed_risk: bool = False
    archetypes: Tuple[str, ...] = field(default_factory=tuple)
    meta_tier: str = ""
    meta_rank_pct: float = 0.50
    avg_place: Optional[float] = None
    stage_avg: Dict[str, float] = field(default_factory=dict)
    norm_vi: str = ""
    norm_en: str = ""

    def __post_init__(self) -> None:
        if not self.uid:
            self.uid = self.api_name
        norm_tier = normalize_tier_name(self.tier)
        if norm_tier:
            self.tier = norm_tier
            self.rarity_rank = RARITY_TO_RANK[norm_tier]
        if self.icon and not self.icon_key:
            self.icon_key = self.icon.lower()
        if self.icon_key and not self.icon_url:
            self.icon_url = CDN_AUGMENT_URL.format(icon=self.icon_key)
        if not self.norm_vi and self.name:
            self.norm_vi = _normalize_ocr_text(self.name)
        if not self.norm_en and self.en_name:
            self.norm_en = _normalize_ocr_text(self.en_name)

    def available_at_stage(self, stage: str) -> bool:
        """Return True if this augment can appear at the given stage (e.g. '2-1', '3-2', '4-2')."""
        if not self.rounds or not stage:
            return True
        raw_stage = stage.strip()
        if raw_stage in self.rounds:
            return True
        bucket = stage_to_augment_round(raw_stage)
        if not bucket:
            return True
        return bucket in self.rounds

    def vi_categories(self) -> List[str]:
        """Return up to 3 Vietnamese UI category chips."""
        chips: List[str] = []

        def _add(label: str) -> None:
            if label not in chips and len(chips) < 3:
                chips.append(label)

        if self.is_hero or "hero" in self.archetypes:
            _add("Anh hùng")
        if self.grants_emblem or self.aug_type == "trait" or "trait" in self.archetypes or bool(self.traits):
            _add("Ấn Tộc/Hệ")
        if self.is_reroll or "reroll" in self.archetypes:
            _add("Roll")
        if "econ" in self.archetypes or self.grants_xp or "xp" in self.archetypes:
            _add("Kinh tế")
        if self.grants_items or self.grants_artifact or "items" in self.archetypes:
            _add("Trang bị")
        if "combat" in self.archetypes or self.is_sustain_combat or bool(self.positioning_tag):
            _add("Giao tranh")
        return chips


def _compute_archetypes(
    manual_tags: Iterable[str],
    tags: Iterable[str],
    *,
    aug_type: str,
    is_hero: bool,
    grants_emblem: bool,
    is_reroll: bool,
    grants_items: bool,
    grants_xp: bool,
    grants_artifact: bool,
    is_sustain_combat: bool,
    positioning_tag: str,
) -> Tuple[str, ...]:
    found: set[str] = set()
    for mt in manual_tags:
        t = str(mt).strip().lower()
        if t in VALID_ARCHETYPES:
            found.add(t)
    tag_set = set(tags)
    if "Augment.Category.Economic" in tag_set:
        found.add("econ")
    if is_hero:
        found.add("hero")
    if aug_type == "trait" or "Augment.Category.Trait" in tag_set or grants_emblem:
        found.add("trait")
    if grants_items or grants_artifact:
        found.add("items")
    if is_reroll:
        found.add("reroll")
    if grants_xp:
        found.add("xp")
    if is_sustain_combat or bool(positioning_tag):
        found.add("combat")
    return tuple(a for a in _ARCHETYPE_ORDER if a in found)


def _detect_hero_champ(api_name: str, tags: List[str]) -> Tuple[bool, str]:
    is_hero = "Augment.Category.Hero" in tags
    hero_champ = ""
    m_api = _RE_HERO_API.match(api_name)
    if m_api:
        is_hero = True
        hero_champ = normalize_champ_key(m_api.group(1))
    if not hero_champ:
        for t in tags:
            m_v = _RE_HERO_VARIANT.match(t)
            if m_v:
                is_hero = True
                hero_champ = normalize_champ_key(m_v.group(1))
                break
    return is_hero, hero_champ


def _detect_semantic_flags(
    api_name: str,
    name: str,
    en_name: str,
    desc: str,
    aug_type: str,
    tags: List[str],
    manual_tags: List[str],
) -> Dict[str, Any]:
    tag_set = set(tags)
    mtag_set = {str(t).strip().lower() for t in manual_tags}
    api_l = api_name.lower()
    en_l = strip_accents(en_name).lower()
    vi_l = strip_accents(name).lower()
    desc_l = strip_accents(desc).lower()
    combined = f"{en_l} {vi_l} {desc_l}"

    is_hero, hero_champ = _detect_hero_champ(api_name, tags)

    positioning_tag = ""
    for t in tags:
        if t.startswith("Augment.Category.Positioning."):
            positioning_tag = t.split(".")[-1].lower()
            break

    desc_raw_l = desc.lower()
    grants_emblem = (
        "Augment.Category.GrantsEmblem" in tag_set
        or api_name in _EMBLEM_APIS
        or (
            aug_type == "trait"
            and (
                api_l.endswith(("crown", "crest", "circlet", "emblem"))
                or any(w in en_l for w in ("crown", "crest", "circlet", "emblem"))
            )
        )
        or bool(re.search(r"\bemblem\b", desc_l))
        or bool(re.search(r"(?:^|[\s\d])ấn(?:\s|$|[.,])", desc_raw_l))
    )

    is_reroll = (
        "Augment.Category.Reroll" in tag_set
        or bool(re.search(r"\b(reroll|rolldown|refresh|trade sector|prismatic ticket|golden ticket|shopping spree|rolling for days|starry night)\b", combined))
        or any(k in desc_l for k in ("doi lai", "luot doi", "mien phi doi", "xuc xac"))
    )

    grants_artifact = (
        "Augment.Property.GrantsArtifactAnvil" in tag_set
        or "artifact" in combined
        or "tao tac" in combined
        or "portable forge" in en_l
        or "living forge" in en_l
        or "latent forge" in en_l
    )

    grants_items = (
        "Augment.Category.GrantsItems" in tag_set
        or "Augment.Category.GrantsItems.UniqueItem" in tag_set
        or "items" in mtag_set
        or grants_artifact
    )

    grants_xp = (
        "Augment.Property.GrantsXP" in tag_set
        or bool(re.search(r"\b(xp|experience|level up)\b", combined))
        or "kinh nghiem" in desc_l
    )

    is_sustain_combat = (
        any(
            k in combined
            for k in (
                "omnivamp",
                "healing",
                "heal ",
                "shield",
                "celestial blessing",
                "healing orbs",
                "harmacist",
                "second wind",
                "vampiric",
                "metabolic",
                "tiniest titan",
                "hoi mau",
                "hoi phuc",
                "hut mau",
                "la chan",
            )
        )
    )

    is_delayed_risk = (
        "Augment.Category.NoLowHealth" in tag_set
        or api_name in _DELAYED_RISK_APIS
        or any(
            k in combined
            for k in (
                "golden egg",
                "trung vang",
                "cruel pact",
                "cursed crown",
                "lose player",
                "thua giao tranh",
                "thua vong",
                "rui ro",
                "sau khi thua",
            )
        )
    )

    m_gold_vi = re.search(r"nhan\s+(?:ngay\s+)?(\d+)\s+vang\b", desc_l)
    m_gold_en = re.search(r"gain\s+(\d+)\s+gold\b", desc_l)
    instant_gold_amt = max(
        int(m_gold_vi.group(1)) if m_gold_vi else 0,
        int(m_gold_en.group(1)) if m_gold_en else 0,
    )
    is_instant_cashout = (
        api_name in _INSTANT_CASHOUT_APIS
        or (
            ("Augment.Category.Economic" in tag_set or "econ" in mtag_set)
            and not is_delayed_risk
            and instant_gold_amt >= 6
        )
    )

    archetypes = _compute_archetypes(
        manual_tags,
        tags,
        aug_type=aug_type,
        is_hero=is_hero,
        grants_emblem=grants_emblem,
        is_reroll=is_reroll,
        grants_items=grants_items,
        grants_xp=grants_xp,
        grants_artifact=grants_artifact,
        is_sustain_combat=is_sustain_combat,
        positioning_tag=positioning_tag,
    )

    return {
        "is_hero": is_hero,
        "hero_champ": hero_champ,
        "grants_emblem": grants_emblem,
        "is_reroll": is_reroll,
        "grants_items": grants_items,
        "grants_xp": grants_xp,
        "grants_artifact": grants_artifact,
        "positioning_tag": positioning_tag,
        "is_instant_cashout": is_instant_cashout,
        "is_sustain_combat": is_sustain_combat,
        "is_delayed_risk": is_delayed_risk,
        "archetypes": archetypes,
    }


def _soft_similarity(a: str, b: str) -> float:
    """Similarity combining exact SequenceMatcher + m<->n soft OCR ratio."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    exact_r = difflib.SequenceMatcher(None, a, b).ratio()
    mn_a = a.replace("m", "n")
    mn_b = b.replace("m", "n")
    if mn_a == mn_b:
        return max(exact_r, 0.985)
    mn_r = difflib.SequenceMatcher(None, mn_a, mn_b).ratio() * 0.985
    return max(exact_r, mn_r)


class AugmentCatalog:
    """Indexed Set 19 augment catalog with O(1) resolution, tier styles, meta tiers, and OCR matching."""

    def __init__(
        self,
        all_augments: Optional[List[AugmentInfo]] = None,
        tier_styles: Optional[Dict[Tuple[str, str], AugmentTierStyle]] = None,
    ) -> None:
        self.all_augments: List[AugmentInfo] = list(all_augments or [])
        self.selectable: List[AugmentInfo] = []
        self.by_uid: Dict[str, AugmentInfo] = {}
        self.by_api_name: Dict[str, List[AugmentInfo]] = {}
        self.by_icon_key: Dict[str, List[AugmentInfo]] = {}
        self.by_trait_api: Dict[str, List[AugmentInfo]] = {}
        self.by_variant: Dict[str, List[AugmentInfo]] = {}
        self.tier_styles: Dict[Tuple[str, str], AugmentTierStyle] = dict(tier_styles or {})

        self._by_norm_token: Dict[str, List[AugmentInfo]] = {}
        self._by_norm_name: Dict[str, List[AugmentInfo]] = {}
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        self.selectable = [a for a in self.all_augments if a.is_catalog_eligible]
        self.by_uid = {}
        self.by_api_name = {}
        self.by_icon_key = {}
        self.by_trait_api = {}
        self.by_variant = {}
        self._by_norm_token = {}
        self._by_norm_name = {}

        def _append_unique(bucket: Dict[str, List[AugmentInfo]], key: str, aug: AugmentInfo) -> None:
            if not key:
                return
            lst = bucket.setdefault(key, [])
            if aug not in lst:
                lst.append(aug)

        for aug in self.all_augments:
            self.by_uid[aug.uid] = aug
            _append_unique(self.by_api_name, aug.api_name, aug)
            if aug.icon_key:
                _append_unique(self.by_icon_key, aug.icon_key, aug)
            for tapi in aug.trait_api_names:
                _append_unique(self.by_trait_api, tapi, aug)
                short_tapi = re.sub(r"\d+$", "", tapi)
                if short_tapi != tapi:
                    _append_unique(self.by_trait_api, short_tapi, aug)
            if aug.variant_family:
                _append_unique(self.by_variant, aug.variant_family, aug)

            # Normalized token keys (supports DA_*, TFT19_Augment_*, TFT_Augment_*)
            tok = normalize_augment_token(aug.api_name)
            _append_unique(self._by_norm_token, tok, aug)
            tok_no_set = re.sub(r"19", "", tok)
            if tok_no_set and tok_no_set != tok:
                _append_unique(self._by_norm_token, tok_no_set, aug)

            # Exact normalized VI & EN display names
            for nm in (aug.norm_vi, aug.norm_en):
                if nm:
                    _append_unique(self._by_norm_name, nm, aug)
                    compact = nm.replace(" ", "")
                    if compact != nm:
                        _append_unique(self._by_norm_name, compact, aug)

    @classmethod
    def from_lookup(
        cls,
        raw_lookup: Dict[str, Any],
        traits_map: Optional[Dict[str, str]] = None,
        icons_dir: Optional[Path] = None,
    ) -> "AugmentCatalog":
        """Build AugmentCatalog from MetaTFT lookup JSON using exact rarity & curve resolution."""
        tmap = traits_map or {}
        raw_augs = raw_lookup.get("augments") or []

        # Count apiName occurrences up front so duplicate apiNames get deterministic unique uids
        api_counts: Dict[str, int] = {}
        for a in raw_augs:
            api = str(a.get("apiName") or "").strip()
            if api:
                api_counts[api] = api_counts.get(api, 0) + 1

        used_uids: set[str] = set()
        parsed_augs: List[AugmentInfo] = []

        for idx, aug in enumerate(raw_augs):
            api = str(aug.get("apiName") or "").strip()
            name = str(aug.get("name") or aug.get("en_name") or api).strip()
            en_name = str(aug.get("en_name") or name).strip()
            if not name:
                continue

            # Exact rarity from MetaTFT lookup ('Silver' | 'Gold' | 'Prismatic')
            tier = normalize_tier_name(str(aug.get("rarity") or "")) or "Gold"
            rarity_rank = RARITY_TO_RANK.get(tier, 2)

            rounds = [str(r).strip() for r in (aug.get("rounds") or []) if str(r).strip()]
            round_variants = [str(r).strip() for r in (aug.get("roundVariants") or []) if str(r).strip()]

            # Deterministic unique uid even for duplicate Set 19 apiNames
            if api_counts.get(api, 0) <= 1 and api:
                uid = api
            else:
                rslug = "_".join(rounds) if rounds else "any"
                candidate_uid = f"{api}::{tier}::{rslug}"
                if candidate_uid in used_uids:
                    en_slug = re.sub(r"[^a-z0-9+]", "", strip_accents(en_name).lower()) or str(idx)
                    candidate_uid = f"{candidate_uid}::{en_slug}"
                uid = candidate_uid
            while uid in used_uids:
                uid = f"{uid}::{idx}"
            used_uids.add(uid)

            desc_raw = str(aug.get("desc") or "")
            curve_values = dict(aug.get("curveValues") or {})
            curve_table = aug.get("curveTable") if isinstance(aug.get("curveTable"), dict) else None
            attribute_values = aug.get("attributeValues") if isinstance(aug.get("attributeValues"), dict) else None
            clean_desc, rules_note = resolve_augment_desc(
                desc_raw,
                curve_values=curve_values,
                curve_table=curve_table,
                attribute_values=attribute_values,
            )

            tags = [str(t) for t in (aug.get("tags") or []) if t]
            manual_tags = [str(t).strip().lower() for t in (aug.get("manual_tags") or []) if str(t).strip()]
            is_catalog_eligible = "Augment.ExcludeFromCatalog" not in tags

            variant_family = ""
            for t in tags:
                if t.startswith("Augment.Variant."):
                    variant_family = t[len("Augment.Variant."):]
                    break

            icon = str(aug.get("icon") or "").strip()
            icon_key = icon.lower()
            icon_url = CDN_AUGMENT_URL.format(icon=icon_key) if icon_key else ""
            icon_path: Optional[Path] = None
            if icons_dir is not None and icon_key:
                p = icons_dir / f"{icon_key}.png"
                if p.exists() and p.stat().st_size > 200:
                    icon_path = p

            aug_type = str(aug.get("type") or "regular").strip().lower() or "regular"
            trait_api_names = [str(t) for t in (aug.get("associatedTraits") or []) if t]
            traits = [tmap.get(t, tmap.get(re.sub(r"\d+$", "", t), t)) for t in trait_api_names]

            sem = _detect_semantic_flags(
                api_name=api,
                name=name,
                en_name=en_name,
                desc=clean_desc,
                aug_type=aug_type,
                tags=tags,
                manual_tags=manual_tags,
            )

            parsed_augs.append(
                AugmentInfo(
                    api_name=api,
                    name=name,
                    en_name=en_name,
                    desc=clean_desc,
                    traits=traits,
                    tier=tier,
                    uid=uid,
                    rarity_rank=rarity_rank,
                    variant_family=variant_family,
                    desc_raw=desc_raw,
                    rules_note=rules_note,
                    curve_values=curve_values,
                    icon=icon,
                    icon_key=icon_key,
                    icon_url=icon_url,
                    icon_path=icon_path,
                    rounds=rounds,
                    round_variants=round_variants,
                    aug_type=aug_type,
                    trait_api_names=trait_api_names,
                    tags=tags,
                    manual_tags=manual_tags,
                    is_catalog_eligible=is_catalog_eligible,
                    is_hero=sem["is_hero"],
                    hero_champ=sem["hero_champ"],
                    grants_emblem=sem["grants_emblem"],
                    is_reroll=sem["is_reroll"],
                    grants_items=sem["grants_items"],
                    grants_xp=sem["grants_xp"],
                    grants_artifact=sem["grants_artifact"],
                    positioning_tag=sem["positioning_tag"],
                    is_instant_cashout=sem["is_instant_cashout"],
                    is_sustain_combat=sem["is_sustain_combat"],
                    is_delayed_risk=sem["is_delayed_risk"],
                    archetypes=sem["archetypes"],
                    norm_vi=_normalize_ocr_text(name),
                    norm_en=_normalize_ocr_text(en_name),
                )
            )

        # Parse augmentTiers visual styling metadata
        tier_styles: Dict[Tuple[str, str], AugmentTierStyle] = {}
        raw_tiers = raw_lookup.get("augmentTiers") or {}
        if isinstance(raw_tiers, dict):
            for tier_name, sizes_map in raw_tiers.items():
                t_norm = normalize_tier_name(str(tier_name)) or str(tier_name)
                rank = RARITY_TO_RANK.get(t_norm, 2)
                if not isinstance(sizes_map, dict):
                    continue
                for size_key, cfg in sizes_map.items():
                    if not isinstance(cfg, dict):
                        continue
                    tier_styles[(t_norm, str(size_key))] = AugmentTierStyle(
                        tier=t_norm,
                        rarity_rank=rank,
                        size=str(size_key),
                        outer_glow=str(cfg.get("outerGlow") or ""),
                        inner_glow=str(cfg.get("innerGlow") or ""),
                        highlight=str(cfg.get("highlight") or ""),
                        highlight_strength=float(cfg.get("highlightStrength") or 0.0),
                        overlay_url=_cdn_relative_url(cfg.get("overlayUrl")),
                        mask_url=_cdn_relative_url(cfg.get("maskUrl")),
                    )

        return cls(all_augments=parsed_augs, tier_styles=tier_styles)

    def get_tier_style(self, tier: str, size: str = "big") -> Optional[AugmentTierStyle]:
        t_norm = normalize_tier_name(tier) or tier
        return self.tier_styles.get((t_norm, size))

    def _resolve_all_matches(self, raw: str) -> List[AugmentInfo]:
        s = (raw or "").strip()
        if not s:
            return []
        if s in self.by_uid:
            return [self.by_uid[s]]
        if s in self.by_api_name:
            return list(self.by_api_name[s])
        tok = normalize_augment_token(s)
        if tok in self._by_norm_token:
            return list(self._by_norm_token[tok])
        tok_no_set = re.sub(r"19", "", tok)
        if tok_no_set in self._by_norm_token:
            return list(self._by_norm_token[tok_no_set])
        norm_nm = _normalize_ocr_text(s)
        if norm_nm in self._by_norm_name:
            return list(self._by_norm_name[norm_nm])
        compact = norm_nm.replace(" ", "")
        if compact in self._by_norm_name:
            return list(self._by_norm_name[compact])
        return []

    def apply_meta_tiers(self, tier_payload: Dict[str, Any]) -> int:
        """Apply MetaTFT /tft-stat-api/augments_tiers payload onto catalog augments."""
        if not isinstance(tier_payload, dict):
            return 0
        inner = tier_payload.get("content")
        if isinstance(inner, dict) and isinstance(inner.get("content"), dict):
            content = inner["content"]
        elif isinstance(inner, dict) and "tierList" in inner:
            content = inner
        elif "tierList" in tier_payload:
            content = tier_payload
        else:
            return 0

        updated_uids: set[str] = set()
        tier_list = content.get("tierList") or []
        for row in tier_list:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or "").strip().upper()
            if label not in META_TIER_RANK:
                continue
            items = row.get("content") or []
            n = len(items)
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                aid = str(item.get("id") or item.get("apiName") or "").strip()
                if not aid:
                    continue
                rank_pct = round(1.0 - (idx / max(1, n - 1)), 4) if n > 1 else 0.50
                matches = self.by_api_name.get(aid) or self._resolve_all_matches(aid)
                for aug in matches:
                    aug.meta_tier = label
                    aug.meta_rank_pct = rank_pct
                    updated_uids.add(aug.uid)

        tags_map = content.get("tags")
        if isinstance(tags_map, dict):
            for aid, tag_val in tags_map.items():
                if not tag_val:
                    continue
                extra_tags = [t.strip().lower() for t in str(tag_val).split(",") if t.strip()]
                if not extra_tags:
                    continue
                matches = self.by_api_name.get(aid) or self._resolve_all_matches(aid)
                for aug in matches:
                    changed = False
                    for t in extra_tags:
                        if t not in aug.manual_tags:
                            aug.manual_tags.append(t)
                            changed = True
                    if changed:
                        aug.archetypes = _compute_archetypes(
                            aug.manual_tags,
                            aug.tags,
                            aug_type=aug.aug_type,
                            is_hero=aug.is_hero,
                            grants_emblem=aug.grants_emblem,
                            is_reroll=aug.is_reroll,
                            grants_items=aug.grants_items,
                            grants_xp=aug.grants_xp,
                            grants_artifact=aug.grants_artifact,
                            is_sustain_combat=aug.is_sustain_combat,
                            positioning_tag=aug.positioning_tag,
                        )

        return len(updated_uids)

    def resolve(self, raw: str, stage: str = "", tier: str = "") -> Optional[AugmentInfo]:
        """O(1) lookup by uid / apiName / legacy TFT*_Augment_* token / VI or EN name."""
        cands = self._resolve_all_matches(raw)
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]

        tier_norm = normalize_tier_name(tier)
        stage_s = (stage or "").strip()
        raw_tok = normalize_augment_token(raw)

        best: Optional[AugmentInfo] = None
        best_score = -10_000
        for cand in cands:
            sc = 100 if cand.is_catalog_eligible else 0
            if tier_norm and cand.tier == tier_norm:
                sc += 30
            if stage_s:
                if stage_s in cand.rounds:
                    sc += 25
                elif cand.available_at_stage(stage_s):
                    sc += 18
                else:
                    sc -= 12
            if cand.variant_family and normalize_augment_token(cand.variant_family) == raw_tok:
                sc += 4
            if sc > best_score:
                best_score = sc
                best = cand
        return best

    def candidates(
        self,
        stage: str = "",
        tier: str = "",
        selectable_only: bool = True,
    ) -> List[AugmentInfo]:
        """Filter catalog augments by stage availability, rarity tier, and catalog eligibility."""
        pool = self.selectable if selectable_only else self.all_augments
        tier_norm = normalize_tier_name(tier)
        out: List[AugmentInfo] = []
        for aug in pool:
            if tier_norm and aug.tier != tier_norm:
                continue
            if stage and not aug.available_at_stage(stage):
                continue
            out.append(aug)
        return out

    @staticmethod
    def _normalize_lang_hint(lang_hint: str) -> str:
        lh = (lang_hint or "").strip().lower()
        if lh.startswith("en"):
            return "en"
        if lh.startswith("vi"):
            return "vi"
        return ""

    def match_ocr_with_lang(
        self,
        raw_ocr: str,
        stage: str = "",
        tier_hint: str = "",
        min_score: float = 0.62,
        lang_hint: str = "",
    ) -> Tuple[Optional[AugmentInfo], float, str]:
        """Match noisy VI/EN OCR text against selectable augments and return (AugmentInfo, conf, matched_lang).

        `lang_hint`: '' (bilingual), 'en' (English names only), or 'vi' (Vietnamese names only).
        `matched_lang`: 'en', 'vi', or '' (unmatched or identical EN/VI spelling when lang_hint == '').
        """
        q_base = _normalize_ocr_text(raw_ocr, map_six_to_o=False)
        if not q_base or len(q_base) < 3:
            return None, 0.0, ""

        queries = [q_base]
        if "6" in q_base:
            q_six = _normalize_ocr_text(raw_ocr, map_six_to_o=True)
            if q_six and q_six != q_base:
                queries.append(q_six)

        pool = self.selectable or self.all_augments
        if not pool:
            return None, 0.0, ""

        lh = self._normalize_lang_hint(lang_hint)
        tier_norm = normalize_tier_name(tier_hint)
        stage_s = (stage or "").strip()
        eff_min_score = float(min_score)
        short_min_score = max(eff_min_score, 0.72)

        best_aug: Optional[AugmentInfo] = None
        best_rank = -1.0
        best_text_sim = 0.0
        best_lang = ""

        for aug in pool:
            if lh == "en":
                cand_targets: Tuple[Tuple[str, str], ...] = (("en", aug.norm_en),)
            elif lh == "vi":
                cand_targets = (("vi", aug.norm_vi),)
            else:
                cand_targets = (("vi", aug.norm_vi), ("en", aug.norm_en))

            sim = 0.0
            sim_by_lang: Dict[str, float] = {}
            for q in queries:
                q_len = len(q)
                q_words = {w for w in q.split() if len(w) >= 3}
                for t_lang, target in cand_targets:
                    if not target:
                        continue
                    t_len = len(target)
                    sc = _soft_similarity(q, target)
                    # Strict length-ratio substring guard: only boost when len(q)>=6 & len(q)/len(target)>=0.58
                    if q_len >= 6 and t_len > 0 and q in target and (q_len / t_len) >= 0.58:
                        sc = max(sc, 0.86 + 0.08 * (q_len / t_len))
                    elif t_len >= 6 and q_len > 0 and target in q and (t_len / q_len) >= 0.58:
                        sc = max(sc, 0.84 + 0.08 * (t_len / q_len))

                    # Penalize severe length mismatch so short OCR garbage cannot hijack long names (or vice versa)
                    len_ratio = min(q_len, t_len) / float(max(1, max(q_len, t_len)))
                    if len_ratio < 0.52:
                        sc *= max(0.35, len_ratio / 0.52)

                    # Short-target guard (len <= 9): require >= 0.72 or exact >=3-char word overlap
                    if t_len <= 9 and sc < short_min_score:
                        t_words = {w for w in target.split() if len(w) >= 3}
                        if not (q_words and t_words and (q_words & t_words)):
                            continue

                    if sc > sim_by_lang.get(t_lang, 0.0):
                        sim_by_lang[t_lang] = sc
                    if sc > sim:
                        sim = sc

            if sim < eff_min_score:
                continue

            if lh:
                cand_lang = lh
            else:
                vi_s = sim_by_lang.get("vi", 0.0)
                en_s = sim_by_lang.get("en", 0.0)
                if abs(en_s - vi_s) <= 1e-6:
                    cand_lang = ""
                elif en_s > vi_s:
                    cand_lang = "en"
                else:
                    cand_lang = "vi"

            rank_sc = sim
            if stage_s:
                rank_sc += 0.04 if aug.available_at_stage(stage_s) else -0.04
            if tier_norm:
                rank_sc += 0.04 if aug.tier == tier_norm else -0.04

            if rank_sc > best_rank or (abs(rank_sc - best_rank) < 1e-6 and sim > best_text_sim):
                best_rank = rank_sc
                best_text_sim = sim
                best_aug = aug
                best_lang = cand_lang

        if best_aug is None:
            return None, 0.0, ""
        return best_aug, round(min(1.0, best_text_sim), 3), best_lang

    def match_ocr(
        self,
        raw_ocr: str,
        stage: str = "",
        tier_hint: str = "",
        min_score: float = 0.62,
        lang_hint: str = "",
    ) -> Tuple[Optional[AugmentInfo], float]:
        """Match noisy VI/EN OCR text against selectable augments with Roman numeral, language & stage/tier disambiguation."""
        aug, score, _lang = self.match_ocr_with_lang(
            raw_ocr,
            stage=stage,
            tier_hint=tier_hint,
            min_score=min_score,
            lang_hint=lang_hint,
        )
        return aug, score
