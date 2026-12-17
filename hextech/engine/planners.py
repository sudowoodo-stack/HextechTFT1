"""Tactical & Strategic Planners: Augments, Directives, Leveling, Items, Armory, Duplicator, Roll, Carousel, Scout7, Flex Comp, Artifacts, MetaTFT Positioning."""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    CRAFT_RECIPES,
    ITEM_ROLE_MAP,
    ITEM_TO_RECIPE,
    ITEM_VI_NAMES,
    ORNN_ARTIFACTS,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from ..data.metatft_sync import AugmentInfo, MetaComp, MetaTFTDatabase, assign_unique_board_slots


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


def is_board_stabilized(
    state_dict: Dict[str, Any],
    target_comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    overall_win_chance: float = 50.0,
) -> bool:
    """Detect whether the current board has stabilized enough to stop rolling and push the next level."""
    if target_comp is None or not state_dict:
        return False
    board = state_dict.get("board") or {}
    bench = state_dict.get("bench") or {}
    if not board:
        return False

    level = max(1, int(state_dict.get("level") or 1))
    hp = int(state_dict.get("hp") or 100)
    ps = (target_comp.play_style or "Fast 8").lower()

    def _cost(ck: str) -> int:
        ch = db.champions.get(ck)
        return int(ch.cost) if ch else 1

    # Collect max star per unit across board (and bench for slow-roll 3★ check)
    board_units = list(board.values())
    board_max_star: Dict[str, int] = {}
    for u in board_units:
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            board_max_star[uk] = max(board_max_star.get(uk, 0), int(u.get("star", 1)))

    all_max_star = dict(board_max_star)
    for u in bench.values():
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            all_max_star[uk] = max(all_max_star.get(uk, 0), int(u.get("star", 1)))

    # Slow-roll comps (lvl 5 / 6 / 7): stabilized iff primary <=3g target carries reached 3★
    is_slow_roll = any(f"lvl {tl}" in ps or f"lv{tl}" in ps for tl in (5, 6, 7))
    if is_slow_roll:
        primary_carries: List[str] = [
            normalize_champ_key(c)
            for c in (target_comp.stars or [])
            if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
        ][:2]
        if not primary_carries:
            item_carries = [
                normalize_champ_key(k)
                for k in (target_comp.items or {}).keys()
                if normalize_champ_key(k) and _cost(normalize_champ_key(k)) <= 3
            ]
            primary_carries = item_carries[:2]
        if not primary_carries:
            low_champs = [
                normalize_champ_key(c)
                for c in (target_comp.champs or [])
                if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
            ]
            low_champs.sort(key=_cost, reverse=True)
            primary_carries = low_champs[:2]
        if not primary_carries:
            return False
        return all(all_max_star.get(ck, 0) >= 3 for ck in primary_carries)

    # Fast 8 / Fast 9 / Standard comps: stabilized only at Lv8+
    if level < 8:
        return False

    item_carry_keys: List[str] = []
    for k in (target_comp.items or {}).keys():
        nk = normalize_champ_key(k)
        if nk and nk not in item_carry_keys:
            item_carry_keys.append(nk)
    item_carry_keys.sort(key=_cost, reverse=True)
    core_carries: List[str] = item_carry_keys[:2]
    if len(core_carries) < 2:
        cand_le4 = [
            normalize_champ_key(c)
            for c in (target_comp.champs or [])
            if normalize_champ_key(c) and normalize_champ_key(c) not in core_carries and _cost(normalize_champ_key(c)) <= 4
        ]
        cand_le4.sort(key=_cost, reverse=True)
        for ck in cand_le4:
            core_carries.append(ck)
            if len(core_carries) >= 2:
                break
    if not core_carries:
        all_c = [normalize_champ_key(c) for c in (target_comp.champs or []) if normalize_champ_key(c)]
        all_c.sort(key=_cost, reverse=True)
        core_carries = all_c[:2]

    carries_2star = sum(1 for ck in core_carries if board_max_star.get(ck, 0) >= 2)
    board_2star_ratio = sum(1 for u in board_units if int(u.get("star", 1)) >= 2) / float(max(1, len(board_units)))
    target_set = {normalize_champ_key(c) for c in (target_comp.champs or []) if c}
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
def _canonical_token(raw: str) -> str:
    """Normalize VI/EN/Riot DA_* / TFT19_Augment_* identifiers into a canonical matching token."""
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
    xp_cost: int = 4                     # 3 for DA_UpwardMobility
    xp_bonus_per_buy: int = 0            # 2 for DA_LevelUp
    free_roll_each_round: bool = False
    lower_roll_floor: bool = False
    pandora_items: bool = False
    protect_right_bench_slots: int = 0   # 3 for DA_PandorasBench
    slam_all_items: bool = False         # True for DA_Slammin / DA_SlamminPlus
    salvage_bin: bool = False            # True for DA_SalvageBin / DA_SalvageBinPlus
    lucky_gloves: bool = False
    thief_gloves_priority: bool = False  # True for DA_LuckyGloves*
    lock_board_units: bool = False       # True for DA_NoScoutNoPivot
    double_trouble: bool = False         # True for DA_DoubleTrouble
    golden_egg_active: bool = False      # True for DA_GoldenEgg
    bonus_team_size: int = 0
    hero_augment_champ: str = ""         # e.g. 'annie'|'elise'|'kennen'|'lillia'|'olaf'|'renekton'|'sett'
    granted_emblem_traits: List[str] = field(default_factory=list)

    @classmethod
    def from_augments(
        cls,
        picked: List[str],
        equipped_items: Optional[Any] = None,
        db: Optional[MetaTFTDatabase] = None,
    ) -> "AugmentDirectives":
        d = cls()
        # 1) Count equipped Tactician's Crown / Cape / Shield (+1 team size each)
        tactician_keys = {"tacticianscrown", "tacticianscape", "tacticiansshield"}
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
            toks: Set[str] = {t for t in (_canonical_token(raw_s),) if t}
            if aug is not None:
                for cand_s in (aug.api_name, aug.name, aug.en_name):
                    ct = _canonical_token(cand_s)
                    if ct:
                        toks.add(ct)
            dedup_id = api_low or (min(toks) if toks else raw_low)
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
            elif toks & {"clutteredmind", "buabon"}:
                d.bench_mode = "cluttered"
            if toks & {"pandorasbench", "hangchopandora"}:
                d.protect_right_bench_slots = 3

            # XP / Leveling rules
            if toks & {"upwardmobility", "daynhanhtiendo"}:
                d.xp_cost = 3
                d.fast_level = True
            if toks & {"levelup", "thangcap"}:
                d.xp_bonus_per_buy = 2
                d.fast_level = True
            if toks & {"patientstudy", "kiennhanhoctap"}:
                d.fast_level = True

            # Roll rules
            if toks & {"tradesector", "tradesector+", "khugiaodich", "khugiaodich+", "prismaticticket", "vekimcuong"}:
                d.free_roll_each_round = True
            if toks & {"shoppingspree", "tindomuasam", "prismaticticket", "vekimcuong", "goldenticket"}:
                d.lower_roll_floor = True

            # Item rules
            if any(t.startswith(("pandorasitems", "trangbipandora")) for t in toks):
                d.pandora_items = True
            if any(t.startswith(("slammin", "hadovan")) for t in toks):
                d.slam_all_items = True
            if any(t.startswith(("salvagebin", "nhamaytaiche")) for t in toks):
                d.salvage_bin = True
            if any(t.startswith(("luckygloves", "donidonggiay")) for t in toks):
                d.lucky_gloves = True
                d.thief_gloves_priority = True

            # Board / Strategy rules
            if toks & {"noscoutnopivot", "nhammatchoibua"}:
                d.lock_board_units = True
            if toks & {"doubletrouble", "capdoihoancanh"}:
                d.double_trouble = True
            if toks & {"goldenegg", "thegoldenegg", "rongdetrungvang"}:
                d.golden_egg_active = True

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

            # Granted emblem traits
            if aug is not None and aug.traits:
                is_emb = bool(getattr(aug, "grants_emblem", False)) or any(
                    k in (api_low + " " + strip_accents(aug.name).lower() + " " + strip_accents(aug.en_name).lower())
                    for k in ("crest", "crown", "emblem", "an ", "huy hieu", "vuong mien")
                )
                if is_emb and not (toks & {"cursedcrown", "vuongmienhachoa", "tacticianscrown"}):
                    for tr in aug.traits:
                        if tr and tr not in emblem_traits_seen:
                            emblem_traits_seen.add(tr)
                            d.granted_emblem_traits.append(tr)

        d.interest_cap = 0 if no_interest else max_interest
        return d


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


class AugmentAdvisor:
    """Challenger 5-Factor Augment Evaluator + Empirical Option-Value EV Reroll Optimizer (Set 19)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self._norm_index: List[Tuple[str, str, Set[str], AugmentInfo]] = []
        self.rebuild_index()

    def rebuild_index(self) -> None:
        idx: List[Tuple[str, str, Set[str], AugmentInfo]] = []
        for a in self.db.augments:
            vi_n = _normalize_roman_ocr(a.name)
            en_n = _normalize_roman_ocr(a.en_name)
            toks = {t for t in (_canonical_token(a.api_name), _canonical_token(a.name), _canonical_token(a.en_name)) if t}
            idx.append((vi_n, en_n, toks, a))
        self._norm_index = idx

    def _ensure_index(self) -> None:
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
        if getattr(aug, "grants_emblem", False):
            return True
        comb = strip_accents(f"{aug.api_name} {aug.name} {aug.en_name}").lower()
        if "cursedcrown" in comb or "vuong mien hac hoa" in comb or "tacticianscrown" in comb:
            return False
        return any(k in comb for k in ("crest", "crown", "emblem", "an ", "huy hieu", "vuong mien"))

    def match_augment(
        self,
        raw_ocr: str,
        stage: str = "",
        tier_hint: str = "",
    ) -> Tuple[Optional[AugmentInfo], float]:
        """Match raw OCR augment title to Set 19 AugmentInfo (delegates to Builder A's catalog when available)."""
        raw_s = str(raw_ocr or "").strip()
        if not raw_s:
            return None, 0.0

        catalog = getattr(self.db, "augment_catalog", None)
        if catalog is not None and callable(getattr(catalog, "match_ocr", None)):
            try:
                res = catalog.match_ocr(raw_s, stage=stage, tier_hint=tier_hint)
                if isinstance(res, tuple) and len(res) == 2:
                    return res[0], round(float(res[1] or 0.0), 3)
            except TypeError:
                try:
                    res = catalog.match_ocr(raw_s, stage, tier_hint)
                    if isinstance(res, tuple) and len(res) == 2:
                        return res[0], round(float(res[1] or 0.0), 3)
                except Exception:
                    pass
            except Exception:
                pass

        self._ensure_index()
        q = _normalize_roman_ocr(raw_s)
        if not q or len(q) < 3 or not self._norm_index:
            return None, 0.0

        q_tok = _canonical_token(raw_s)
        st_b = _stage_bucket(stage) if stage else ""
        tier_low = (tier_hint or "").strip().lower()

        best_aug: Optional[AugmentInfo] = None
        best_score = 0.0

        for vi_n, en_n, toks, aug in self._norm_index:
            if self._is_excluded_augment(aug):
                continue
            if q == vi_n or q == en_n or (q_tok and q_tok in toks):
                sc = 0.96
            else:
                s1 = difflib.SequenceMatcher(None, q, vi_n).ratio() if vi_n else 0.0
                s2 = difflib.SequenceMatcher(None, q, en_n).ratio() if en_n else 0.0
                sc = max(s1, s2)
                # Strict length-ratio substring guard: len(q) >= 6 and len(q)/len(target) >= 0.58
                if len(q) >= 6:
                    if vi_n and q in vi_n and (len(q) / float(len(vi_n))) >= 0.58:
                        sc = max(sc, 0.84 + 0.12 * (len(q) / float(len(vi_n))))
                    if en_n and q in en_n and (len(q) / float(len(en_n))) >= 0.58:
                        sc = max(sc, 0.84 + 0.12 * (len(q) / float(len(en_n))))

            # Stage & rarity disambiguation
            aug_rounds = getattr(aug, "rounds", None) or []
            if st_b and aug_rounds:
                sc += 0.03 if st_b in aug_rounds else -0.035
            if tier_low and aug.tier:
                sc += 0.03 if aug.tier.lower() == tier_low else -0.03

            sc = min(1.0, sc)
            if sc > best_score:
                best_score = sc
                best_aug = aug

        return (best_aug, round(best_score, 3)) if best_score >= 0.48 else (None, 0.0)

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
            }

        arch = self._infer_archetypes(aug)
        categories = self._vi_categories(aug, arch)
        aug_toks = self._aug_tokens(aug)
        dl = strip_accents(f"{aug.name} {aug.en_name} {aug.desc}").lower()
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
        # Factor 1: F_meta (Live MetaTFT tier/rank/avg_place + stage curve)
        # ------------------------------------------------------------------
        meta_tier = str(getattr(aug, "meta_tier", "") or "").upper().strip()
        stage_avg_map = getattr(aug, "stage_avg", None)
        eff_avg: Optional[float] = None
        if isinstance(stage_avg_map, dict) and stage_avg_map.get(stage_b) is not None:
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
            matched_grade = ""
            if isinstance(comp_augs, dict) and comp_augs:
                for k_ca, g_ca in comp_augs.items():
                    if (
                        k_ca == aug.api_name
                        or k_ca == getattr(aug, "uid", "")
                        or (_canonical_token(k_ca) and _canonical_token(k_ca) in aug_toks)
                    ):
                        matched_grade = str(g_ca or "").upper().strip()
                        break
            if matched_grade in ("S+", "S"):
                _add(16.0, f"Lõi tủ MetaTFT [{matched_grade}] của bài {target_comp.title}")
            elif matched_grade == "A":
                _add(10.5, f"Rất hợp bài {target_comp.title} (MetaTFT [A])")
            else:
                rec_augs = getattr(target_comp, "recommended_augments", None) or []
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
            picked_tokens_all |= self._aug_tokens(pi)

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
        is_off_comp_trait = bool(aug_traits_norm) and bool(target_comp is not None) and not bool(aug_traits_norm & comp_traits_norm)
        is_off_comp_hero = bool(is_hero and hero_ck and (target_comp is None or hero_ck not in {normalize_champ_key(c) for c in (target_comp.champs or [])}))
        if (
            comp_selector is not None
            and st_num <= 3
            and (is_off_comp_trait or is_off_comp_hero)
            and not directives.lock_board_units
            and not directives.hero_augment_champ
        ):
            piv = comp_selector.evaluate_augment_pivot(aug, target_comp, ctx)
            if piv is not None:
                alt_comp, piv_bonus, piv_reason = piv
                pivot_comp_title = alt_comp.title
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
            rar_low = (modal_rarity or "").strip().lower()
            for a in self.db.augments:
                if self._is_excluded_augment(a):
                    continue
                if rar_low and a.tier and a.tier.lower() != rar_low:
                    continue
                a_rounds = getattr(a, "rounds", None) or []
                if a_rounds and stage_b not in a_rounds:
                    continue
                cands.append(a)

        pool_scores: List[float] = []
        for a in cands:
            api_k = (a.api_name or _canonical_token(a.name)).lower()
            if api_k in exclude_apis:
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
            pool_scores.append(float(sc["score"]))

        if len(pool_scores) < 6:
            return [46.0, 52.0, 56.0, 60.0, 63.0, 66.0, 69.0, 72.0, 75.0, 78.0, 82.0, 86.0, 91.0]
        return pool_scores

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
            (str(c.get("api_name") or _canonical_token(c.get("name", ""))).lower())
            for c in choices
            if c.get("api_name") or c.get("name")
        }
        for pi in picked_infos:
            exclude_apis.add((pi.api_name or _canonical_token(pi.name)).lower())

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
            and float(c["score"]) < 74.0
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
        )

        choices: List[Dict[str, Any]] = []
        for idx, raw in enumerate(raw_titles[:3]):
            t_hint = card_tiers[idx] if (card_tiers and idx < len(card_tiers)) else ""
            aug, conf = self.match_augment(raw, stage=eff_ctx.stage, tier_hint=t_hint)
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
            else:
                c["action"] = "reroll"
                c["badge"] = "↻ NÊN ĐỔI Ô NÀY"

        return {
            "stage": eff_ctx.stage,
            "hp": eff_ctx.hp,
            "gold": eff_ctx.gold,
            "picked_augments": list(eff_ctx.picked_augments),
            "comp_title": target_comp.title if target_comp else "",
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
            )
        else:
            eff_ctx = AugmentContext(stage=eff_stage)

        picked_infos = self.resolve_picked_augments(eff_ctx.picked_augments)
        picked_apis = {(p.api_name or _canonical_token(p.name)).lower() for p in picked_infos}
        directives = AugmentDirectives.from_augments(
            eff_ctx.picked_augments,
            equipped_items=eff_ctx.equipped_counts,
            db=self.db,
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
            row["already_picked"] = ((aug.api_name or _canonical_token(aug.name)).lower() in picked_apis)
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
    ) -> Tuple[bool, str]:
        d = directives or AugmentDirectives()
        xp_cost = max(1, int(getattr(d, "xp_cost", 4) or 4))
        xp_gain = 4 + max(0, int(getattr(d, "xp_bonus_per_buy", 0) or 0))
        if (max_xp == 0 and cur_xp == 0 and level >= 10) or level >= 10 or gold < xp_cost:
            return False, ""
        s_num, r_num = parse_stage(stage) or (2, 1)
        ps = (play_style or "Fast 8").lower()
        cap = d.interest_cap
        # Invested+ / Invested++: preserve 80g free-roll gold cap on surplus XP pushes while healthy (hp > 45)
        free_roll_cap = int(getattr(d, "free_roll_gold_cap", 0) or 0)
        eco_cap = max(cap, free_roll_cap) if (free_roll_cap > cap and hp > 45 and cap > 0) else cap

        # No-interest augments (Hustler / Going Long) -> pump XP aggressively until Lv8 or stabilized
        if cap == 0 and gold >= xp_cost and (level < 8 or board_stabilized):
            return True, f"Lõi không lợi tức ({gold}g) -> đẩy XP lên Lv{level + 1}"

        # Slow Roll comps: protect interest floor at target reroll level, push next level once stabilized or at Stage 5+
        for target_lvl in (5, 6, 7):
            if f"lvl {target_lvl}" in ps or f"lv{target_lvl}" in ps:
                if board_stabilized and level < 9 and gold >= eco_cap + xp_cost:
                    return True, f"Đội hình Lv{level} đã ổn định (2★ carry) → đẩy Cấp {level + 1}!"
                if level < target_lvl and gold >= eco_cap + xp_cost:
                    return True, f"Dư lãi ({gold}g) -> đẩy lên mốc Slow Roll Lv{target_lvl}"
                if s_num >= 5 and gold >= eco_cap + xp_cost:
                    return True, f"Cuối trận (Vòng {s_num}+) dư lãi ({gold}g) -> đẩy XP lên Lv{level + 1}"
                return False, ""

        # Pre-level 2-3 (1 buy away from Lv5, preserving interest; skip on >=3 loss streak to maximize 50g eco!)
        if (
            (s_num, r_num) == (2, 3)
            and level == 4
            and 0 < (max_xp - cur_xp) <= xp_gain
            and gold >= 14
            and streak > -3
            and not breaks_interest(gold, xp_cost, cap)
        ):
            return True, "Pre-level 2-3 đón shop Lv5"

        # Win-Streak Tempo Push (streak >= 3): aggressively push Lv5 at 2-5 or Lv6 at 3-1 to protect win streak gold!
        if streak >= 3 and hp >= 75:
            if (s_num, r_num) == (2, 5) and level < 5 and gold >= 12:
                return True, f"Chuỗi thắng +{streak} -> đẩy Cấp 5 giữ chuỗi!"
            if (s_num, r_num) == (3, 1) and level < 6 and gold >= 24:
                return True, f"Chuỗi thắng +{streak} -> đẩy sớm Cấp 6 (3-1) bảo vệ chuỗi!"

        # Zero-waste partial-XP guard: never break interest on partial XP that cannot reach the next level (unless low HP)
        if max_xp > 0 and (max_xp - cur_xp) > xp_gain:
            buys_to_lvl = (max_xp - cur_xp + xp_gain - 1) // xp_gain
            gold_to_lvl = buys_to_lvl * xp_cost
            if gold < gold_to_lvl and breaks_interest(gold, xp_cost, cap) and hp > 40 and cap > 0:
                return False, ""

        # Stabilized board Lv8 (or lower) -> push next level cleanly with excess eco gold
        if board_stabilized and level < 9 and gold >= eco_cap + xp_cost:
            return True, f"Đội hình Lv{level} đã ổn định (2★ carry) → đẩy Cấp {level + 1}!"

        # Standard / Fast 8 / Fast 9 breakpoints
        if (s_num, r_num) >= (2, 1) and level < 4 and gold >= 8:
            return True, "Lộ trình chuẩn 2-1 -> lên Cấp 4"
        if (s_num, r_num) >= (2, 5) and level < 5 and gold >= 12:
            return True, "Lộ trình chuẩn 2-5 -> lên Cấp 5"
        if (s_num, r_num) >= (3, 2) and level < 6 and gold >= 24:
            return True, "Lộ trình chuẩn 3-2 -> lên Cấp 6"
        if (s_num, r_num) >= (4, 1) and level < 7 and gold >= 28:
            return True, "Lộ trình Fast 8 -> lên Cấp 7"
        if (s_num, r_num) >= (4, 2) and level < 8 and gold >= 32:
            return True, "Lộ trình Fast 8 (4-2) -> lên Cấp 8 xả bài"
        surplus_floor = eco_cap + (xp_cost if (not d.fast_level or eco_cap > cap) else 0)
        if cap > 0 and gold >= surplus_floor and level < (9 if "9" in ps else 8):
            return True, f"Dư lãi ({gold}g > {eco_cap}g) -> mua XP ({xp_cost}g) lên Lv{level + 1}"
        if hp <= 30 and level == 7 and gold >= 24:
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
    ) -> Tuple[bool, str]:
        if has_unbought_target_in_shop or gold < 2:
            return False, ""
        # Prevent wasteful rolling onto a full 9/9 bench unless emergency all-in
        if bench_full and hp > 25:
            return False, ""
        d = directives or AugmentDirectives()
        s_num, r_num = parse_stage(stage) or (2, 1)
        ps = (play_style or "Fast 8").lower()
        floor = 0 if d.interest_cap == 0 else max(20, d.interest_cap - (10 if d.lower_roll_floor else 0))

        # Stabilized board below Lv9 -> stop rolling so eco pushes Lv9!
        if board_stabilized and level < 9 and hp > 32:
            return False, ""

        # Emergency All-In
        if (s_num >= 4 and hp <= 30) or (s_num >= 3 and hp <= 15):
            if gold >= 4:
                return True, f"Xả vàng All-in cứu máu (HP {hp})"

        # Slow Roll comps
        for target_lvl in (5, 6, 7):
            if f"lvl {target_lvl}" in ps and level == target_lvl and gold >= floor + 2:
                return True, f"Slow Roll giữ lãi {floor}g ở Lv{target_lvl}"

        # Fast 8 Roll-Down
        if level == 8 and ((s_num, r_num) >= (4, 2) or hp <= 45) and gold >= 22:
            return True, "Fast 8 Roll-Down tìm Carry 4-5v 2★"
        if level >= 9:
            if board_stabilized and hp >= 45 and s_num < 6:
                if gold >= floor + 2:
                    return True, f"Roll dư lãi nâng Carry 5v ở Lv{level}"
                return False, ""
            if gold >= 20:
                return True, f"Roll nâng Carry 5v ở Lv{level}"
        if level >= 8 and gold >= floor + 2:
            return True, f"Roll giữ lãi ở Lv{level}"
        return False, ""


# ---------------------------------------------------------------------------
# 4. Item Craft, Armory, Carousel & Artifact Planners
# ---------------------------------------------------------------------------
class ItemCraftPlanner:
    """Recommends & plans BIS item crafting and tempo slamming (zero-duplicate equipped subtraction)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def get_item_craft_advice(
        self,
        item_bench: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        owned_board_champs: Optional[List[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Return structured item craft recommendations for the Liquid Glass top-left HUD."""
        equipped = Counter(equipped_counts or {})
        comp_items = target_comp.items if target_comp else {}
        owned_set = set(owned_board_champs or [])

        # Gather available components & completed items on bench
        bench_comps: List[str] = []
        bench_completed: List[str] = []
        for it in item_bench:
            k = normalize_item_key(it.get("key", ""))
            if not k or k in CONSUMABLE_KEYS:
                continue
            if k in BASE_COMPONENTS_VI:
                bench_comps.append(k)
            else:
                bench_completed.append(k)

        advice: List[Dict[str, Any]] = []
        used_comp_indices: set[int] = set()
        used_completed_indices: set[int] = set()

        # 1) Already completed BIS items on bench -> suggest equipping immediately
        for ci, ik in enumerate(bench_completed):
            for ck, bis_list in comp_items.items():
                if ik in [normalize_item_key(x) for x in bis_list]:
                    if equipped[ik] < 2:
                        equipped[ik] += 1
                        used_completed_indices.add(ci)
                        ch = self.db.champions.get(ck)
                        cname = ch.name if ch else ck.title()
                        tag = "BIS" if ck in owned_set else "TẠM GIỮ"
                        advice.append({
                            "champ_key": ck,
                            "champ_name": cname,
                            "item_key": ik,
                            "item_name": ITEM_VI_NAMES.get(ik, ik),
                            "components": [],
                            "tag": tag,
                            "priority": 100,
                        })
                        break

        # 2) Craftable BIS items from pairs of components on bench
        for ck, bis_list in comp_items.items():
            for raw_item in bis_list:
                ik = normalize_item_key(raw_item)
                if equipped[ik] >= 2:
                    continue
                recipe = ITEM_TO_RECIPE.get(ik)
                if not recipe:
                    continue
                c1, c2 = recipe
                idx1 = next((i for i, k in enumerate(bench_comps) if k == c1 and i not in used_comp_indices), None)
                if idx1 is None:
                    continue
                idx2 = next((i for i, k in enumerate(bench_comps) if k == c2 and i != idx1 and i not in used_comp_indices), None)
                if idx2 is None:
                    continue
                used_comp_indices.add(idx1)
                used_comp_indices.add(idx2)
                equipped[ik] += 1
                ch = self.db.champions.get(ck)
                cname = ch.name if ch else ck.title()
                advice.append({
                    "champ_key": ck,
                    "champ_name": cname,
                    "item_key": ik,
                    "item_name": ITEM_VI_NAMES.get(ik, ik),
                    "components": [c1, c2],
                    "tag": "GHÉP BIS" if ck in owned_set else "GIỮ ĐỒ",
                    "priority": 90,
                })

        # 2b) Unmapped completed items on bench (e.g. Carousel / Anvil / Orbs) -> equip on best role-matching board unit
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}
        skip_equip_keys = {"tacticianscrown", "tacticianscape", "tacticiansshield"}
        comp_champ_set = set(target_comp.champs) if target_comp else set()
        known_board = [ck for ck in (owned_board_champs or []) if ck and ck != "unknown"]
        for ci, ik in enumerate(bench_completed):
            if ci in used_completed_indices:
                continue
            if ik in skip_equip_keys or "anvil" in ik or "tomeoftraits" in ik:
                continue
            role = ITEM_ROLE_MAP.get(ik) or artifact_roles.get(ik) or "flex"
            best_ck = ""
            best_score = -1
            for ck in known_board:
                ch = self.db.champions.get(ck)
                u_role = ch.role if ch else "ad"
                cost = int(ch.cost) if ch else 1
                sc = cost * 3 + (20 if ck in comp_champ_set else 0)
                if role == "tank":
                    sc += 30 if u_role == "tank" else (15 if u_role == "bruiser" else 0)
                elif role == "ap":
                    sc += 30 if u_role == "ap" else 0
                elif role == "ad":
                    sc += 30 if u_role == "ad" else (15 if u_role == "bruiser" else 0)
                elif role == "bruiser":
                    sc += 30 if u_role == "bruiser" else (15 if u_role in ("tank", "ad") else 0)
                else:
                    sc += 10
                if sc > best_score:
                    best_score = sc
                    best_ck = ck
            if best_ck:
                ch = self.db.champions.get(best_ck)
                cname = ch.name if ch else best_ck.title()
            else:
                cname = {"tank": "Tank trên sân", "ap": "Carry Phép trên sân", "ad": "Carry STVL trên sân", "bruiser": "Đấu Sĩ trên sân"}.get(role, "Tướng trên sân")
            equipped[ik] += 1
            advice.append({
                "champ_key": best_ck,
                "champ_name": cname,
                "item_key": ik,
                "item_name": ITEM_VI_NAMES.get(ik, ik),
                "components": [],
                "tag": "LẮP ĐỒ",
                "priority": 74,
            })

        # 3) Role-based Tempo Slam fallback if >= 2 unused components remain
        rem_comps = [k for i, k in enumerate(bench_comps) if i not in used_comp_indices]
        used_rem: set[int] = set()
        if len(rem_comps) >= 2 and len(advice) < 3:
            for i in range(len(rem_comps)):
                if i in used_rem:
                    continue
                for j in range(i + 1, len(rem_comps)):
                    if j in used_rem:
                        continue
                    pair = tuple(sorted((rem_comps[i], rem_comps[j])))
                    rec = CRAFT_RECIPES.get(pair)
                    if not rec:
                        continue
                    ik, vi_name, role = rec
                    if equipped[ik] >= 2:
                        continue
                    used_rem.add(i)
                    used_rem.add(j)
                    equipped[ik] += 1
                    role_label = {"tank": "Tank trên sân", "ap": "Carry Phép tạm", "ad": "Carry STVL tạm"}.get(role, "Tướng giữ đồ")
                    advice.append({
                        "champ_key": "",
                        "champ_name": role_label,
                        "item_key": ik,
                        "item_name": vi_name,
                        "components": [pair[0], pair[1]],
                        "tag": "GIỮ MÁU",
                        "priority": 65,
                    })
                    break
                if len(advice) >= 3:
                    break

        advice.sort(key=lambda a: a["priority"], reverse=True)
        return advice[:4]

    def score_armory_choices(
        self,
        armory_items: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Score 3-5 Armory options ('★ CHỌN MÓN NÀY' / '✓ DÙNG TỐT' / '✕ BỎ QUA'), preserving slot_idx/rect/click_pt."""
        equipped = Counter(equipped_counts or {})
        bis_counter: Counter[str] = Counter()
        needed_comps: Counter[str] = Counter()
        comp_trait_tokens: set[str] = set()
        comp_traits_lower: set[str] = set()
        top_carry_roles: set[str] = set()
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}

        if target_comp:
            for items in target_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if equipped[ik] > 0:
                        continue
                    bis_counter[ik] += 1
                    rec = ITEM_TO_RECIPE.get(ik)
                    if rec:
                        needed_comps[rec[0]] += 1
                        needed_comps[rec[1]] += 1

            # Build normalized trait tokens (both VI display names & EN/API names) for Emblem matching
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

        def _matches_emblem_trait(ik: str, entry: Dict[str, Any]) -> bool:
            if not comp_trait_tokens and not comp_traits_lower:
                return False
            db_it = (getattr(self.db, "items_map", None) or {}).get(ik) or {}
            haystacks = [
                ik,
                re.sub(r"[^a-z0-9]", "", strip_accents(str(entry.get("name", ""))).lower()),
                re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("name", ""))).lower()),
                re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("en_name", ""))).lower()),
            ]
            for tok in comp_trait_tokens:
                if any(tok in h for h in haystacks if h):
                    return True
            raw_names = [
                strip_accents(str(entry.get("name", ""))).lower(),
                strip_accents(str(db_it.get("name", ""))).lower(),
                strip_accents(str(db_it.get("en_name", ""))).lower(),
            ]
            return any(t in rn for t in comp_traits_lower if len(t) >= 3 for rn in raw_names if rn)

        bench_set = set(bench_components)
        scored: List[Dict[str, Any]] = []
        for idx, entry in enumerate(armory_items):
            ik = normalize_item_key(entry.get("key", ""))
            score = 50.0
            reason = "Đồ phụ ít khớp bài"
            if ik in bis_counter:
                score = 94.0
                reason = "Chuẩn BIS đội hình"
            elif "emblem" in ik and target_comp is not None and _matches_emblem_trait(ik, entry):
                score = 93.0
                reason = "Ấn tộc/hệ chuẩn đội hình!"
            elif ik in artifact_roles and target_comp is not None and artifact_roles[ik] in top_carry_roles:
                score = 88.0
                reason = f"Tạo Tác Ornn hợp Carry ({artifact_roles[ik].upper()})"
            elif ik in BASE_COMPONENTS_VI:
                # Check if crafts an immediate BIS with a bench component
                immediate = False
                for bc in bench_set:
                    pair = tuple(sorted((ik, bc)))
                    rec = CRAFT_RECIPES.get(pair)
                    if rec and rec[0] in bis_counter:
                        immediate = True
                        score = 92.0
                        reason = f"Ghép ngay {rec[1]}"
                        break
                if not immediate and needed_comps[ik] > 0:
                    score = 72.0 + min(15.0, needed_comps[ik] * 5.0)
                    reason = "Mảnh BIS còn thiếu"
            elif equipped[ik] > 0:
                score = 32.0
                reason = f"Đã có trên sân (x{equipped[ik]})"
            elif ik in artifact_roles:
                score = 70.0
                reason = "Tạo Tác Ornn đa dụng mạnh"
            elif ik in ITEM_ROLE_MAP:
                score = 68.0
                reason = "Đồ hoàn chỉnh đa dụng mạnh"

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

    def rank_carousel_priorities(
        self,
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank TOP 4 base components to prioritize on Carousel."""
        equipped = Counter(equipped_counts or {})
        bis_items: List[str] = []
        if target_comp:
            for items in target_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if equipped[ik] == 0:
                        bis_items.append(ik)

        bench_set = set(bench_components)
        flex_weights = {
            "bfsword": 12, "recurvebow": 13, "needlesslylargerod": 11,
            "tearofthegoddess": 10, "giantsbelt": 10, "chainvest": 9,
            "negatroncloak": 8, "sparringgloves": 11, "spatula": 14,
        }
        rows: List[Dict[str, Any]] = []
        for ck, vi_name in BASE_COMPONENTS_VI.items():
            if ck == "fryingpan":
                continue
            score = float(flex_weights.get(ck, 6))
            tag = "ĐA DỤNG"
            reason = "Mảnh mở đầu đa dụng"
            # Immediate BIS craft check
            for bc in bench_set:
                pair = tuple(sorted((ck, bc)))
                rec = CRAFT_RECIPES.get(pair)
                if rec and rec[0] in bis_items:
                    score += 95.0
                    tag = "GHÉP NGAY"
                    reason = f"Ghép ngay thành {rec[1]}"
                    break
            # Count occurrences across missing BIS recipes
            hits = sum(1 for bi in bis_items if ck in (ITEM_TO_RECIPE.get(bi) or ()))
            if hits > 0:
                score += hits * 42.0
                if tag != "GHÉP NGAY":
                    tag = "ƯU TIÊN"
                    reason = f"Dùng trong {hits} món BIS còn thiếu"
            rows.append({
                "key": ck,
                "name": vi_name,
                "score": round(score, 1),
                "tag": tag,
                "reason": reason,
            })

        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:4]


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
        for art in ORNN_ARTIFACTS:
            holders = role_champs.get(art["role"], [])
            if not holders:
                continue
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


class DynamicCompSelector:
    """Suggests TOP 3 S-Tier comps matching current items/augments/units/contesters (1-click Overlay switch & Auto Flex)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def _count_live_contesters(self, comp: MetaComp, live_players: Optional[List[Any]]) -> int:
        if not live_players:
            return 0
        comp_set = set(comp.champs)
        if not comp_set:
            return 0
        cnt = 0
        for p in live_players:
            if not getattr(p, "alive", False) or getattr(p, "is_me", False):
                continue
            p_keys = {
                normalize_champ_key(u.get("key", ""))
                for u in (getattr(p, "units", None) or [])
                if isinstance(u, dict) and u.get("key")
            }
            if len(p_keys & comp_set) >= 2:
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

        # Equipped BIS hits (+28) + Craftable BIS (+16) + Partial component match (+7)
        eq_rem: Counter[str] = Counter(
            {normalize_item_key(k): max(0, int(v)) for k, v in (equipped_counts or {}).items() if v}
        )
        comp_bis: List[str] = []
        for items in comp.items.values():
            for raw_it in items:
                ik = normalize_item_key(raw_it)
                if ik:
                    comp_bis.append(ik)

        equipped_bis_hits = 0
        remaining_bis: List[str] = []
        for ik in comp_bis:
            if eq_rem[ik] > 0:
                equipped_bis_hits += 1
                eq_rem[ik] -= 1
            else:
                remaining_bis.append(ik)
        score += equipped_bis_hits * 28.0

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
            comp_augs_tok: Dict[str, str] = {}
            if isinstance(comp_augs_raw, dict):
                for k_ca, g_ca in comp_augs_raw.items():
                    ct = _canonical_token(str(k_ca))
                    if ct:
                        comp_augs_tok[ct] = str(g_ca or "").upper().strip()

            comp_traits_norm = {strip_accents(t).lower().strip() for t in (comp.traits or []) if t}
            comp_trait_api_tokens: set[str] = set()
            for t_norm in comp_traits_norm:
                tok = re.sub(r"[^a-z0-9]", "", t_norm)
                if len(tok) >= 3:
                    comp_trait_api_tokens.add(tok)
            for api_t, disp_t in (getattr(self.db, "traits_map", None) or {}).items():
                if strip_accents(str(disp_t)).lower().strip() in comp_traits_norm:
                    api_c = re.sub(r"^(?:da_|tft\d*_)", "", str(api_t).lower())
                    api_c = re.sub(r"\d+$", "", api_c)
                    api_tok = re.sub(r"[^a-z0-9]", "", strip_accents(api_c).lower())
                    if len(api_tok) >= 3:
                        comp_trait_api_tokens.add(api_tok)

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
        st = parse_stage(ctx.stage) or (2, 1)
        if st > (3, 2):
            return None

        directives = AugmentDirectives.from_augments(ctx.picked_augments, equipped_items=ctx.equipped_counts, db=self.db)
        if directives.lock_board_units or directives.hero_augment_champ:
            return None

        aug_toks = {t for t in (_canonical_token(aug.api_name), _canonical_token(aug.name), _canonical_token(aug.en_name)) if t}
        hero_ck = _detect_hero_champ_from_tokens(aug_toks, aug=aug)
        aug_traits_norm = {strip_accents(t).lower().strip() for t in (aug.traits or []) if t}
        if not hero_ck and not aug_traits_norm:
            return None

        all_units = list(ctx.board_units or []) + list(ctx.bench_units or [])
        owned_champs: List[str] = []
        cur_comp_set = set(current_comp.champs) if current_comp else set()
        for u in all_units:
            uk = normalize_champ_key(u.get("key", ""))
            if uk and uk != "unknown":
                owned_champs.append(uk)
                if current_comp is not None and uk in cur_comp_set:
                    star = int(u.get("star", 1))
                    ch = self.db.champions.get(uk)
                    cost = int(ch.cost) if ch else 1
                    if star >= 2 and cost >= 4:
                        return None

        # Commitment check: don't pivot off >=2 equipped BIS for current_comp
        if current_comp is not None and ctx.equipped_counts:
            eq_rem = Counter(ctx.equipped_counts)
            cur_bis = 0
            for items in current_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if ik and eq_rem[ik] > 0:
                        cur_bis += 1
                        eq_rem[ik] -= 1
            if cur_bis >= 2:
                return None

        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (ctx.item_bench or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        aug_id_str = aug.api_name or aug.name
        picked_with_cand = list(ctx.picked_augments) + [aug_id_str]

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
            if current_comp is not None and comp.title == current_comp.title:
                continue
            if comp.avg_num > 4.42:
                continue
            if "heartsteel" in comp.title.lower() and not allow_heartsteel:
                continue

            comp_champs = set(comp.champs)
            comp_traits = {strip_accents(t).lower().strip() for t in (comp.traits or []) if t}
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
        st = parse_stage(stage) or (2, 1)
        if st > (3, 5):
            return None

        # Never auto-pivot when locked by No Scout No Pivot or a Hero Augment already inside current_comp!
        picked_augs_pre = list(state_dict.get("augments") or [])
        directives_pre = AugmentDirectives.from_augments(picked_augs_pre, db=self.db)
        if directives_pre.lock_board_units:
            return None
        if directives_pre.hero_augment_champ and directives_pre.hero_augment_champ in set(current_comp.champs):
            return None

        current_contesters = self._count_live_contesters(current_comp, live_players)
        if current_contesters < 2:
            return None

        # Commitment check: never pivot if >= 2 equipped BIS match current_comp OR own a 2★ 4-cost carry of current_comp
        board_vals = list((state_dict.get("board") or {}).values())
        bench_vals = list((state_dict.get("bench") or {}).values())
        all_units = board_vals + bench_vals
        cur_comp_set = set(current_comp.champs)
        equipped_counts: Counter[str] = Counter()
        owned_champs: List[str] = []

        for u in all_units:
            uk = normalize_champ_key(u.get("key", ""))
            if uk and uk != "unknown":
                owned_champs.append(uk)
                star = int(u.get("star", 1))
                ch = self.db.champions.get(uk)
                cost = int(ch.cost) if ch else 1
                if uk in cur_comp_set and star >= 2 and cost >= 4:
                    return None  # Committed to 2★ 4-cost carry!
            for raw_it in (u.get("items") or []):
                ik = normalize_item_key(raw_it)
                if ik:
                    equipped_counts[ik] += 1

        cur_bis_rem = Counter(equipped_counts)
        cur_equipped_bis = 0
        for items in current_comp.items.values():
            for raw_it in items:
                ik = normalize_item_key(raw_it)
                if ik and cur_bis_rem[ik] > 0:
                    cur_equipped_bis += 1
                    cur_bis_rem[ik] -= 1
        if cur_equipped_bis >= 2:
            return None  # Already committed with >=2 BIS items!

        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (state_dict.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        picked_augs = list(state_dict.get("augments") or [])

        cur_score, _, _ = self._score_comp(
            current_comp,
            bench_components=bench_comps,
            owned_champs=owned_champs,
            equipped_counts=dict(equipped_counts),
            picked_augments=picked_augs,
            live_players=live_players,
        )

        best_cand: Optional[MetaComp] = None
        best_score = cur_score + 18.0 - 1e-9
        best_reason = ""
        for comp in self.db.comps:
            if comp.title == current_comp.title:
                continue
            if comp.avg_num > 4.28 or (comp.count > 0 and comp.count < 12000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            sc, rsn, cnt = self._score_comp(
                comp,
                bench_components=bench_comps,
                owned_champs=owned_champs,
                equipped_counts=dict(equipped_counts),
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


def build_counter_positioning(
    comp: MetaComp,
    db: MetaTFTDatabase,
    mirror_side: bool = False,
    enemy_side: str = "center",
    anti_aoe_spread: bool = True,
) -> Dict[Tuple[int, int], str]:
    """Build MetaTFT tactical board map {(row, col): champ_key} with mirror flip & anti-AoE spread."""
    if comp.positioning:
        board = assign_unique_board_slots(comp.positioning, comp.champs, mirror_side=mirror_side)
    else:
        # Role-based default layout: tanks row 0, bruisers row 1, ranged carries row 3
        board = {}
        tanks, bruisers, carries = [], [], []
        for ck in comp.champs:
            ch = db.champions.get(ck)
            role = ch.role if ch else "ad"
            if role == "tank":
                tanks.append(ck)
            elif role == "bruiser":
                bruisers.append(ck)
            else:
                carries.append(ck)
        front_cols = [3, 2, 4, 1, 5, 0, 6]
        back_cols = [6, 0, 5, 1, 4, 2, 3] if mirror_side else [0, 6, 1, 5, 2, 4, 3]
        for idx, ck in enumerate(tanks[:7]):
            board[(0, front_cols[idx])] = ck
        for idx, ck in enumerate(bruisers[:7]):
            board[(1, front_cols[idx])] = ck
        for idx, ck in enumerate(carries[:7]):
            board[(3, back_cols[idx])] = ck

    # Optional anti-AoE spread if 2 backline carries sit directly adjacent
    if anti_aoe_spread:
        back_units = [(rc, ck) for rc, ck in board.items() if rc[0] == 3]
        if len(back_units) >= 2:
            back_units.sort(key=lambda x: x[0][1])
            (r1, c1), _ = back_units[0]
            (r2, c2), ck2 = back_units[1]
            if abs(c1 - c2) <= 1:
                alt_col = 6 - c2
                if (3, alt_col) not in board:
                    del board[(r2, c2)]
                    board[(3, alt_col)] = ck2

    # Slight frontline tank shift toward enemy carry side if slot available
    if enemy_side in ("left", "right"):
        pref_col = 2 if enemy_side == "left" else 4
        if (0, pref_col) not in board:
            front = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
            if front:
                old_rc, ck = front[0]
                del board[old_rc]
                board[(0, pref_col)] = ck

    return board


def plan_carousel_orbit(
    tactician_xy: Tuple[int, int],
    target_xy: Tuple[int, int],
    center_xy: Tuple[int, int],
    obstacles_xy: List[Tuple[int, int]],
    scale: float = 1.0,
    apply_lead: bool = True,
) -> Tuple[str, Tuple[int, int]]:
    """2-phase collision-avoidance Carousel navigator ('orbit' outer ring vs direct 'grab' with CCW motion-lead)."""
    cx, cy = center_xy
    tx, ty = tactician_xy
    gx, gy = target_xy
    rx_safe = 348.0 * scale
    ry_safe = 248.0 * scale

    ang_t = math.atan2((ty - cy) / max(1.0, ry_safe), (tx - cx) / max(1.0, rx_safe))
    ang_g = math.atan2((gy - cy) / max(1.0, ry_safe), (gx - cx) / max(1.0, rx_safe))
    diff = (ang_g - ang_t + math.pi) % (2 * math.pi) - math.pi

    # Check if any obstacle unit lies within 76*scale px of straight path
    blocked = False
    dx, dy = gx - tx, gy - ty
    seg_len_sq = max(1.0, float(dx * dx + dy * dy))
    for ox, oy in obstacles_xy:
        t = max(0.0, min(1.0, ((ox - tx) * dx + (oy - ty) * dy) / seg_len_sq))
        px, py = tx + t * dx, ty + t * dy
        if math.hypot(ox - px, oy - py) < 76.0 * scale:
            blocked = True
            break

    if abs(diff) > 0.85 or blocked:
        step_ang = ang_t + (0.45 if diff >= 0 else -0.45)
        wp = (int(cx + math.cos(step_ang) * rx_safe), int(cy + math.sin(step_ang) * ry_safe))
        return "orbit", wp
    if apply_lead:
        # Apply -0.18 rad perspective-elliptical CCW motion-lead around carousel center to stay on the oval ring
        theta = -0.18
        c, s = math.cos(theta), math.sin(theta)
        aspect = 172.0 / 245.0
        vx, vy = float(gx - cx), float(gy - cy)
        lx = vx * c - (vy / aspect) * s
        ly = (vx * aspect) * s + vy * c
        lead_xy = (
            int(round(cx + lx)),
            int(round(cy + ly)),
        )
        return "grab", lead_xy
    return "grab", target_xy
