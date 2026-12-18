"""Curated Set 19 (Patch 19.2) Tier S Meta Blueprints & Empirical Build-Guide Registry."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from .game_constants import strip_accents

TIER_S_CLUSTER_ORDER: Tuple[str, ...] = ("431000", "431005", "431010")

TIER_S_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "431000": {
        "cluster_key": "431000",
        "tier_s_rank": 1,
        "tier": "S",
        "title": "Dũng Sĩ Ashe",
        "title_vi": "Dũng Sĩ Ashe",
        "title_en": "Juggernaut Ashe",
        "play_style": "lvl 6",
        "difficulty": "Easy",
        "web_avg": 4.10,
        "top4_pct": 59.2,
        "win_pct": 10.1,
        "traits_vi": ["Dũng Sĩ", "Beach Pop", "Hyperpop", "Tốc Kích", "Pháp Sư", "Biên Đạo"],
        "champs_core": ["annie", "ashe", "lulu", "syndra", "taric", "yorick", "zac", "ziggs"],
        "level_timings": {5: (3, 1), 6: (3, 2), 7: (5, 1), 8: (6, 1), 9: (6, 6)},
        "roll_levels": [6],
        "slow_roll_lvl": 6,
        "dual_roll_split": False,
        "suppress_stage2_xp": True,
        "mandatory_3stars": ["ashe", "annie", "lulu"],
        "optional_3stars": ["taric", "ziggs"],
        "flex_fourth_3star": [],
        "min_3star_count": 3,
        "require_superstar_4x3star": False,
        "stage_boards": {
            4: ["annie", "ashe", "kobuko", "ziggs"],
            5: ["annie", "ashe", "lulu", "taric", "ziggs"],
            6: ["annie", "ashe", "lulu", "syndra", "taric", "ziggs"],
            7: ["annie", "ashe", "lulu", "syndra", "taric", "ziggs", "zac"],
            8: ["annie", "ashe", "lulu", "syndra", "taric", "ziggs", "zac", "yorick"],
            9: ["annie", "ashe", "lulu", "syndra", "taric", "ziggs", "zac", "vi", "taliyah"],
            10: ["annie", "ashe", "lulu", "syndra", "taric", "ziggs", "zac", "vi", "taliyah", "rakan"],
        },
        "stage_boards_pre_unlock": {
            4: ["annie", "kobuko", "taric", "ziggs"],
        },
        "cap_additions": {
            7: ["zac", "yorick"],
            8: ["yorick", "vi", "braum"],
            9: ["taliyah", "graves", "vi", "zeri"],
            10: ["rakan", "zeri", "rell"],
        },
        "bis_items": {
            "ashe": ["deathblade", "infinityedge", "lastwhisper"],
            "annie": ["crownguard", "gargoylestoneplate", "gargoylestoneplate"],
            "lulu": ["archangelsstaff", "bluebuff", "spearofshojin"],
            "taric": ["gargoylestoneplate", "spiritvisage", "warmogsarmor"],
        },
        "alt_builds": {
            "ashe": [
                ["infinityedge", "krakensfury", "lastwhisper"],
                ["hextechgunblade", "infinityedge", "lastwhisper"],
                ["infinityedge", "lastwhisper", "strikersflail"],
            ],
            "annie": [
                ["crownguard", "gargoylestoneplate", "spiritvisage"],
                ["gargoylestoneplate", "gargoylestoneplate", "spiritvisage"],
            ],
            "lulu": [
                ["rabadonsdeathcap", "spearofshojin", "spearofshojin"],
                ["archangelsstaff", "spearofshojin", "spearofshojin"],
            ],
        },
        "avoid_items": {
            "ashe": ["guinsoosrageblade", "redbuff"],
            "annie": ["sunfirecape", "spectralgauntlet"],
        },
        "built_in_anti_heal_champs": ["annie"],
        "emblem_holders": {},
        "item_holders": {
            "ashe": ["zoe", "renekton"],
            "annie": ["taric"],
            "lulu": ["ziggs", "kobuko"],
        },
        "unlock_missions": [
            {
                "id": "ashe_2_items_beachpop",
                "champ": "ashe",
                "type": "equip_trait_items",
                "trait_champs": ["taric", "zoe", "renekton", "syndra"],
                "min_items": 2,
                "max_stage": (3, 1),
                "desc_vi": "Đeo 2 đồ lên tướng Beach Pop (Taric/Zoe/Renekton) để mở khóa Ashe",
            },
            {
                "id": "kobuko_ziggs2_1_item",
                "champ": "kobuko",
                "type": "equip_unit_star_items",
                "unit": "ziggs",
                "min_star": 2,
                "min_items": 1,
                "max_stage": (3, 1),
                "desc_vi": "Đeo 1 đồ lên Ziggs 2★ để mở khóa Kobuko (bật 2 Hyperpop)",
            },
            {
                "id": "lulu_10_hyperpop_casts",
                "champ": "lulu",
                "type": "field_bridge_units",
                "bridge_champs": ["ziggs", "kobuko", "tristana"],
                "min_count": 2,
                "max_stage": (3, 2),
                "desc_vi": "Kẹp 2 Hyperpop (Ziggs + Kobuko/Tristana) đủ 10 lần tung chiêu mở khóa Lulu",
            },
            {
                "id": "zac_5_beachpop_jugg",
                "champ": "zac",
                "type": "field_trait_count",
                "pool_champs": [
                    "taric",
                    "annie",
                    "ashe",
                    "syndra",
                    "zoe",
                    "renekton",
                    "gragas",
                    "braum",
                    "olaf",
                    "yorick",
                ],
                "min_unique": 5,
                "min_stage": (3, 5),
                "max_stage": (5, 2),
                "desc_vi": "Kẹp tạm tướng Beach Pop/Dũng Sĩ thứ 5 (1 round) để mở khóa Zac",
            },
        ],
        "fallback_augments": {
            "S": [
                "DA_PrismaticTicket",
                "DA_RollingForDays",
                "DA_CalculatedLoss",
                "DA_EpicRolldown",
                "DA_AllThatShimmers",
                "DA_HoldTheLine",
                "DA_BaronsLair",
            ],
            "A": [
                "DA_19_OceanSongCrown",
                "DA_Swiftstriker19_DeathByAThousandCuts",
                "DA_TradeSector",
                "DA_HeroicGrabBag",
                "DA_PandorasBench",
                "DA_Glitterbomb19_RerollExe",
                "DA_PromisedProtection",
            ],
        },
        "pro_hex_hints": {
            (0, 3): "annie",
            (1, 0): "zac",
            (1, 1): "taric",
            (1, 6): "yorick",
            (2, 0): "syndra",
            (3, 0): "ashe",
            (3, 1): "lulu",
            (3, 6): "ziggs",
        },
    },
    "431005": {
        "cluster_key": "431005",
        "tier_s_rank": 2,
        "tier": "S",
        "title": "Vệ Sĩ Jax",
        "title_vi": "Vệ Sĩ Jax",
        "title_en": "Bodyguard Jax",
        "play_style": "lvl 6",
        "difficulty": "Medium",
        "web_avg": 4.19,
        "top4_pct": 55.0,
        "win_pct": 19.1,
        "traits_vi": ["Vệ Sĩ", "Heartsteel", "K/DA", "Indie", "True Damage"],
        "champs_core": ["jax", "seraphine", "nasus", "lillia", "kennen", "ksante", "leona", "vi"],
        "level_timings": {5: (3, 1), 6: (3, 3), 7: (5, 1), 8: (5, 5), 9: (6, 3)},
        "roll_levels": [6],
        "slow_roll_lvl": 6,
        "dual_roll_split": False,
        "suppress_stage2_xp": True,
        "mandatory_3stars": ["jax", "seraphine", "nasus"],
        "optional_3stars": ["lillia", "kennen"],
        "flex_fourth_3star": ["lillia", "kennen"],
        "min_3star_count": 4,
        "require_superstar_4x3star": True,
        "stage_boards": {
            4: ["jax", "kennen", "lillia", "seraphine"],
            5: ["jax", "nasus", "lillia", "kennen", "seraphine"],
            6: ["jax", "nasus", "ksante", "lillia", "kennen", "seraphine"],
            7: ["jax", "nasus", "ksante", "lillia", "kennen", "leona", "seraphine"],
            8: ["jax", "nasus", "ksante", "lillia", "kennen", "leona", "vi", "seraphine"],
            9: ["jax", "nasus", "ksante", "lillia", "kennen", "leona", "vi", "seraphine", "zeri"],
            10: ["jax", "nasus", "ksante", "lillia", "kennen", "leona", "vi", "seraphine", "zeri", "drmundo"],
        },
        "stage_boards_pre_unlock": {
            4: ["jax", "nasus", "lillia", "kennen"],
        },
        "cap_additions": {
            7: ["leona", "vi"],
            8: ["vi", "zeri"],
            9: ["zeri", "drmundo", "rell"],
            10: ["drmundo", "rell"],
        },
        "bis_items": {
            "jax": ["bloodthirster", "spearofshojin", "titansresolve"],
            "seraphine": ["morellonomicon", "spearofshojin", "voidstaff"],
            "nasus": ["crownguard", "spiritvisage", "warmogsarmor"],
        },
        "alt_builds": {
            "jax": [
                ["hextechgunblade", "spearofshojin", "titansresolve"],
                ["witsend", "spearofshojin", "titansresolve"],
            ],
            "seraphine": [
                ["bluebuff", "morellonomicon", "voidstaff"],
                ["adaptivehelm", "morellonomicon", "voidstaff"],
                ["rabadonsdeathcap", "morellonomicon", "voidstaff"],
            ],
            "nasus": [
                ["crownguard", "spiritvisage", "steadfastheart"],
                ["crownguard", "gargoylestoneplate", "spiritvisage"],
            ],
        },
        "avoid_items": {
            "jax": ["unstableconcoction"],
            "seraphine": ["bodyguardemblem"],
        },
        "built_in_anti_heal_champs": [],
        "emblem_holders": {
            "bodyguardemblem": ["vi", "drmundo", "zeri"],
        },
        "item_holders": {
            "seraphine": ["ahri", "ziggs", "syndra"],
        },
        "unlock_missions": [
            {
                "id": "seraphine_4_rolls",
                "champ": "seraphine",
                "type": "stage2_rerolls",
                "required_rolls": 4,
                "max_stage": (2, 3),
                "desc_vi": "Đổi shop 4 lần trước chợ 2-4 (KHÔNG mua XP) để mở khóa Seraphine!",
            },
        ],
        "fallback_augments": {
            "S": [
                "DA_TradeSector",
                "DA_CookingPot",
                "DA_CalculatedLoss",
                "DA_PrismaticTicket",
                "DA_RollingForDays",
                "DA_HoldTheLine",
                "DA_BaronsLair",
            ],
            "A": [
                "DA_TradeSectorPlus",
                "DA_CommerceCore",
                "DA_HeroicGrabBag",
                "DA_PromisedProtection",
                "DA_BoxingLessons",
            ],
        },
        "pro_hex_hints": {
            (0, 1): "nasus",
            (0, 2): "leona",
            (0, 3): "ksante",
            (0, 4): "lillia",
            (0, 5): "kennen",
            (0, 6): "vi",
            (1, 0): "jax",
            (3, 0): "seraphine",
            (3, 6): "zeri",
        },
    },
    "431010": {
        "cluster_key": "431010",
        "tier_s_rank": 3,
        "tier": "S",
        "title": "Ngoại Đạo Qiyana",
        "title_vi": "Ngoại Đạo Qiyana",
        "title_en": "Renegade Qiyana",
        "play_style": "lvl 6",
        "difficulty": "Medium",
        "web_avg": 4.21,
        "top4_pct": 56.0,
        "win_pct": 13.3,
        "traits_vi": ["Ngoại Đạo", "K/DA", "True Damage", "Dũng Sĩ", "Vệ Sĩ", "Heartsteel"],
        "champs_core": ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante", "graves", "aurora"],
        "level_timings": {5: (3, 1), 6: (3, 2), 7: (4, 5), 8: (5, 6), 9: (6, 5)},
        "roll_levels": [6, 7],
        "slow_roll_lvl": 6,
        "dual_roll_split": True,
        "lvl6_3stars": ["qiyana", "gragas"],
        "lvl7_3stars": ["evelynn", "ekko"],
        "suppress_stage2_xp": True,
        "mandatory_3stars": ["qiyana", "gragas", "evelynn"],
        "optional_3stars": ["ekko"],
        "flex_fourth_3star": [],
        "min_3star_count": 3,
        "require_superstar_4x3star": False,
        "stage_boards": {
            4: ["qiyana", "evelynn", "kennen", "lillia"],
            5: ["qiyana", "evelynn", "gragas", "ekko", "kennen"],
            6: ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante"],
            7: ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante", "graves"],
            8: ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante", "graves", "aurora"],
            9: ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante", "graves", "aurora", "pyke"],
            10: ["qiyana", "evelynn", "gragas", "ekko", "kennen", "ksante", "graves", "aurora", "pyke", "akali"],
        },
        "stage_boards_pre_unlock": {
            4: ["qiyana", "gragas", "lillia", "kennen"],
        },
        "cap_additions": {
            7: ["graves", "aurora"],
            8: ["aurora", "leona"],
            9: ["pyke", "samira", "akali"],
            10: ["akali", "rell", "sona"],
        },
        "bis_items": {
            "qiyana": ["guardianangel", "unstableconcoction", "unstableconcoction"],
            "evelynn": ["nashorstooth", "rabadonsdeathcap", "strikersflail"],
            "gragas": ["spectralgauntlet", "ionicspark", "sunfirecape"],
            "ekko": ["gargoylestoneplate", "warmogsarmor", "crownguard"],
        },
        "alt_builds": {
            "qiyana": [
                ["guardianangel", "unstableconcoction", "strikersflail"],
                ["guardianangel", "unstableconcoction", "infinityedge"],
                ["guardianangel", "unstableconcoction", "deathblade"],
            ],
            "evelynn": [
                ["unstableconcoction", "nashorstooth", "strikersflail"],
                ["jeweledgauntlet", "nashorstooth", "strikersflail"],
                ["unstableconcoction", "nashorstooth", "rabadonsdeathcap"],
            ],
            "gragas": [
                ["spectralgauntlet", "gargoylestoneplate", "sunfirecape"],
                ["crownguard", "spectralgauntlet", "sunfirecape"],
            ],
        },
        "avoid_items": {},
        "built_in_anti_heal_champs": [],
        "emblem_holders": {},
        "item_holders": {
            "qiyana": ["samira", "senna"],
            "evelynn": ["lillia", "neeko"],
        },
        "unlock_missions": [
            {
                "id": "evelynn_3_kda_renegade",
                "champ": "evelynn",
                "type": "field_trait_count",
                "pool_champs": ["qiyana", "gragas", "lillia", "neeko", "samira", "leona"],
                "bridge_champs": ["lillia", "neeko", "samira"],
                "min_unique": 3,
                "max_stage": (3, 1),
                "desc_vi": "Kẹp 3 tướng K/DA hoặc Ngoại Đạo (Qiyana + Gragas + Lillia/Neeko/Samira) để mở khóa Evelynn",
            },
            {
                "id": "pyke_85g",
                "champ": "pyke",
                "type": "hold_gold",
                "min_gold": 85,
                "min_level": 8,
                "min_hp": 40,
                "desc_vi": "Tích ≥85 vàng kết thúc combat ở Lv8+ (nếu máu ≥40) để mở khóa Pyke (5 Ngoại Đạo)",
            },
        ],
        "fallback_augments": {
            "S": [
                "DA_Renegade19_HighRolling",
                "DA_Cloning",
                "DA_TrueDamage19_PainIntoPassion",
                "DA_PrismaticTicket",
                "DA_RollingForDays",
                "DA_CalculatedLoss",
                "DA_AllThatShimmers",
                "DA_EpicRolldown",
            ],
            "A": [
                "DA_BoxingLessons",
                "DA_InvestedPlusPlus",
            ],
        },
        "pro_hex_hints": {
            (0, 0): "qiyana",
            (0, 1): "gragas",
            (0, 2): "ksante",
            (0, 3): "evelynn",
            (0, 4): "kennen",
            (0, 5): "ekko",
            (1, 0): "graves",
            (3, 0): "aurora",
            (3, 6): "pyke",
        },
    },
}

_TITLE_KEYWORD_MATCHERS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("431000", "ashe", ("dung si", "juggernaut")),
    ("431005", "jax", ("ve si", "bodyguard")),
    ("431010", "qiyana", ("ngoai dao", "renegade")),
)


def _norm_title_text(raw: Any) -> str:
    s = strip_accents(str(raw or "")).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def get_tier_s_blueprint(comp_or_key: Any) -> Optional[Dict[str, Any]]:
    """Lookup a curated Set 19 Patch 19.2 Tier S blueprint by cluster_key, cluster_id, or title keywords."""
    if comp_or_key is None:
        return None

    candidate_keys: list[str] = []
    candidate_titles: list[str] = []

    if isinstance(comp_or_key, str):
        raw_s = comp_or_key.strip()
        if raw_s in TIER_S_BLUEPRINTS:
            return TIER_S_BLUEPRINTS[raw_s]
        candidate_titles.append(raw_s)
    elif isinstance(comp_or_key, dict):
        for fld in ("cluster_key", "cluster_id"):
            val = str(comp_or_key.get(fld) or "").strip()
            if val:
                candidate_keys.append(val)
        for fld in ("title", "title_vi", "title_en", "name"):
            val = str(comp_or_key.get(fld) or "").strip()
            if val:
                candidate_titles.append(val)
    else:
        for fld in ("cluster_key", "cluster_id"):
            val = str(getattr(comp_or_key, fld, "") or "").strip()
            if val:
                candidate_keys.append(val)
        for fld in ("title", "title_vi", "title_en", "name"):
            val = str(getattr(comp_or_key, fld, "") or "").strip()
            if val:
                candidate_titles.append(val)

    for ck in candidate_keys:
        if ck in TIER_S_BLUEPRINTS:
            return TIER_S_BLUEPRINTS[ck]

    for title in candidate_titles:
        norm = _norm_title_text(title)
        if not norm:
            continue
        padded = f" {norm} "
        for cluster_key, carry_kw, trait_kws in _TITLE_KEYWORD_MATCHERS:
            if f" {carry_kw} " in padded and any(f" {tk} " in padded for tk in trait_kws):
                return TIER_S_BLUEPRINTS[cluster_key]

    return None
