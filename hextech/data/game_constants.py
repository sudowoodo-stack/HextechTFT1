"""TFT Set 19 game constants: pool sizes, shop odds, XP table, item recipes, artifacts, normalizers."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

# Official TFT Set 19 pool counts per champion cost tier
POOL_SIZES: Dict[int, int] = {
    1: 30,
    2: 25,
    3: 18,
    4: 10,
    5: 9,
    6: 9,
    7: 9,
}

# Shop odds per player level: {level: {cost: probability}}
SHOP_ODDS: Dict[int, Dict[int, float]] = {
    1: {1: 1.00, 2: 0.00, 3: 0.00, 4: 0.00, 5: 0.00},
    2: {1: 1.00, 2: 0.00, 3: 0.00, 4: 0.00, 5: 0.00},
    3: {1: 0.75, 2: 0.25, 3: 0.00, 4: 0.00, 5: 0.00},
    4: {1: 0.55, 2: 0.30, 3: 0.15, 4: 0.00, 5: 0.00},
    5: {1: 0.45, 2: 0.33, 3: 0.20, 4: 0.02, 5: 0.00},
    6: {1: 0.30, 2: 0.40, 3: 0.25, 4: 0.05, 5: 0.00},
    7: {1: 0.19, 2: 0.30, 3: 0.40, 4: 0.10, 5: 0.01},
    8: {1: 0.17, 2: 0.24, 3: 0.32, 4: 0.24, 5: 0.03},
    9: {1: 0.15, 2: 0.18, 3: 0.25, 4: 0.30, 5: 0.12},
    10: {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.25},
    11: {1: 0.01, 2: 0.02, 3: 0.12, 4: 0.50, 5: 0.35},
}

EXP_PER_LEVEL: Dict[int, int] = {
    2: 2,
    3: 6,
    4: 10,
    5: 20,
    6: 36,
    7: 48,
    8: 76,
    9: 84,
    10: 100,
}

# Base components (canonical key -> Vietnamese name)
BASE_COMPONENTS_VI: Dict[str, str] = {
    "bfsword": "Kiếm B.F.",
    "recurvebow": "Cung Gỗ",
    "needlesslylargerod": "Gậy Quá Khổ",
    "tearofthegoddess": "Nước Mắt Nữ Thần",
    "chainvest": "Giáp Lưới",
    "negatroncloak": "Áo Choàng Bạc",
    "giantsbelt": "Đai Khổng Lồ",
    "sparringgloves": "Găng Đấu Tập",
    "spatula": "Xẻng Vàng",
    "fryingpan": "Chảo Vàng",
}

# Core craftable recipes: (compA, compB) sorted -> (item_key, vi_name, role)
CRAFT_RECIPES: Dict[Tuple[str, str], Tuple[str, str, str]] = {
    ("bfsword", "bfsword"): ("deathblade", "Kiếm Tử Thần", "ad"),
    ("bfsword", "recurvebow"): ("madredsbloodrazor", "Diệt Khổng Lồ", "ad"),
    ("bfsword", "needlesslylargerod"): ("hextechgunblade", "Kiếm Súng Hextech", "ap"),
    ("bfsword", "tearofthegoddess"): ("spearofshojin", "Ngọn Giáo Shojin", "ap"),
    ("bfsword", "chainvest"): ("guardianangel", "Áo Choàng Bóng Tối", "ad"),
    ("bfsword", "negatroncloak"): ("bloodthirster", "Huyết Kiếm", "bruiser"),
    ("bfsword", "giantsbelt"): ("steraksgage", "Móng Vuốt Sterak", "bruiser"),
    ("bfsword", "sparringgloves"): ("infinityedge", "Vô Cực Kiếm", "ad"),
    ("recurvebow", "recurvebow"): ("redbuff", "Bùa Đỏ", "ad"),
    ("needlesslylargerod", "recurvebow"): ("guinsoosrageblade", "Cuồng Đao Guinsoo", "ad"),
    ("recurvebow", "tearofthegoddess"): ("voidstaff", "Trượng Hư Vô", "ap"),
    ("chainvest", "recurvebow"): ("titansresolve", "Quyền Năng Khổng Lồ", "bruiser"),
    ("negatroncloak", "recurvebow"): ("krakensfury", "Cuồng Nộ Kraken", "ad"),
    ("giantsbelt", "recurvebow"): ("nashorstooth", "Nanh Nashor", "ap"),
    ("recurvebow", "sparringgloves"): ("lastwhisper", "Cung Xanh", "ad"),
    ("needlesslylargerod", "needlesslylargerod"): ("rabadonsdeathcap", "Mũ Phù Thủy Rabadon", "ap"),
    ("needlesslylargerod", "tearofthegoddess"): ("archangelsstaff", "Quyền Trượng Thiên Thần", "ap"),
    ("chainvest", "needlesslylargerod"): ("crownguard", "Vương Miện Hoàng Gia", "tank"),
    ("needlesslylargerod", "negatroncloak"): ("ionicspark", "Nỏ Sét", "tank"),
    ("giantsbelt", "needlesslylargerod"): ("morellonomicon", "Quỷ Thư Morello", "ap"),
    ("needlesslylargerod", "sparringgloves"): ("jeweledgauntlet", "Găng Bảo Thạch", "ap"),
    ("tearofthegoddess", "tearofthegoddess"): ("bluebuff", "Bùa Xanh", "ap"),
    ("chainvest", "tearofthegoddess"): ("protectorsvow", "Lời Thề Hộ Vệ", "tank"),
    ("negatroncloak", "tearofthegoddess"): ("adaptivehelm", "Mũ Thích Nghi", "tank"),
    ("giantsbelt", "tearofthegoddess"): ("spiritvisage", "Giáp Tâm Linh", "tank"),
    ("sparringgloves", "tearofthegoddess"): ("unstableconcoction", "Bàn Tay Công Lý", "bruiser"),
    ("chainvest", "chainvest"): ("bramblevest", "Áo Choàng Gai", "tank"),
    ("chainvest", "negatroncloak"): ("gargoylestoneplate", "Thú Tượng Thạch Giáp", "tank"),
    ("chainvest", "giantsbelt"): ("sunfirecape", "Áo Choàng Lửa", "tank"),
    ("chainvest", "sparringgloves"): ("steadfastheart", "Trái Tim Kiên Định", "tank"),
    ("negatroncloak", "negatroncloak"): ("dragonsclaw", "Vuốt Rồng", "tank"),
    ("giantsbelt", "negatroncloak"): ("spectralgauntlet", "Giáp Vai Nguyệt Thần", "tank"),
    ("negatroncloak", "sparringgloves"): ("quicksilver", "Áo Choàng Thủy Ngân", "ad"),
    ("giantsbelt", "giantsbelt"): ("warmogsarmor", "Giáp Máu Warmog", "tank"),
    ("giantsbelt", "sparringgloves"): ("strikersflail", "Chùy Đoản Côn", "ad"),
    ("sparringgloves", "sparringgloves"): ("thiefsgloves", "Găng Đạo Tặc", "flex"),
    ("spatula", "spatula"): ("tacticianscrown", "Vương Miện Chiến Thuật", "flex"),
    ("fryingpan", "fryingpan"): ("tacticiansshield", "Khiên Chiến Thuật", "flex"),
    ("fryingpan", "spatula"): ("tacticianscape", "Áo Choàng Chiến Thuật", "flex"),
}

ITEM_TO_RECIPE: Dict[str, Tuple[str, str]] = {
    v[0]: k for k, v in CRAFT_RECIPES.items()
}
ITEM_ROLE_MAP: Dict[str, str] = {v[0]: v[2] for v in CRAFT_RECIPES.values()}
ITEM_VI_NAMES: Dict[str, str] = {
    **BASE_COMPONENTS_VI,
    **{v[0]: v[1] for v in CRAFT_RECIPES.values()},
    "powergauntlet": "Chùy Đoản Côn",
    "leviathan": "Nanh Nashor",
    "redemption": "Giáp Tâm Linh",
    "frozenheart": "Lời Thề Hộ Vệ",
    "statikkshiv": "Trượng Hư Vô",
    "runaanshurricane": "Cuồng Nộ Kraken",
    "magneticremover": "Nam Châm Ma Thuật",
    "reforger": "Búa Rèn",
    "championduplicator": "Máy Nhân Bản Lớn (1-5v)",
    "lesserchampionduplicator": "Máy Nhân Bản Thường (≤3v)",
    "smallchampionduplicator": "Máy Nhân Bản Cỡ Bé (≤2v)",
    "lesserduplicator": "Máy Nhân Bản Thường (≤3v)",
    "smallduplicator": "Máy Nhân Bản Cỡ Bé (≤2v)",
    "masterworkupgrade": "Nâng Cấp Tuyệt Phẩm",
    "itemanvil": "Gói Trang Bị Hoàn Chỉnh",
    "componentanvil": "Gói Trang Bị Thành Phần",
    "tomeoftraits": "Sách Chọn Ấn",
}

CONSUMABLE_KEYS = {
    "magneticremover",
    "reforger",
    "championduplicator",
    "lesserchampionduplicator",
    "smallchampionduplicator",
    "lesserduplicator",
    "smallduplicator",
    "masterworkupgrade",
    "itemanvil",
    "componentanvil",
    "tomeoftraits",
}

# Ornn / Artifact recommendations grouped by carry/tank role
ORNN_ARTIFACTS: List[Dict[str, str]] = [
    {"key": "snipersfocus", "name": "Kính Nhắm Thiện Xạ", "role": "ad", "desc": "+Tầm đánh & Khuếch đại sát thương theo khoảng cách"},
    {"key": "goldcollector", "name": "Thu Thập Chiến Tích", "role": "ad", "desc": "Kết liễu <12% máu & Rơi 1 vàng"},
    {"key": "rapidfirecannon", "name": "Súng Hải Tặc Khổng Lồ", "role": "ad", "desc": "+65% Tốc đánh & Tầm bắn xa"},
    {"key": "trinityforce", "name": "Tam Hợp Kiếm", "role": "bruiser", "desc": "Tăng toàn diện mọi chỉ số cho Đấu Sĩ / Carry"},
    {"key": "deathsdefiance", "name": "Vũ Điệu Tử Thần", "role": "bruiser", "desc": "Hút máu & giảm sốc sát thương dồn"},
    {"key": "zhonyasparadox", "name": "Đồng Hồ Cát Zhonya", "role": "ap", "desc": "Bất tử 3s khi dưới 40% máu & AP lớn"},
    {"key": "manazane", "name": "Lõi Bình Minh / Thần Kiếm Muramana", "role": "ap", "desc": "Hồi năng lượng liên tục sau lần tung chiêu đầu"},
    {"key": "lichbane", "name": "Kiếm Tai Ương", "role": "ap", "desc": "Đòn đánh sau kỹ năng gây thêm sát thương phép"},
    {"key": "ludensecho", "name": "Vọng Âm Luden", "role": "ap", "desc": "Sát thương dư khi hạ gục lan sang mục tiêu lân cận"},
    {"key": "mogulsmail", "name": "Giáp Đại Hãn", "role": "tank", "desc": "Chịu đòn tích cộng dồn Máu, Giáp & sinh vàng"},
    {"key": "hullcrusher", "name": "Búa Tiến Công", "role": "tank", "desc": "Đứng 1 mình tăng mạnh Máu, Giáp & Kháng phép"},
    {"key": "eternalwinter", "name": "Mùa Đông Vĩnh Cửu", "role": "tank", "desc": "Làm chậm tốc đánh và đóng băng kẻ tấn công"},
    {"key": "animaVisage", "name": "Giáp Tâm Linh (Tạo Tác)", "role": "tank", "desc": "Hồi % máu tối đa mỗi giây cho Main Tank"},
    {"key": "witend", "name": "Đao Tím", "role": "ad", "desc": "Đòn đánh gây sát thương phép và hồi máu cực mạnh"},
    {"key": "mittens", "name": "Găng Tay Mùa Đông", "role": "bruiser", "desc": "Tăng tốc đánh, giảm sát thương nhận & miễn làm chậm"},
]


def strip_accents(text: str) -> str:
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_champ_key(raw: str) -> str:
    """Normalize any Riot/MetaTFT/filename champion ID to canonical lowercase key.

    Examples:
        'DA_19_Ahri' -> 'ahri'
        'DA_Seraphine19_Indie' -> 'seraphine'
        'DA_KSante19' -> 'ksante'
        'TFT19_Draven' -> 'draven'
        '4_Leona.png' -> 'leona'
    """
    if not raw:
        return ""
    s = str(raw).strip()
    s = re.sub(r"\.(png|jpg|bin|webp)$", "", s, flags=re.I)
    s = re.sub(r"^\d+_", "", s)
    s = re.sub(r"^(?:DA_|TFT\d*_|TFT_)", "", s, flags=re.I)
    s = re.sub(r"^\d+_", "", s)
    s = re.sub(r"(?:19|18|17|16|15|14|13)(?:_[A-Za-z0-9]+)?$", "", s)
    s = re.sub(r"_(?:Base|Indie|RisingStar|Superstar|TrueDamage|KDA|Small|Big)$", "", s, flags=re.I)
    s = strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    aliases = {
        "nunuwillump": "nunu",
        "monkeyking": "wukong",
        "ngokhong": "wukong",
        "jarvaniv": "jarvan",
        "drmundo": "drmundo",
        "kogmaw": "kogmaw",
        "reksai": "reksai",
        "chogath": "chogath",
        "khazix": "khazix",
        "velkoz": "velkoz",
        "kaisa": "kaisa",
        "belveth": "belveth",
        "ksante": "ksante",
        "leesin": "leesin",
        "missfortune": "missfortune",
        "twistedfate": "twistedfate",
        "tahmkench": "tahmkench",
        "aurelionsol": "aurelionsol",
        "xinzhao": "xinzhao",
        "masteryi": "masteryi",
        "seraphineindie": "seraphine",
        "seraphinerisingstar": "seraphine",
        "seraphinesuperstar": "seraphine",
        "akalitruedamage": "akali",
        "akalikda": "akali",
    }
    return aliases.get(s, s)


def normalize_item_key(raw: str) -> str:
    """Normalize Riot/MetaTFT item apiName to canonical lowercase key."""
    if not raw:
        return ""
    s = str(raw).strip()
    s = re.sub(r"\.(png|jpg|bin|webp)$", "", s, flags=re.I)
    s = re.sub(r"^(?:DA_Component_|DA_Item_|DA_Consumable_|DA_|TFT\d*_Item_|TFT_Item_|Component_|Consumable_)", "", s, flags=re.I)
    s = strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    aliases = {
        "powergauntlet": "strikersflail",
        "leviathan": "nashorstooth",
        "redemption": "spiritvisage",
        "frozenheart": "protectorsvow",
        "statikkshiv": "voidstaff",
        "runaanshurricane": "krakensfury",
        "giantslayer": "madredsbloodrazor",
        "edgeofnight": "guardianangel",
        "handofjustice": "unstableconcoction",
        "evenshroud": "spectralgauntlet",
        "nightharvester": "steadfastheart",
    }
    return aliases.get(s, s)


def classify_item_power(api_name: str) -> float:
    """Score an item from TFTEoGStats.json for board strength calculation."""
    s = (api_name or "").lower()
    if any(k in s for k in ("consumable", "cosmetic", "remover", "reforger", "duplicator")):
        return 0.0
    if "radiant" in s:
        return 34.0
    if "artifact" in s or "ornn" in s:
        return 27.0
    if "tactician" in s:
        return 24.0
    if "emblem" in s:
        return 18.5
    if "component" in s or normalize_item_key(s) in BASE_COMPONENTS_VI:
        return 8.0
    return 21.5


def classify_champion_role(role_str: str, traits: List[str], attack_range: int = 1) -> str:
    """Classify champion as 'tank' | 'ap' | 'ad' | 'bruiser'."""
    r = (role_str or "").lower()
    if "tank" in r:
        return "tank"
    if "magic" in r or "caster" in r:
        return "ap"
    if "fighter" in r or "reaper" in r or "assassin" in r:
        return "bruiser" if attack_range <= 2 else "ad"
    if "attack" in r or "marksman" in r or "carry" in r:
        return "ad"
    t_join = " ".join(strip_accents(t).lower() for t in traits)
    if any(w in t_join for w in ("ve si", "dung si", "dau si", "ho ve", "do don", "giam sat", "bodyguard", "juggernaut", "bruiser", "sentinel")):
        return "tank"
    if any(w in t_join for w in ("phap su", "hoc gia", "thuat su", "arcanist", "spellweaver", "mage", "evoker")):
        return "ap"
    return "ad" if attack_range >= 3 else "bruiser"


def calc_roll_odds(
    level: int,
    target_cost: int,
    remaining_copies: int,
    total_same_cost_pool: int = 220,
    slots: int = 5,
) -> float:
    """Calculate exact probability (0..100%) of hitting >= 1 target copy in a 5-slot roll."""
    lvl = max(1, min(11, int(level)))
    cost_tier = 5 if target_cost >= 5 else max(1, min(5, int(target_cost)))
    tier_prob = SHOP_ODDS.get(lvl, SHOP_ODDS[8]).get(cost_tier, 0.0)
    if tier_prob <= 0.0 or remaining_copies <= 0 or total_same_cost_pool <= 0:
        return 0.0
    p_single = tier_prob * min(1.0, remaining_copies / max(1, total_same_cost_pool))
    p_miss = (1.0 - p_single) ** slots
    return round((1.0 - p_miss) * 100.0, 2)


def win_chance_logistic(my_power: float, enemy_power: float) -> float:
    """Convert board power delta to realistic TFT win probability (3%..97%)."""
    base = max(12.0, (my_power + enemy_power) * 0.5)
    rel_diff = (my_power - enemy_power) / base
    prob = 1.0 / (1.0 + math.exp(-4.75 * rel_diff))
    return round(max(3.0, min(97.0, prob * 100.0)), 1)
