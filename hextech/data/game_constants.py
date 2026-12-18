"""TFT Set 19 game constants: pool sizes, shop odds, XP table, item recipes, artifacts, normalizers."""

from __future__ import annotations

from functools import lru_cache
import math
import re
import unicodedata
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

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
    7: {1: 0.16, 2: 0.30, 3: 0.43, 4: 0.10, 5: 0.01},
    8: {1: 0.17, 2: 0.24, 3: 0.32, 4: 0.24, 5: 0.03},
    9: {1: 0.15, 2: 0.18, 3: 0.25, 4: 0.30, 5: 0.12},
    10: {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.25},
    11: {1: 0.01, 2: 0.02, 3: 0.12, 4: 0.50, 5: 0.35},
}

EXP_PER_LEVEL: Dict[int, int] = {
    2: 2,
    3: 4,
    4: 8,
    5: 18,
    6: 34,
    7: 58,
    8: 72,
    9: 84,
    10: 100,
}

MAX_XP_TO_LEVEL: Dict[int, int] = {
    2: 2,
    4: 3,
    6: 3,
    8: 4,
    10: 4,
    18: 5,
    20: 5,
    34: 6,
    36: 6,
    48: 7,
    56: 7,
    58: 7,
    60: 7,
    66: 8,
    68: 8,
    72: 8,
    76: 8,
    80: 8,
    84: 9,
    100: 10,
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
    # Set 19 craftable Emblems (Spatula / Frying Pan + Base Component)
    ("bfsword", "spatula"): ("pentakill19emblem", "Ấn Pentakill", "flex"),
    ("chainvest", "spatula"): ("heartsteel19emblem", "Ấn Heartsteel", "flex"),
    ("giantsbelt", "spatula"): ("illbeats19emblem", "Ấn IllBeats", "flex"),
    ("needlesslylargerod", "spatula"): ("kda19emblem", "Ấn K/DA", "flex"),
    ("negatroncloak", "spatula"): ("ionicspark19emblem", "Ấn Ionic Spark", "flex"),
    ("recurvebow", "spatula"): ("virtuosos19emblem", "Ấn Cổ Điển", "flex"),
    ("sparringgloves", "spatula"): ("demonvision19emblem", "Ấn Rock", "flex"),
    ("spatula", "tearofthegoddess"): ("oceansong19emblem", "Ấn Beach Pop", "flex"),
    ("bfsword", "fryingpan"): ("hitmaker19emblem", "Ấn Hitmaker", "flex"),
    ("chainvest", "fryingpan"): ("bodyguard19emblem", "Ấn Vệ Sĩ", "flex"),
    ("fryingpan", "giantsbelt"): ("frontman19emblem", "Ấn Hát Chính", "flex"),
    ("fryingpan", "needlesslylargerod"): ("arcanist19emblem", "Ấn Pháp Sư", "flex"),
    ("fryingpan", "negatroncloak"): ("mosher19emblem", "Ấn Đồ Tể", "flex"),
    ("fryingpan", "recurvebow"): ("swiftstriker19emblem", "Ấn Tốc Kích", "flex"),
    ("fryingpan", "sparringgloves"): ("renegade19emblem", "Ấn Ngoại Đạo", "flex"),
    ("fryingpan", "tearofthegoddess"): ("tftemblemchangeme", "Ấn Phi Thường", "flex"),
}

ITEM_TO_RECIPE: Dict[str, Tuple[str, str]] = {
    v[0]: k for k, v in CRAFT_RECIPES.items()
}
ITEM_ROLE_MAP: Dict[str, str] = {v[0]: v[2] for v in CRAFT_RECIPES.values()}
CRAFTABLE_EMBLEM_RECIPES: Set[Tuple[str, str]] = {
    pair
    for pair, rec in CRAFT_RECIPES.items()
    if ("spatula" in pair or "fryingpan" in pair) and not rec[0].startswith("tacticians")
}
# Ornn / Artifact recommendations grouped by carry/tank role (full Set 19 + classic coverage)
ORNN_ARTIFACTS: List[Dict[str, str]] = [
    {"key": "snipersfocus", "name": "Kính Nhắm Thiện Xạ", "role": "ad", "desc": "+Tầm đánh & Khuếch đại sát thương theo khoảng cách"},
    {"key": "goldcollector", "name": "Thu Thập Chiến Tích", "role": "ad", "desc": "Kết liễu <12% máu & Rơi 1 vàng"},
    {"key": "rapidfirecannon", "name": "Đại Bác Liên Thanh", "role": "ad", "desc": "+Tốc đánh & Tăng tầm đánh mỗi mạng hạ gục"},
    {"key": "fishbones", "name": "Pháo Xương Cá", "role": "ad", "desc": "+2 Tầm đánh, đòn đánh bắn mục tiêu ngẫu nhiên"},
    {"key": "flickerblade", "name": "Đao Chớp", "role": "ad", "desc": "Đòn đánh cộng dồn tốc đánh & tăng AD/AP mỗi 5 đòn"},
    {"key": "gamblersblade", "name": "Kiếm Của Tay Bạc", "role": "ad", "desc": "Tăng tốc đánh theo vàng đang có & tỉ lệ rơi vàng"},
    {"key": "witsend", "name": "Đao Tím", "role": "ad", "desc": "Đòn đánh gây sát thương phép và hồi máu cực mạnh"},
    {"key": "trinityforce", "name": "Tam Hợp Kiếm", "role": "bruiser", "desc": "Tăng toàn diện mọi chỉ số cho Đấu Sĩ / Carry"},
    {"key": "deathsdefiance", "name": "Vũ Điệu Tử Thần", "role": "bruiser", "desc": "Hút máu & giảm sốc sát thương dồn"},
    {"key": "mittens", "name": "Găng Tay Mùa Đông", "role": "bruiser", "desc": "Tăng tốc đánh, giảm sát thương nhận & miễn làm chậm"},
    {"key": "hellfirehatchet", "name": "Rìu Hỏa Ngục", "role": "bruiser", "desc": "Đòn đánh gây thêm sát thương vật lý theo % máu tối đa"},
    {"key": "silvermeredawn", "name": "Chùy Bạch Ngân", "role": "bruiser", "desc": "Miễn nhiễm choáng & đòn đánh làm choáng kẻ địch"},
    {"key": "titanichydra", "name": "Rìu Đại Mãng Xà", "role": "bruiser", "desc": "Đòn đánh lan sát thương vật lý theo % máu tối đa & SMCK"},
    {"key": "suspicioustrenchcoat", "name": "Áo Choàng Mờ Ám", "role": "bruiser", "desc": "Phân thân thành 3 bản sao khi xuống dưới 50% máu"},
    {"key": "prowlersclaw", "name": "Móng Vuốt Ám Muội", "role": "bruiser", "desc": "Lướt tới mục tiêu mới sau khi hạ gục & tăng chí mạng"},
    {"key": "spectralcutlass", "name": "Đao Ma Ám", "role": "bruiser", "desc": "Dịch chuyển sang hàng sau đối thủ đầu giao tranh rồi quay về"},
    {"key": "zhonyasparadox", "name": "Đồng Hồ Cát Zhonya", "role": "ap", "desc": "Bất tử 3s khi dưới 40% máu & AP lớn"},
    {"key": "manazane", "name": "Thánh Kiếm Manazane", "role": "ap", "desc": "Hồi năng lượng liên tục sau lần tung chiêu đầu"},
    {"key": "dawncore", "name": "Lõi Bình Minh", "role": "ap", "desc": "Giảm mạnh năng lượng tối đa sau mỗi lần tung kỹ năng"},
    {"key": "lichbane", "name": "Kiếm Tai Ương", "role": "ap", "desc": "Đòn đánh sau kỹ năng gây thêm sát thương phép"},
    {"key": "ludensecho", "name": "Vọng Âm Luden", "role": "ap", "desc": "Sát thương dư khi hạ gục lan sang mục tiêu lân cận"},
    {"key": "blightingjewel", "name": "Đá Hắc Hóa", "role": "ap", "desc": "Sát thương phép trừ kháng phép & hồi năng lượng khi 0 KP"},
    {"key": "horizonfocus", "name": "Kính Nhắm Ma Pháp", "role": "ap", "desc": "Làm choáng kẻ địch gọi sét gây sát thương theo % máu tối đa"},
    {"key": "seekersarmguard", "name": "Giáp Tay Seeker", "role": "ap", "desc": "Tham gia hạ gục cộng dồn AP, Giáp và Kháng Phép"},
    {"key": "eternalpact", "name": "Khế Ước Vĩnh Hằng", "role": "ap", "desc": "Liên kết đồng minh nhiều máu nhất để tăng hồi năng lượng & AP"},
    {"key": "artifactstatikkshiv", "name": "Dao Điện Statikk", "role": "ap", "desc": "Mỗi đòn đánh thứ 3 phóng sét gây sát thương phép theo AP & tốc đánh"},
    {"key": "statikkshiv", "name": "Dao Điện Statikk", "role": "ap", "desc": "Mỗi đòn đánh thứ 3 phóng sét gây sát thương phép theo AP"},
    {"key": "mogulsmail", "name": "Giáp Đại Hãn", "role": "tank", "desc": "Chịu đòn tích cộng dồn Máu, Giáp & sinh vàng"},
    {"key": "hullcrusher", "name": "Búa Tiến Công", "role": "tank", "desc": "Đứng 1 mình tăng mạnh Máu, Giáp & Kháng phép"},
    {"key": "eternalwinter", "name": "Mùa Đông Vĩnh Cửu", "role": "tank", "desc": "Làm chậm tốc đánh và đóng băng kẻ tấn công"},
    {"key": "animavisage", "name": "Giáp Tâm Linh (Tạo Tác)", "role": "tank", "desc": "Hồi % máu tối đa mỗi giây cho Main Tank"},
    {"key": "talismanofascension", "name": "Bùa Thăng Hoa", "role": "tank", "desc": "Sau thời gian chờ tăng mạnh Máu tối đa & sát thương"},
    {"key": "lightshieldcrest", "name": "Huy Hiệu Thánh Khiên", "role": "tank", "desc": "Định kỳ tạo lá chắn cho đồng minh thấp máu theo Giáp & KP"},
    {"key": "aegisofdawn", "name": "Khiên Hừng Đông", "role": "tank", "desc": "Đánh cắp Giáp kẻ địch xung quanh & hồi máu"},
    {"key": "aegisofdusk", "name": "Khiên Hoàng Hôn", "role": "tank", "desc": "Đánh cắp Kháng Phép kẻ địch xung quanh & gây sát thương phép"},
    {"key": "forbiddenidol", "name": "Dị Vật Tai Ương", "role": "tank", "desc": "Chuyển hóa phần trăm lá chắn thành Máu tối đa vĩnh viễn"},
    {"key": "theindomitable", "name": "Bất Khuất", "role": "tank", "desc": "Tăng mạnh Máu tối đa, không thể cản phá & kéo mục tiêu"},
    {"key": "voidgauntlet", "name": "Găng Hư Không", "role": "tank", "desc": "Tích trữ % Máu tối đa và kích nổ bảo vệ chủ sở hữu"},
    {"key": "innervatinglocket", "name": "Dây Chuyền Tự Lực", "role": "tank", "desc": "Chịu đòn hồi năng lượng & hồi % máu tối đa khi tung chiêu"},
    {"key": "unendingdespair", "name": "Tuyệt Vọng Vô Tận", "role": "tank", "desc": "Khi lá chắn vỡ gây sát thương phép lan xung quanh"},
    {"key": "cappajuice", "name": "Nước Cappa", "role": "flex", "desc": "Cộng dồn mũ tăng SMCK & SMPT theo mỗi lần tham gia hạ gục"},
]
_ORNN_ARTIFACT_KEYS = {a["key"] for a in ORNN_ARTIFACTS}

# Legacy pre-Set-19 Ornn Artifacts retired from active Set 19 pool (kept in ORNN_ARTIFACTS for backward-compatible lookups)
REMOVED_LEGACY_ARTIFACTS: FrozenSet[str] = frozenset({
    "animavisage",
    "eternalwinter",
    "innervatinglocket",
    "prowlersclaw",
    "spectralcutlass",
    "suspicioustrenchcoat",
    "unendingdespair",
})

# All 33 Set 19 Artifact keys + legacy/alias ORNN_ARTIFACTS keys for reliable power scoring
ARTIFACT_ITEM_KEYS: FrozenSet[str] = frozenset({
    # All 33 Set 19 Artifact keys
    "aegisofdawn",
    "aegisofdusk",
    "artifactstatikkshiv",
    "blightingjewel",
    "cappajuice",
    "dawncore",
    "deathsdefiance",
    "eternalpact",
    "fishbones",
    "forbiddenidol",
    "gamblersblade",
    "goldcollector",
    "hellfirehatchet",
    "horizonfocus",
    "hullcrusher",
    "infinityforce",
    "lichbane",
    "lightshieldcrest",
    "ludenstempest",
    "manazane",
    "mittens",
    "mogulsmail",
    "navoriflickerblade",
    "rapidfirecannon",
    "seekersarmguard",
    "silvermeredawn",
    "snipersfocus",
    "talismanofascension",
    "theindomitable",
    "titanichydra",
    "voidgauntlet",
    "witsend",
    "zhonyasparadox",
    # Legacy / canonical alias ORNN_ARTIFACTS keys
    "trinityforce",
    "ludensecho",
    "eternalwinter",
    "animavisage",
    "witend",
    "obsidiancleaver",
    "randuinsomen",
    "diamondhands",
    "suspicioustrenchcoat",
    "corruptedvampiricscepter",
    "prowlersclaw",
    "unendingdespair",
    "innervatinglocket",
    "spectralcutlass",
    "flickerblade",
})

ITEM_VI_NAMES: Dict[str, str] = {
    **BASE_COMPONENTS_VI,
    **{v[0]: v[1] for v in CRAFT_RECIPES.values()},
    **{a["key"]: a["name"] for a in ORNN_ARTIFACTS},
    "powergauntlet": "Chùy Đoản Côn",
    "leviathan": "Nanh Nashor",
    "redemption": "Giáp Tâm Linh",
    "frozenheart": "Lời Thề Hộ Vệ",
    "runaanshurricane": "Cuồng Nộ Kraken",
    "infinityforce": "Tam Hợp Kiếm",
    "ludenstempest": "Vọng Âm Luden",
    "navoriflickerblade": "Đao Chớp",
    "witend": "Đao Tím",
    "artifactstatikkshiv": "Dao Điện Statikk",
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
    "artifactanvil": "Gói Trang Bị Tạo Tác",
    "goldenitemremover": "Nam Châm Hoàng Kim",
    "tomeoftraits": "Sách Chọn Ấn",
    "scissorsalvager": "Máy Tái Chế",
    "luckyitemchest": "Rương Trang Bị May Mắn",
    "radiantluckyitemchest": "Rương Trang Bị Ánh Sáng May Mắn",
    # Set 19 non-craftable (elusive) Emblems
    "choreographer19emblem": "Ấn Biên Đạo",
    "glitterbomb19emblem": "Ấn Hyperpop",
    "jazz19emblem": "Ấn Jazz",
    "juggernaut19emblem": "Ấn Dũng Sĩ",
    "manager19emblem": "Ấn Quản Lý",
    "truedamage19emblem": "Ấn True Damage",
}

CONSUMABLE_KEYS: Set[str] = {
    "magneticremover",
    "goldenitemremover",
    "reforger",
    "championduplicator",
    "lesserchampionduplicator",
    "smallchampionduplicator",
    "lesserduplicator",
    "smallduplicator",
    "masterworkupgrade",
    "itemanvil",
    "componentanvil",
    "artifactanvil",
    "tomeoftraits",
    "scissorsalvager",
    "luckyitemchest",
    "radiantluckyitemchest",
}

NON_EQUIPPABLE_ITEM_HINTS: Tuple[str, ...] = (
    "19uniqueitem",
    "questitem",
    "selector",
    "contract",
    "bard19unique",
    "heavenscale19",
    "dangerousitem",
    "heavenlyprayer",
)

PANDORA_PANIC_HP: int = 25

UNIQUE_PER_CHAMP_ITEMS: Set[str] = {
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
    "snipersfocus",
    "hullcrusher",
    "zhonyasparadox",
    "deathfiregrasp",
    "horizonfocus",
    "innervatinglocket",
    "silvermeredawn",
    "mittens",
    "talismanofascension",
    "fishbones",
    "suspicioustrenchcoat",
    "prowlersclaw",
    "unendingdespair",
    "seekersarmguard",
    "witsend",
    "lichbane",
    "ludensecho",
    "blightingjewel",
    "mogulsmail",
    "diamondhands",
    "gamblersblade",
    "goldcollector",
    "rapidfirecannon",
    "trinityforce",
    "manazane",
    "deathsdefiance",
    "blacksmithsgloves",
    "eternalwinter",
    "randuinsomen",
    "theindomitable",
    "voidgauntlet",
}

BOARD_DEBUFF_GROUPS: Dict[str, Set[str]] = {
    "burn": {"sunfirecape", "morellonomicon", "redbuff"},
    "shred": {"ionicspark", "voidstaff"},
    "sunder": {"spectralgauntlet", "lastwhisper"},
}

CANT_REFORGE_ITEMS: Set[str] = {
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

RANGE_EXTENDER_ITEMS: Set[str] = {
    "snipersfocus",
    "rapidfirecannon",
    "fishbones",
}

TACTICIAN_ITEMS: Set[str] = {
    "tacticianscrown",
    "tacticianscape",
    "tacticiansshield",
}


@lru_cache(maxsize=2048)
def strip_accents(text: str) -> str:
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


@lru_cache(maxsize=2048)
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


@lru_cache(maxsize=2048)
def normalize_item_key(raw: str) -> str:
    """Normalize Riot/MetaTFT item apiName to canonical lowercase key."""
    if not raw:
        return ""
    s = str(raw).strip()
    s = re.sub(r"\.(png|jpg|bin|webp)$", "", s, flags=re.I)
    s = re.sub(
        r"^(?:DA_Component_|DA_Item_|DA_Consumable_|DA_|TFT\d*_Item_|TFT_Item_|Component_|Consumable_)",
        "",
        s,
        flags=re.I,
    )
    s = strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    if (
        s.startswith("artifact")
        and len(s) > 8
        and s not in ("artifactanvil", "artifactstatikkshiv")
        and not s.endswith("anvil")
    ):
        s = s[8:]
    aliases = {
        "powergauntlet": "strikersflail",
        "leviathan": "nashorstooth",
        "redemption": "spiritvisage",
        "frozenheart": "protectorsvow",
        "runaanshurricane": "krakensfury",
        "giantslayer": "madredsbloodrazor",
        "edgeofnight": "guardianangel",
        "handofjustice": "unstableconcoction",
        "evenshroud": "spectralgauntlet",
        "spectralgauntletradiant": "evenshroudradiant",
        "radiantevenshroud": "evenshroudradiant",
        "nightharvester": "steadfastheart",
        "infinityforce": "trinityforce",
        "ludenstempest": "ludensecho",
        "navoriflickerblade": "flickerblade",
        "witend": "witsend",
    }
    return aliases.get(s, s)


def is_non_equippable_special_item(item_key: str) -> bool:
    """Return True for Set 19 unique/quest/selector/contract items that cannot be equipped onto champions."""
    if not item_key:
        return False
    raw_low = re.sub(r"[^a-z0-9]", "", strip_accents(str(item_key)).lower())
    norm = normalize_item_key(item_key)
    return any(h in raw_low or h in norm for h in NON_EQUIPPABLE_ITEM_HINTS)


def classify_item_power(api_name: str) -> float:
    """Score an item from TFTEoGStats.json for board strength calculation."""
    s = (api_name or "").lower()
    if any(k in s for k in ("consumable", "cosmetic", "remover", "reforger", "duplicator")) or is_non_equippable_special_item(s):
        return 0.0
    if "radiant" in s:
        return 34.0
    norm = normalize_item_key(s)
    if "artifact" in s or "ornn" in s or norm in ARTIFACT_ITEM_KEYS or norm in _ORNN_ARTIFACT_KEYS:
        return 27.0
    if "tactician" in s:
        return 24.0
    if "emblem" in s:
        return 18.5
    if "component" in s or norm in BASE_COMPONENTS_VI:
        return 8.0
    return 21.5


_ASSASSIN_DIVER_KEYS: FrozenSet[str] = frozenset({
    "evelynn",
    "briar",
    "locke",
    "akali",
    "pyke",
    "rakan",
    "kayn",
})

_BACKLINE_SUPPORT_KEYS: FrozenSet[str] = frozenset({
    "sona",
    "lulu",
    "janna",
    "yuumi",
    "bard",
    "twistedfate",
})


def classify_champion_role(role_str: str, traits: List[str], attack_range: int = 1) -> str:
    """Classify champion as 'tank' | 'ap' | 'ad' | 'bruiser' (Set 19 melee/R2 safe)."""
    r = (role_str or "").lower()
    rng = int(attack_range or 1)
    if "tank" in r:
        return "tank"
    if "fighter" in r or "assassin" in r or "reaper" in r:
        return "bruiser" if rng <= 2 else ("ap" if "magic" in r else "ad")
    if rng <= 2:
        if not r:
            t_join = " ".join(strip_accents(t).lower() for t in (traits or []))
            if any(w in t_join for w in ("ve si", "dung si", "ho ve", "do don", "giam sat", "bodyguard", "juggernaut", "sentinel", "warden", "bastion")):
                return "tank"
        return "bruiser"
    if "magic" in r:
        return "ap"
    if "attack" in r:
        return "ad"
    if "caster" in r:
        return "ap"
    if "marksman" in r or "carry" in r:
        return "ad"
    t_join = " ".join(strip_accents(t).lower() for t in (traits or []))
    if any(w in t_join for w in ("phap su", "hoc gia", "thuat su", "arcanist", "spellweaver", "mage", "evoker")):
        return "ap"
    return "ad" if rng >= 3 else "bruiser"


def classify_positioning_archetype(
    raw_role: str,
    traits: List[str],
    attack_range: int = 1,
    champ_key: str = "",
) -> str:
    """Classify champion into a Challenger Set 19 positioning archetype.

    Returns one of:
        'tank' | 'assassin_diver' | 'bruiser' | 'midrange' | 'backline_support' | 'backline_carry'
    """
    r = (raw_role or "").lower()
    rng = int(attack_range or 1)
    ck = normalize_champ_key(champ_key)
    if "tank" in r:
        return "tank"
    if not r and rng <= 1:
        t_join = " ".join(strip_accents(t).lower() for t in (traits or []))
        if any(w in t_join for w in ("ve si", "dung si", "ho ve", "do don", "giam sat", "bodyguard", "juggernaut", "sentinel", "warden", "bastion")):
            return "tank"
    if "assassin" in r or ck in _ASSASSIN_DIVER_KEYS:
        return "assassin_diver"
    if rng <= 1:
        return "bruiser"
    if rng == 2:
        return "midrange"
    if "support" in r or ck in _BACKLINE_SUPPORT_KEYS:
        return "backline_support"
    return "backline_carry"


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
