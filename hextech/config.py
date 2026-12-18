"""Configuration, persistence, paths, and VI/EN localization."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

_LOGGER = logging.getLogger(__name__)
_CONFIG_SAVE_LOCK = threading.RLock()

_INT_CLAMP_BOUNDS: Dict[str, Tuple[int, int]] = {
    "roll_delay_ms": (150, 2000),
    "eco_threshold": (0, 100),
    "overlay_w": (320, 2400),
    "overlay_h": (120, 900),
}
_FLOAT_CLAMP_BOUNDS: Dict[str, Tuple[float, float]] = {
    "match_threshold": (0.45, 0.98),
}
_RECT_LIST_KEYS = {"vung_cua_hang", "vung_vang"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ICONS_CHAMP_DIR = CACHE_DIR / "champions"
ICONS_ITEM_DIR = CACHE_DIR / "items"
ICONS_AUGMENT_DIR = CACHE_DIR / "augments"
DIGIT_TEMPLATES_DIR = DATA_DIR / "digit_templates"
SOUNDS_DIR = DATA_DIR / "sounds"
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = DATA_DIR / "datasets"

CONFIG_FILE = DATA_DIR / "bot_config.json"
BOARD_POS_FILE = DATA_DIR / "vitri_tuong.json"
COMP_ITEM_PLANS_FILE = DATA_DIR / "comp_item_plans.json"
CUSTOM_TEMPLATES_DIR = DATA_DIR / "custom_templates"


def ensure_dirs() -> None:
    for d in (
        DATA_DIR,
        CACHE_DIR,
        ICONS_CHAMP_DIR,
        ICONS_ITEM_DIR,
        ICONS_AUGMENT_DIR,
        DIGIT_TEMPLATES_DIR,
        SOUNDS_DIR,
        MODELS_DIR,
        DATASET_DIR,
        CUSTOM_TEMPLATES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class BotConfig:
    language: str = "vi"
    season: str = "19"
    resolution: str = "1920x1080"

    # Global Hotkeys
    hotkey_auto: str = "f2"
    hotkey_xa: str = "f3"
    hotkey_roll: str = "f4"
    hotkey_scout: str = "f5"
    hotkey_ai: str = "f5"  # Legacy compatibility; unbound in BotRunner
    hotkey_panic: str = "pause"  # Global emergency stop hotkey (aborts active drags & automation)
    hotkey_cat: str = "f6"
    hotkey_dinh_vi: str = "f7"
    hotkey_dinh_vi_vang: str = "f8"
    hotkey_overlay: str = "f9"
    hotkey_dao: str = "f10"
    hotkey_dinh_vi_bc: str = "f11"
    hotkey_prev_team: str = "f12"
    hotkey_next_team: str = "page down"

    # ROI Calibration (1920x1080 defaults, overridden by Auto-ROI when enabled)
    auto_roi_standalone: bool = True
    vung_cua_hang: List[int] = field(default_factory=lambda: [540, 876, 1038, 203])
    vung_vang: List[int] = field(default_factory=lambda: [908, 878, 64, 34])
    start_x: int = 500
    start_y: int = 450
    hex_w: int = 135
    hex_h: int = 110
    board_nudge_x: int = 0
    board_nudge_y: int = 0

    # Automation tuning
    safe_copilot_mode: bool = True  # Hard-locks ALL synthetic mouse/keyboard input (100% read-only HUD mode)
    dnd_mode: bool = True  # Do-Not-Disturb: hides overlays/HUDs, mutes sound, blocks hotkeys outside TFT
    dnd_minimize_to_tray: bool = True  # Minimize main window cleanly to system tray when DND is active
    agent_shadow_hud: bool = True   # Renders Computer-Use planned arrows click-through (0 Win32 clicks in Safe Mode)
    agent_autoplay_enabled: bool = False  # Full 22+ op Computer-Use Closed-Loop executor (only unlockable outside Safe Mode)
    eco_threshold: int = 50
    play_style_override: str = "auto"  # "auto" | "lvl 5" | "lvl 6" | "lvl 7" | "Fast 8" | "Fast 9"
    roll_delay_ms: int = 900
    auto_accept: bool = False
    auto_match_toggle: bool = False
    auto_roll_eco: bool = False
    show_overlay_on_start: bool = True
    overlay_pinned: bool = False
    show_pool_hud: bool = True
    auto_flex_comp: bool = False
    auto_orb_pickup: bool = True
    strict_bis_crafting: bool = True
    qwen_enabled: bool = False
    sound_enabled: bool = True
    match_threshold: float = 0.72
    custom_yaml_path: str = ""

    # Persisted window & overlay geometry
    overlay_x: int = -1
    overlay_w: int = 920
    overlay_h: int = 268

    def save(self, path: Path = CONFIG_FILE) -> None:
        with _CONFIG_SAVE_LOCK:
            ensure_dirs()
            _atomic_write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path = CONFIG_FILE) -> "BotConfig":
        with _CONFIG_SAVE_LOCK:
            ensure_dirs()
            if not path.exists():
                cfg = cls()
                cfg.save(path)
                return cfg
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError(f"Expected JSON object in {path.name}, got {type(raw).__name__}")
                defaults = asdict(cls())
                filtered: Dict[str, Any] = {}
                for k, default_val in defaults.items():
                    if k in raw:
                        filtered[k] = _coerce_config_value(raw[k], default_val, key=k)
                return cls(**filtered)
            except Exception as exc:
                bak_path = path.with_name(f"{path.stem}.corrupt.bak")
                try:
                    os.replace(str(path), str(bak_path))
                except Exception:
                    try:
                        shutil.copy2(str(path), str(bak_path))
                    except Exception:
                        pass
                warn_msg = (
                    f"[HextechTFT] Warning: Failed to parse config '{path}' ({exc}); "
                    f"backed up corrupt file to '{bak_path}' and fell back to defaults."
                )
                _LOGGER.warning(warn_msg)
                return cls()


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON to a PID/thread-unique temp file then atomically replace target path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(path))
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        raise


def _coerce_config_value(raw_val: Any, default_val: Any, key: str = "") -> Any:
    """Safely validate/coerce a loaded JSON field to match default_val's type & numeric bounds, falling back to default_val."""
    if raw_val is None:
        return copy.deepcopy(default_val)
    if isinstance(default_val, bool):
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)) and math.isfinite(float(raw_val)):
            return bool(raw_val)
        if isinstance(raw_val, str):
            s = raw_val.strip().lower()
            if s in ("true", "1", "yes", "on"):
                return True
            if s in ("false", "0", "no", "off"):
                return False
        return default_val
    if isinstance(default_val, int):
        if isinstance(raw_val, bool):
            return default_val
        try:
            if isinstance(raw_val, float):
                if not math.isfinite(raw_val):
                    return default_val
                val_i = int(round(raw_val))
            else:
                val_i = int(raw_val)
        except (TypeError, ValueError, OverflowError):
            return default_val
        if key in _INT_CLAMP_BOUNDS:
            lo_i, hi_i = _INT_CLAMP_BOUNDS[key]
            val_i = max(lo_i, min(hi_i, val_i))
        return val_i
    if isinstance(default_val, float):
        if isinstance(raw_val, bool):
            return default_val
        try:
            f = float(raw_val)
            if not math.isfinite(f):
                return default_val
        except (TypeError, ValueError, OverflowError):
            return default_val
        if key in _FLOAT_CLAMP_BOUNDS:
            lo_f, hi_f = _FLOAT_CLAMP_BOUNDS[key]
            f = max(lo_f, min(hi_f, f))
        return f
    if isinstance(default_val, str):
        return raw_val if isinstance(raw_val, str) else default_val
    if isinstance(default_val, list):
        if not isinstance(raw_val, (list, tuple)):
            return copy.deepcopy(default_val)
        if default_val and all(isinstance(x, int) and not isinstance(x, bool) for x in default_val):
            if len(raw_val) != len(default_val):
                return copy.deepcopy(default_val)
            coerced_ints: List[int] = []
            for item in raw_val:
                if isinstance(item, bool):
                    return copy.deepcopy(default_val)
                try:
                    coerced_ints.append(int(item))
                except (TypeError, ValueError, OverflowError):
                    return copy.deepcopy(default_val)
            is_rect_field = (
                key in _RECT_LIST_KEYS
                or (len(coerced_ints) == 4 and default_val[2] > 0 and default_val[3] > 0)
            )
            if is_rect_field and (coerced_ints[2] <= 0 or coerced_ints[3] <= 0):
                return copy.deepcopy(default_val)
            return coerced_ints
        return list(raw_val)
    return copy.deepcopy(default_val)


def load_board_positions(path: Path = BOARD_POS_FILE) -> Dict[str, Tuple[int, int]]:
    with _CONFIG_SAVE_LOCK:
        ensure_dirs()
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            out: Dict[str, Tuple[int, int]] = {}
            for k, v in raw.items():
                if (
                    isinstance(v, (list, tuple))
                    and len(v) == 2
                    and not isinstance(v[0], bool)
                    and not isinstance(v[1], bool)
                ):
                    try:
                        out[str(k)] = (int(v[0]), int(v[1]))
                    except (TypeError, ValueError, OverflowError):
                        continue
            return out
        except Exception:
            return {}


def save_board_positions(pos: Dict[str, Tuple[int, int]], path: Path = BOARD_POS_FILE) -> None:
    with _CONFIG_SAVE_LOCK:
        ensure_dirs()
        serializable = {str(k): [int(v[0]), int(v[1])] for k, v in pos.items()}
        _atomic_write_json(path, serializable)


def load_comp_item_plans(path: Path = COMP_ITEM_PLANS_FILE) -> Dict[str, Dict[str, Any]]:
    """Thread-safely load persisted CompItemPlan blueprints keyed by comp_id."""
    with _CONFIG_SAVE_LOCK:
        ensure_dirs()
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            out: Dict[str, Dict[str, Any]] = {}
            for k, v in raw.items():
                if isinstance(v, dict):
                    out[str(k)] = dict(v)
            return out
        except Exception:
            return {}


def save_comp_item_plans(
    plans: Dict[str, Dict[str, Any]],
    path: Path = COMP_ITEM_PLANS_FILE,
) -> None:
    """Thread-safely and atomically persist CompItemPlan blueprints to disk."""
    with _CONFIG_SAVE_LOCK:
        ensure_dirs()
        serializable: Dict[str, Dict[str, Any]] = {
            str(k): dict(v)
            for k, v in (plans or {}).items()
            if isinstance(v, dict)
        }
        _atomic_write_json(path, serializable)


STRINGS: Dict[str, Dict[str, str]] = {
    "vi": {
        "app_title": "Hextech TFT - MÙA {season}",
        "riot_checking": "👤 Riot: Đang kiểm tra...",
        "riot_offline": "⚪ Client TFT/LMHT: Chưa chạy",
        "auto_accept": "Tự chấp nhận trận",
        "auto_match": "Tự bật/tắt theo trận",
        "ready_status": "SẴN SÀNG  •  VÀNG {gold}  •  ECO {eco}",
        "start_auto": "BẮT ĐẦU AUTO  [{hk}]",
        "stop_auto": "DỪNG AUTO  [{hk}]",
        "start_xa": "XẢ VÀNG  [{hk}]",
        "stop_xa": "DỪNG XẢ  [{hk}]",
        "season": "Mùa",
        "resolution": "Độ phân giải",
        "eco": "Ngưỡng ECO",
        "roll_speed": "Nhịp roll",
        "auto_roll": "Tự roll eco  [{hk}]",
        "show_hud": "Hiện bảng HUD  [{hk}]",
        "auto_roi": "Tự nhận Shop & Vàng (TFT)",
        "pool_hud": "Overlay Bể Tướng & Tỉ Lệ Thắng",
        "guide": "HƯỚNG DẪN",
        "settings": "CÀI ĐẶT",
        "lang_switch": "VI / EN",
        "target_comp": "ĐỘI HÌNH MỤC TIÊU",
        "search_placeholder": "Tìm tướng hoặc dán mã đội hình...",
        "import_code": "NHẬP MÃ",
        "sync_riot": "ĐỒNG BỘ ĐỘI HÌNH",
        "sync_cfg": "CẤU HÌNH GAME",
        "clear_sel": "BỎ CHỌN",
        "comp_label": "Đội hình:",
        "select_comp_placeholder": "Chọn đội hình Meta / Trong game...",
        "pick_comp": "CHỌN ĐỘI HÌNH",
        "cost_filter": "Lọc bậc:",
        "all": "Tất cả",
        "trait_filter": "Tộc/Hệ:",
        "all_traits": "Tất cả Tộc/Hệ",
        "select_trait": "+ Chọn hệ",
        "system_ready": "Hệ thống đã sẵn sàng.",
        "tier_prefix": "TƯỚNG BẬC",
        "select_all": "Chọn hết",
        "meta_picker_title": "📋 Bảng Chọn Đội Hình Meta TFT",
        "sync_metatft": "Đồng bộ MetaTFT",
        "settings_title": "Cài Đặt Nâng Cao",
        "guide_title": "📖 Hướng Dẫn Sử Dụng Hextech TFT",
        "artifact_title": "👑 Gợi Ý Cổ Vật / Tạo Tác Tối Ưu",
        "board_title": "⬡ SA BÀN TỰ ĐỘNG (4×7)",
    },
    "en": {
        "app_title": "Hextech TFT - SET {season}",
        "riot_checking": "👤 Riot: Checking...",
        "riot_offline": "⚪ TFT/LoL Client: Offline",
        "auto_accept": "Auto Accept Match",
        "auto_match": "Auto Toggle In-Match",
        "ready_status": "READY  •  GOLD {gold}  •  ECO {eco}",
        "start_auto": "START AUTO  [{hk}]",
        "stop_auto": "STOP AUTO  [{hk}]",
        "start_xa": "ROLL DOWN  [{hk}]",
        "stop_xa": "STOP ROLL DOWN  [{hk}]",
        "season": "Set",
        "resolution": "Resolution",
        "eco": "ECO Floor",
        "roll_speed": "Roll Delay",
        "auto_roll": "Auto Eco Roll  [{hk}]",
        "show_hud": "Toggle Overlay  [{hk}]",
        "auto_roi": "Auto Shop & Gold ROI (TFT)",
        "pool_hud": "Pool & Win-Chance HUD",
        "guide": "GUIDE",
        "settings": "SETTINGS",
        "lang_switch": "EN / VI",
        "target_comp": "TARGET COMPOSITION",
        "search_placeholder": "Search champion or paste Team Planner code...",
        "import_code": "IMPORT CODE",
        "sync_riot": "SYNC RIOT TEAMS",
        "sync_cfg": "GAME CONFIG",
        "clear_sel": "CLEAR",
        "comp_label": "Comp:",
        "select_comp_placeholder": "Select Meta / In-Game Comp...",
        "pick_comp": "BROWSE COMPS",
        "cost_filter": "Cost:",
        "all": "All",
        "trait_filter": "Trait:",
        "all_traits": "All Traits",
        "select_trait": "+ Pick Trait",
        "system_ready": "System ready.",
        "tier_prefix": "COST",
        "select_all": "Select All",
        "meta_picker_title": "📋 Meta TFT Composition Picker",
        "sync_metatft": "Sync MetaTFT",
        "settings_title": "Advanced Settings",
        "guide_title": "📖 Hextech TFT User Guide",
        "artifact_title": "👑 Optimal Ornn Artifacts Advisor",
        "board_title": "⬡ TACTICAL BOARD (4×7)",
    },
}


def tr(lang: str, key: str, **kwargs) -> str:
    table = STRINGS.get(lang, STRINGS["vi"])
    text = table.get(key, STRINGS["vi"].get(key, key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
