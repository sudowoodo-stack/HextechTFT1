"""Multi-threaded BotRunner coordinator: Hotkeys, Auto-Buy/Roll/RollDown, 30FPS Pool Tracker, Scout7, Auto-Accept."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, is_dataclass
import inspect
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import keyboard
import numpy as np
from PySide6.QtCore import QObject, Signal

from ..agent import PLANNING_ONLY_ACTIONS, ActionType, AgentAction, ClosedLoopExecutor, SetOfMarksGrounder, TacticalFSMPlanner

try:
    from ..agent import ActionInvariantValidator
except ImportError:
    ActionInvariantValidator = None  # type: ignore[assignment,misc]
from ..config import BotConfig

try:
    from ..config import CACHE_DIR, load_comp_item_plans, save_comp_item_plans
except ImportError:
    try:
        from ..config import load_comp_item_plans, save_comp_item_plans
    except ImportError:
        load_comp_item_plans = None  # type: ignore[assignment]
        save_comp_item_plans = None  # type: ignore[assignment]
    try:
        from ..config import CACHE_DIR
    except ImportError:
        CACHE_DIR = None  # type: ignore[assignment]
from ..data.event_stream import TFTLogEventStream
from ..data.game_constants import BASE_COMPONENTS_VI, CONSUMABLE_KEYS, normalize_champ_key, normalize_item_key, strip_accents
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..data.riot_client import RiotClientBridge, check_uipi_elevation_mismatch, is_tft_standalone_running
from ..vision.auto_roi import TFTAutoROI
from ..vision.capture import close_mss, grab_region_bgr

try:
    from ..vision.capture import grab_subregions_bgr
except ImportError:
    grab_subregions_bgr = None  # type: ignore[assignment]
from ..vision.live_pool import TFTLivePoolTracker
from ..vision.ocr import TFTOcrEngine
from ..vision.scanners import BoardVisionScanner, ItemBenchScanner, ShopTemplateScanner
from .controller import TFTActionController, get_cursor_pos, is_any_mouse_button_held, is_left_mouse_held
from .game_state import TFTGameStateTracker
from .llm_advisor import QwenLLMAdvisor
from .planners import (
    ArtifactAdvisor,
    AugmentAdvisor,
    AugmentContext,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    Scout7Analyzer,
    build_counter_positioning,
    parse_stage,
)

try:
    from .planners import is_frontline_champ
except ImportError:
    is_frontline_champ = None  # type: ignore[assignment]

try:
    from .planners import infer_play_style, is_board_stabilized
except ImportError:
    infer_play_style = None  # type: ignore[assignment]
    is_board_stabilized = None  # type: ignore[assignment]

try:
    from .planners import CompItemPlan
except ImportError:
    CompItemPlan = None  # type: ignore[assignment,misc]

try:
    from ..vision.scanners import AugmentModalScanner
except ImportError:
    AugmentModalScanner = None  # type: ignore[assignment,misc]

try:
    from ..data.game_constants import MAX_XP_TO_LEVEL
except ImportError:
    MAX_XP_TO_LEVEL = {2: 2, 4: 3, 8: 4, 18: 5, 34: 6, 58: 7, 72: 8, 84: 9, 100: 10}

try:
    from .carousel import CarouselNavigator, CarouselRingTracker
except ImportError:
    CarouselRingTracker = None  # type: ignore[assignment,misc]
    CarouselNavigator = None  # type: ignore[assignment,misc]

try:
    from .build_path import ActiveStepGuide, StageGuidePlanner
except ImportError:
    ActiveStepGuide = None  # type: ignore[assignment,misc]
    StageGuidePlanner = None  # type: ignore[assignment,misc]

try:
    from ..data.tier_s_plans import TIER_S_BLUEPRINTS, get_tier_s_blueprint
except ImportError:
    TIER_S_BLUEPRINTS = {}  # type: ignore[assignment]
    get_tier_s_blueprint = None  # type: ignore[assignment]

VALID_PLAY_STYLES: Tuple[str, ...] = ("auto", "lvl 5", "lvl 6", "lvl 7", "Fast 8", "Fast 9")


def _filter_supported_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter kwargs to those accepted by `fn` (passes all through if `fn` accepts **kwargs)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _call_compat(
    fn: Any,
    pos_args: Tuple[Any, ...],
    base_kwargs: Dict[str, Any],
    opt_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Call `fn(*pos_args, **base_kwargs, **supported_opt)` safely across parallel-evolving or wrapped callables."""
    merged = dict(base_kwargs)
    filtered_opt = _filter_supported_kwargs(fn, opt_kwargs or {})
    merged.update(filtered_opt)
    while True:
        try:
            return fn(*pos_args, **merged)
        except TypeError as exc:
            msg = str(exc)
            dropped = False
            for k in list(filtered_opt.keys()):
                if f"'{k}'" in msg or f'"{k}"' in msg:
                    merged.pop(k, None)
                    filtered_opt.pop(k, None)
                    dropped = True
                    break
            if dropped:
                continue
            if filtered_opt:
                for k in list(filtered_opt.keys()):
                    merged.pop(k, None)
                filtered_opt.clear()
                continue
            raise


class BotRunner(QObject):
    """Coordinates all background loops, hotkeys, and thread-safe GUI/HUD update signals."""

    log_signal = Signal(str)
    status_signal = Signal(object)      # {gold, level, auto, xa, roll, orb, flex, qwen, lmb_held}
    riot_status_signal = Signal(object) # {riot_id, client, phase, status_text}
    pool_hud_signal = Signal(object)    # live pool overlay data (win chance, players, shop badges, board badges)
    item_hud_signal = Signal(object)    # structured item craft advice for top-left HUD
    augment_hud_signal = Signal(object) # [] when closed, or rich Challenger Augment HUD dict payload when open
    scout_toast_signal = Signal(object) # F5 scout report toast payload
    board_scan_signal = Signal(object)  # [(r, c), ...] detected ally units on 28-hex board
    ghost_board_signal = Signal(object) # {(r, c): display_name} MetaTFT positioning ghost
    shadow_plan_signal = Signal(object) # {window, actions, phase, safe_mode} Computer-Use Shadow Dry-Run HUD
    armory_hud_signal = Signal(object)  # [(rect, badge_text, color_hex), ...] for 4/5-slot Armory/Anvil modal
    auto_pivot_signal = Signal(object)  # MetaComp emitted when Auto-Flex pivots uncontested S-Tier comp
    foreground_signal = Signal(bool, bool)  # (is_tft_foreground, is_app_foreground) for DND zero-disturbance gating
    s_tier_signal = Signal(object)      # [(MetaComp, score, reason), ...] top 3 1-click comps
    step_guide_signal = Signal(dict)    # ActiveStepGuide UI dict for Live 4-Stage Build Stepper & Unlock HUD
    teamplanner_changed_signal = Signal()
    hotkey_action_signal = Signal(str)  # UI-thread hotkey actions

    def __init__(self, cfg: BotConfig, db: MetaTFTDatabase) -> None:
        super().__init__()
        self.cfg = cfg
        self.db = db
        self.roi = TFTAutoROI(cfg.board_nudge_x, cfg.board_nudge_y)
        self.ocr = TFTOcrEngine()
        self.shop_scanner = ShopTemplateScanner(ocr=self.ocr)
        self.item_scanner = ItemBenchScanner()
        self.aug_scanner = AugmentModalScanner() if AugmentModalScanner is not None else None
        self.riot = RiotClientBridge()
        self.event_stream = TFTLogEventStream(start_at_end=True)
        self._event_lock = threading.Lock()
        self._event_dispatch_lock = threading.Lock()
        self._modal_lock = threading.Lock()
        self._toggle_lock = threading.Lock()
        self._orb_lock = threading.RLock()
        self._event_stream_bootstrapped: bool = False
        self._pending_bot_buys: Dict[str, deque] = {}
        self._log_matched_buys: Dict[str, float] = {}
        self._recent_bot_buys: Dict[str, float] = {}  # legacy compat shim (tests)
        self._recent_vision_buys: Dict[str, float] = {}
        self._recent_log_buys: Dict[str, float] = {}
        self._action_in_flight: bool = False
        self._scout_lock = threading.Lock()
        self._manual_scout_active: bool = False
        self._comp_fetch_lock = threading.Lock()
        self._fetching_comp_ids: Set[str] = set()
        self._worker_threads: List[threading.Thread] = []
        self._started: bool = False
        self.live_pool = TFTLivePoolTracker(db)
        self.state = TFTGameStateTracker()
        self.dnd_mode = bool(getattr(cfg, "dnd_mode", True))
        self.controller = TFTActionController(
            self.roi,
            safe_mode=cfg.safe_copilot_mode,
            dnd_mode=self.dnd_mode,
        )

        # Strategic planners
        self.augment_advisor = AugmentAdvisor(db)
        self.item_planner = ItemCraftPlanner(db)
        self.artifact_advisor = ArtifactAdvisor(db)
        self.scout_analyzer = Scout7Analyzer(db)
        self.comp_selector = DynamicCompSelector(db)
        self.llm_advisor = QwenLLMAdvisor(log_cb=self.emit_log, db=self.db)
        try:
            self.stage_guide_planner = StageGuidePlanner(self.db) if StageGuidePlanner is not None else None
        except Exception:
            self.stage_guide_planner = None
        self._step_guide_lock = threading.RLock()
        self._latest_step_guide: Optional[Any] = None
        self._last_emitted_step_sig: Optional[Tuple[Any, ...]] = None
        self._last_ghost_step_sig: Optional[Tuple[Any, ...]] = None

        # Computer-Use Agent Stack (26 Symbolic Ops, SoM Grounder, FSM Planner, Closed-Loop Executor)
        self.som_grounder = SetOfMarksGrounder()
        self.fsm_planner = TacticalFSMPlanner(
            db,
            self.item_planner,
            self.augment_advisor,
            self.som_grounder,
            comp_selector=self.comp_selector,
        )
        self.agent_executor = ClosedLoopExecutor(
            self.controller,
            self.som_grounder,
            self.state,
            shop_scanner=self.shop_scanner,
            ocr=self.ocr,
            shadow_only=True,
            event_stream=self.event_stream,
            event_poll_fn=self._process_log_events,
        )
        self.carousel_tracker = CarouselRingTracker() if CarouselRingTracker is not None else None
        self.carousel_nav = CarouselNavigator() if CarouselNavigator is not None else None

        # Runtime state flags — NEVER arm live Autoplay on cold start (requires explicit F2 / UI toggle!)
        self._stop_event = threading.Event()
        self._targets_lock = threading.RLock()
        self.safe_mode = bool(cfg.safe_copilot_mode)
        self.shadow_hud_enabled = bool(cfg.agent_shadow_hud)
        self.agent_autoplay_enabled = False
        self.agent_executor.shadow_only = True
        self.agent_executor.match_threshold = float(cfg.match_threshold)
        self.auto_running = False
        self.xa_running = False
        self.auto_roll = False if self.safe_mode else cfg.auto_roll_eco
        self.orb_pickup_enabled = False  # C8: NEVER auto-arm live right-clicks on cold start!
        self.flex_enabled = cfg.auto_flex_comp
        self.mirror_flipped = False
        self.enemy_carry_side = "center"
        self._latest_agent_plan: List[AgentAction] = []
        self._latest_aug_titles: List[str] = []
        self._latest_aug_scan: Optional[Dict[str, Any]] = None
        self._latest_aug_payload: Optional[Dict[str, Any]] = None
        self._last_aug_sig: str = ""
        self._aug_confirm_sig: str = ""
        self._aug_confirm_streak: int = 0
        self._last_aug_scan_ts: float = 0.0
        self._latest_armory_items: List[Dict[str, Any]] = []
        self._anvil_opened_ts: float = 0.0
        self._anvil_opened_until: float = 0.0
        self._armory_suppress_until: float = 0.0
        self._last_armory_sig: str = ""
        self._latest_carousel_ctx: Optional[Dict[str, Any]] = None
        self._carousel_prev_tac: Optional[Tuple[int, int]] = None
        self._carousel_barrier_until: float = 0.0
        self._carousel_clicked_since_tac: bool = False
        self._carousel_locked_track_id: Optional[Any] = None
        self._carousel_prev_orbit_dir: int = 0
        self._carousel_last_click_ts: float = 0.0
        self._carousel_last_wp: Optional[Tuple[int, int]] = None
        self._carousel_last_mode: str = ""
        self._carousel_last_log_ts: float = 0.0
        self._carousel_active_start_ts: float = 0.0
        self._carousel_active_stage_num: int = 0
        self._carousel_last_target_key: str = ""
        self._carousel_scan_frame_idx: int = 0
        self._carousel_est_latency_s: float = 0.16
        self._carousel_last_scan_s: float = 0.0
        self._carousel_prehovered: bool = False
        self._carousel_last_nav_res: Optional[Dict[str, Any]] = None
        self._carousel_scorer_ref: Any = None
        self._carousel_scorer_params: List[inspect.Parameter] = []
        self._carousel_scorer_has_varkw: bool = False
        self._auto_started_by_xa: bool = False
        self._lobby_exit_streak: int = 0
        self._round_timer_s: Optional[int] = None
        self._round_timer_ts: float = 0.0
        self._overall_win_chance: float = 50.0
        self._pivots_used: int = 0
        self._last_fg_pair: Optional[Tuple[bool, bool]] = None
        self._last_tft_fg_ts: float = 0.0
        self._fg_loss_streak: int = 0
        self._tft_regained_fg_ts: float = 0.0
        self._latest_orbs_xy: List[Any] = []
        self._latest_tactician_xy: Optional[Tuple[int, int]] = None
        self._latest_tactician_ts: float = 0.0
        self._latest_unit_bars: List[Tuple[int, int, int, int]] = []
        self._last_orb_target_xy: Optional[Tuple[int, int]] = None
        self._orb_stage_key: str = ""
        self._orb_prev_frame: List[Tuple[int, int, str, float, float, int]] = []
        self._orb_vfx_suppress_until: float = 0.0
        self._orb_fail_counts: Dict[Tuple[int, int], int] = {}
        self._orb_pending_confirm: bool = False
        self._orb_fast_yield_ts: deque = deque()
        self._orb_click_counts: Dict[Tuple[int, int], int] = {}
        self._orb_suppress_until: Dict[Tuple[int, int], float] = {}
        self._orb_blacklist: List[Tuple[int, int]] = []
        self._round_swaps_done: int = 0
        self._round_mirrors_done: int = 0
        self._free_roll_used_stage: str = ""
        self._free_rolls_used_this_stage_count: int = 0
        self._swap_stage_key: str = ""
        self._qwen_init_busy: bool = False
        self._aug_suppress_until: float = 0.0
        self._last_aug_action_ts: float = 0.0
        self._last_armory_action_ts: float = 0.0
        self._last_aug_reroll_ts: float = 0.0
        self._last_combat_exit_ts: float = 0.0
        self._last_carousel_exit_ts: float = 0.0
        self._last_match_reset_ts: float = 0.0
        self._last_item_action_stage: str = ""
        self._warned_3star: set[str] = set()
        self._combat_zero_streak: int = 0
        self._last_gold_ok_ts: float = 0.0
        self._last_shop_stage: str = ""
        self._last_tracker_err_ts: float = 0.0
        self._last_riot_err_ts: float = 0.0

        self.play_style_override: str = self._normalize_play_style_mode(
            str(getattr(cfg, "play_style_override", "auto") or "auto")
        )
        self._pandora_items_detected: bool = False
        self._pandora_prev_stage: str = ""
        self._pandora_prev_bench_items: List[str] = []
        self._pandora_prev_equipped_total: int = 0
        self._pandora_morph_streak: int = 0
        self._round_spell_champs: set[str] = set()
        self._force_item_scan: bool = False
        self._last_seen_aug_cards: List[Dict[str, Any]] = []
        self._user_clicked_aug_idx: Optional[int] = None

        self._carousel_lock = threading.RLock()
        self._hud_thumb_lock = threading.Lock()
        self._hud_roi_thumbs: Dict[str, Tuple[np.ndarray, float]] = {}
        self._status_emit_lock = threading.Lock()
        self._last_emitted_status: Optional[Dict[str, Any]] = None
        self._last_status_emit_ts: float = 0.0
        self.target_champs: List[str] = []
        self.active_comp: Optional[MetaComp] = None
        self.active_item_plan: Optional[Any] = None
        self._active_item_plan_had_meta_items: bool = False
        self._last_seen_human_drag_ts: float = 0.0
        self.current_gold: Optional[int] = None
        self.current_level: int = 1
        self.detected_board_hexes: List[Tuple[int, int]] = []
        self._last_shop_keys: List[Optional[str]] = [None] * 5
        self._registered_hotkeys: List[Any] = []
        self._refresh_carousel_scorer_sig()

    def emit_log(self, msg: str) -> None:
        self.log_signal.emit(msg)

    def _reset_carousel_runtime(
        self,
        stage_num: Optional[int] = None,
        start_ts: Optional[float] = None,
    ) -> None:
        """Reset all Carousel tracker, navigator, lock, and click-gate runtime fields cleanly."""
        with self._carousel_lock:
            self._latest_carousel_ctx = None
            self._carousel_prev_tac = None
            self._carousel_barrier_until = 0.0
            self._carousel_clicked_since_tac = False
            self._carousel_locked_track_id = None
            self._carousel_prev_orbit_dir = 0
            self._carousel_last_click_ts = 0.0
            self._carousel_last_wp = None
            self._carousel_last_mode = ""
            self._carousel_last_log_ts = 0.0
            self._carousel_last_target_key = ""
            self._carousel_scan_frame_idx = 0
            self._carousel_last_scan_s = 0.0
            self._carousel_prehovered = False
            self._carousel_last_nav_res = None
            self._carousel_active_start_ts = float(start_ts) if start_ts is not None else 0.0
            self._carousel_active_stage_num = int(stage_num) if stage_num is not None else 0
            if self.carousel_tracker is not None and callable(getattr(self.carousel_tracker, "reset", None)):
                try:
                    self.carousel_tracker.reset()
                except Exception:
                    pass
            if self.carousel_nav is not None and callable(getattr(self.carousel_nav, "reset", None)):
                try:
                    if stage_num is not None and start_ts is not None:
                        self.carousel_nav.reset(int(stage_num), float(start_ts), self.live_pool.get_players_snapshot())
                    else:
                        self.carousel_nav.reset(1, 0.0, [])
                except TypeError:
                    try:
                        self.carousel_nav.reset()
                    except Exception:
                        pass
                except Exception:
                    pass

    def reset_match_state(self, keep_log_stream: bool = False) -> None:
        """Reset all per-match memory cleanly between games."""
        self.live_pool.reset_match()
        self.state.reset()
        self.agent_executor.reset()
        with self._event_lock:
            if not keep_log_stream:
                self.event_stream.reset_match_telemetry()
                self._event_stream_bootstrapped = False
            self._pending_bot_buys.clear()
            self._log_matched_buys.clear()
            self._recent_bot_buys.clear()
            self._recent_vision_buys.clear()
            self._recent_log_buys.clear()
        with self._modal_lock:
            self._latest_aug_titles = []
            self._latest_aug_scan = None
            self._latest_aug_payload = None
            self._last_aug_sig = ""
            self._aug_confirm_sig = ""
            self._aug_confirm_streak = 0
            self._last_aug_scan_ts = 0.0
            self._aug_suppress_until = 0.0
            self._last_aug_action_ts = 0.0
            self._last_aug_reroll_ts = 0.0
            self._last_seen_aug_cards = []
            self._user_clicked_aug_idx = None
            self._latest_armory_items = []
            self._anvil_opened_ts = 0.0
            self._anvil_opened_until = 0.0
            self._armory_suppress_until = 0.0
            self._last_armory_sig = ""
            self._last_armory_action_ts = 0.0
        with self._orb_lock:
            self._latest_orbs_xy = []
            self._latest_tactician_xy = None
            self._latest_tactician_ts = 0.0
            self._latest_unit_bars = []
            self._last_orb_target_xy = None
            self._orb_stage_key = ""
            self._orb_prev_frame = []
            self._orb_vfx_suppress_until = 0.0
            self._orb_fail_counts.clear()
            self._orb_pending_confirm = False
            self._orb_fast_yield_ts.clear()
            self._orb_click_counts.clear()
            self._orb_suppress_until.clear()
            self._orb_blacklist.clear()
        self._latest_agent_plan = []
        self._reset_carousel_runtime()
        self._carousel_est_latency_s = 0.16
        self._lobby_exit_streak = 0
        self._round_timer_s = None
        self._round_timer_ts = 0.0
        self._last_seen_human_drag_ts = (
            float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) if keep_log_stream else 0.0
        )
        with self._status_emit_lock:
            self._last_emitted_status = None
            self._last_status_emit_ts = 0.0
        self._overall_win_chance = 50.0
        self._pivots_used = 0
        self._round_swaps_done = 0
        self._round_mirrors_done = 0
        self._free_roll_used_stage = ""
        self._free_rolls_used_this_stage_count = 0
        self._swap_stage_key = ""
        self._combat_zero_streak = 0
        self._last_gold_ok_ts = 0.0
        self._last_combat_exit_ts = 0.0
        self._last_carousel_exit_ts = 0.0
        self._last_item_action_stage = ""
        self._warned_3star.clear()
        self.enemy_carry_side = "center"
        self._clear_llm_plan()
        self._pandora_items_detected = False
        self._pandora_prev_stage = ""
        self._pandora_prev_bench_items = []
        self._pandora_prev_equipped_total = 0
        self._pandora_morph_streak = 0
        self._round_spell_champs.clear()
        self._force_item_scan = False
        self.current_gold = None
        self.current_level = 1
        self.mirror_flipped = False
        self.detected_board_hexes = []
        self._last_shop_keys = [None] * 5
        self._last_shop_stage = ""
        with self._hud_thumb_lock:
            self._hud_roi_thumbs.clear()
        if hasattr(self.shop_scanner, "clear_shop_cache"):
            try:
                self.shop_scanner.clear_shop_cache()
            except Exception:
                pass
        with self._step_guide_lock:
            self._latest_step_guide = None
            self._last_emitted_step_sig = None
            self._last_ghost_step_sig = None
        if self.stage_guide_planner is not None and callable(getattr(self.stage_guide_planner, "reset", None)):
            try:
                self.stage_guide_planner.reset()
            except Exception:
                pass
        self.step_guide_signal.emit({})
        self.augment_hud_signal.emit([])
        self.armory_hud_signal.emit([])

    def reload_vision_templates(self) -> Tuple[int, int]:
        self.shop_scanner.set_champion_metadata(self.db.champions)
        self.agent_executor.ocr = self.ocr
        self.agent_executor.shop_scanner = self.shop_scanner
        n_champ = self.shop_scanner.load_templates()
        n_item = self.item_scanner.load_icons()
        return n_champ, n_item

    def _get_targets_snapshot(self) -> Tuple[List[str], Optional[MetaComp]]:
        with self._targets_lock:
            return list(self.target_champs), self.active_comp

    def _is_confirmed_three_star(self, ck: str) -> bool:
        """Return True ONLY when state tracks an actual 3★ unit or TFT.log confirmed 3★ star-up."""
        ck_norm = normalize_champ_key(str(ck or ""))
        if not ck_norm:
            return False
        if self.fsm_planner._has_three_star(self.state.to_dict(), ck_norm):
            return True
        starred_3 = getattr(self.event_stream, "starred_3_champs", None) or set()
        return ck_norm in {normalize_champ_key(str(x)) for x in starred_3 if x}

    def _remove_target_champ(self, ck: str) -> None:
        with self._targets_lock:
            if ck in self.target_champs:
                self.target_champs = [c for c in self.target_champs if c != ck]
                with self.state._lock:
                    self.state.target_champs = list(self.target_champs)

    def _refresh_carousel_scorer_sig(self) -> None:
        """Cache inspect.signature(self.item_planner.score_carousel_candidates) once (avoids per-frame introspection)."""
        scorer = getattr(self.item_planner, "score_carousel_candidates", None)
        if not callable(scorer):
            self._carousel_scorer_ref = None
            self._carousel_scorer_params = []
            self._carousel_scorer_has_varkw = False
            return
        raw_fn = getattr(scorer, "__func__", scorer)
        if raw_fn is self._carousel_scorer_ref and self._carousel_scorer_params:
            return
        try:
            sig = inspect.signature(scorer)
            params = list(sig.parameters.values())
            self._carousel_scorer_ref = raw_fn
            self._carousel_scorer_params = params
            self._carousel_scorer_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        except (TypeError, ValueError):
            self._carousel_scorer_ref = raw_fn
            self._carousel_scorer_params = []
            self._carousel_scorer_has_varkw = True

    def _lookup_tier_s_blueprint(self, comp: Optional[MetaComp]) -> Optional[Dict[str, Any]]:
        """Lookup curated Set 19 Tier S blueprint from tier_s_plans.py (safe when absent)."""
        if comp is None or not callable(get_tier_s_blueprint):
            return None
        try:
            bp = get_tier_s_blueprint(comp)
            return bp if isinstance(bp, dict) else None
        except Exception:
            return None

    def _ensure_comp_details_loaded(
        self,
        comp: Optional[MetaComp],
        *,
        on_bg_done: Optional[Callable[[MetaComp], None]] = None,
    ) -> bool:
        """Populate comp_details immediately if cached in memory/disk (0ms freeze), else fetch on daemon thread."""
        if comp is None:
            return False
        cluster_key = str(getattr(comp, "cluster_key", "") or "").strip()
        cluster_id = str(getattr(comp, "cluster_id", "") or "").strip()
        fetch_fn = getattr(self.db, "fetch_comp_details", None)
        if not cluster_key or not cluster_id or not callable(fetch_fn):
            return False
        cache_key = f"{cluster_id}_{cluster_key}"
        mem_cache = getattr(self.db, "_comp_details_cache", None)
        in_mem = isinstance(mem_cache, dict) and (cache_key in mem_cache)
        on_disk_fresh = False
        if not in_mem and CACHE_DIR is not None:
            try:
                cache_file = CACHE_DIR / f"detail_{cache_key}.json"
                if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 3600 * 12:
                    on_disk_fresh = True
            except Exception:
                on_disk_fresh = False

        if in_mem or on_disk_fresh:
            try:
                fetch_fn(comp)
                return True
            except Exception:
                return False

        with self._comp_fetch_lock:
            if cache_key in self._fetching_comp_ids:
                return False
            self._fetching_comp_ids.add(cache_key)

        def _bg_fetch_details(comp_obj: MetaComp = comp, ckey: str = cache_key) -> None:
            try:
                try:
                    fetch_fn(comp_obj)
                except Exception:
                    return
                with self._targets_lock:
                    still_active = self.active_comp is comp_obj
                    cur_targets = list(self.target_champs)
                if still_active:
                    self._refresh_active_item_plan(comp_obj, persist=True)
                    self._refresh_step_guide(comp_snap=comp_obj, targets_snap=cur_targets)
                    self.refresh_ghost_board()
                    if callable(on_bg_done):
                        try:
                            on_bg_done(comp_obj)
                        except Exception:
                            pass
            finally:
                with self._comp_fetch_lock:
                    self._fetching_comp_ids.discard(ckey)

        try:
            threading.Thread(target=_bg_fetch_details, name="CompDetailsFetch", daemon=True).start()
        except Exception:
            with self._comp_fetch_lock:
                self._fetching_comp_ids.discard(cache_key)
        return False

    def _apply_tier_s_item_plan_enrichment(
        self,
        plan: Any,
        comp: Optional[MetaComp],
        bp: Optional[Dict[str, Any]],
    ) -> bool:
        """Pin curated Tier S BIS + avoid_items + alt_builds onto CompItemPlan; return True if modified."""
        if plan is None:
            return False
        changed = False
        if isinstance(bp, dict):
            raw_bis = bp.get("bis_items")
            if isinstance(raw_bis, dict) and raw_bis:
                cur_bis: Dict[str, List[str]] = dict(getattr(plan, "champ_bis", None) or {})
                curated_order: List[str] = []
                for raw_ck, raw_items in raw_bis.items():
                    ck = normalize_champ_key(str(raw_ck or ""))
                    if not ck or ck == "unknown":
                        continue
                    clean_items = [
                        ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                        for x in (raw_items or [])
                        if normalize_item_key(str(x))
                        and normalize_item_key(str(x)) not in BASE_COMPONENTS_VI
                        and normalize_item_key(str(x)) not in CONSUMABLE_KEYS
                    ]
                    if clean_items:
                        if cur_bis.get(ck) != clean_items:
                            cur_bis[ck] = clean_items
                            changed = True
                        if ck not in curated_order:
                            curated_order.append(ck)
                if curated_order:
                    old_prio = list(getattr(plan, "champ_priority", None) or [])
                    new_prio = curated_order + [c for c in old_prio if c in cur_bis and c not in curated_order]
                    for ck in cur_bis.keys():
                        if ck not in new_prio:
                            new_prio.append(ck)
                    plan.champ_bis = cur_bis
                    if new_prio != old_prio:
                        plan.champ_priority = new_prio
                        changed = True

            raw_avoid = bp.get("avoid_items")
            norm_avoid: Dict[str, List[str]] = {}
            if isinstance(raw_avoid, dict):
                for raw_ck, raw_its in raw_avoid.items():
                    ck = normalize_champ_key(str(raw_ck or ""))
                    if not ck or ck == "unknown":
                        continue
                    clean_av = [
                        ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                        for x in (raw_its or [])
                        if normalize_item_key(str(x))
                    ]
                    if clean_av:
                        norm_avoid[ck] = clean_av
            if norm_avoid and getattr(plan, "avoid_items", None) != norm_avoid:
                setattr(plan, "avoid_items", norm_avoid)
                changed = True

        merged_alt: Dict[str, List[List[str]]] = {}
        for src_alt in (
            bp.get("alt_builds") if isinstance(bp, dict) else None,
            getattr(comp, "alt_builds", None) if comp is not None else None,
        ):
            if not isinstance(src_alt, dict):
                continue
            for raw_ck, builds in src_alt.items():
                ck = normalize_champ_key(str(raw_ck or ""))
                if not ck or ck == "unknown" or not isinstance(builds, (list, tuple)):
                    continue
                dst_list = merged_alt.setdefault(ck, [])
                for b in builds:
                    if not isinstance(b, (list, tuple)):
                        continue
                    norm_b = [
                        ItemCraftPlanner._base_bis_key(normalize_item_key(str(x)))
                        for x in b
                        if normalize_item_key(str(x))
                    ]
                    if norm_b and norm_b not in dst_list:
                        dst_list.append(norm_b)
        if merged_alt and getattr(plan, "alt_builds", None) != merged_alt:
            setattr(plan, "alt_builds", merged_alt)
            changed = True

        raw_anti_heal = bp.get("built_in_anti_heal_champs") if isinstance(bp, dict) else None
        if isinstance(raw_anti_heal, (list, tuple, set)):
            clean_ah = [
                normalize_champ_key(str(c or ""))
                for c in raw_anti_heal
                if normalize_champ_key(str(c or "")) and normalize_champ_key(str(c or "")) != "unknown"
            ]
            if clean_ah and getattr(plan, "built_in_anti_heal_champs", None) != clean_ah:
                setattr(plan, "built_in_anti_heal_champs", clean_ah)
                changed = True
        return changed

    def _format_tier_s_lock_log(
        self,
        comp: MetaComp,
        bp: Dict[str, Any],
        step_guide: Optional[Any] = None,
    ) -> str:
        """Build crisp Vietnamese summary log for a locked Tier S comp & its Stage 2 Unlock rule."""
        rank = int(bp.get("tier_s_rank") or getattr(comp, "tier_s_rank", 0) or 1)
        title = str(bp.get("title_vi") or bp.get("title") or comp.title).strip()
        missions = bp.get("unlock_missions") or []
        unlock_txt = ""
        if isinstance(missions, (list, tuple)) and missions:
            first_m = missions[0]
            if isinstance(first_m, dict):
                unlock_txt = str(first_m.get("desc_vi") or "").strip().rstrip("!")
        timings = bp.get("level_timings") or getattr(comp, "level_timings", None) or {}

        def _fmt_t(lvl_k: int) -> str:
            t = timings.get(lvl_k) or timings.get(str(lvl_k))
            if isinstance(t, (tuple, list)) and len(t) >= 2:
                return f"{int(t[0])}-{int(t[1])}"
            return ""

        sr_lvl = int(bp.get("slow_roll_lvl") or 0)
        if bool(bp.get("require_superstar_4x3star")):
            t_sr = _fmt_t(sr_lvl or 6) or "3-3"
            tempo = f"Slow-Roll Lv{sr_lvl or 6} ({t_sr}) chốt 4× 3★ Siêu Sao!"
        elif bool(bp.get("dual_roll_split")):
            t6 = _fmt_t(6) or "3-2"
            t7 = _fmt_t(7) or "4-5"
            l6_u = [self.db.champions[c].name if c in self.db.champions else c.title() for c in (bp.get("lvl6_3stars") or [])[:2]]
            l7_u = [self.db.champions[c].name if c in self.db.champions else c.title() for c in (bp.get("lvl7_3stars") or [])[:2]]
            u6_s = "/".join(l6_u) if l6_u else "2v"
            u7_s = "/".join(l7_u) if l7_u else "3v"
            tempo = f"Slow-Roll Lv6 ({t6}) chốt {u6_s} 3★ → Lv7 ({t7}) chốt {u7_s} 3★!"
        elif sr_lvl >= 5:
            t_sr = _fmt_t(sr_lvl) or "3-2"
            mand = [self.db.champions[c].name if c in self.db.champions else c.title() for c in (bp.get("mandatory_3stars") or [])[:3]]
            cnt_3 = int(bp.get("min_3star_count") or len(mand) or 3)
            mand_s = f" ({', '.join(mand)})" if mand else ""
            tempo = f"Slow-Roll Lv{sr_lvl} ({t_sr}) chốt {cnt_3}× 3★{mand_s}!"
        else:
            ps = str(bp.get("play_style") or comp.play_style or "Fast 8")
            tempo = f"Lối chơi {ps}"

        if unlock_txt:
            return f"⭐ [Tier S #{rank}] {title}: {unlock_txt} → {tempo}"
        sg_sum = str(
            (step_guide.get("summary_vi") if isinstance(step_guide, dict) else getattr(step_guide, "summary_vi", ""))
            or ""
        ).strip()
        if sg_sum:
            return f"⭐ [Tier S #{rank}] {title}: {sg_sum}"
        return f"⭐ [Tier S #{rank}] {title}: {tempo}"

    @staticmethod
    def _normalize_step_positioning_for_ghost(
        raw_pos: Any,
        *,
        mirror_side: bool = False,
    ) -> Dict[Tuple[int, int], str]:
        """Normalize ActiveStepGuide.step_positioning into {(row, col): champ_key} honoring mirror_side."""
        if not isinstance(raw_pos, dict) or not raw_pos:
            return {}
        out: Dict[Tuple[int, int], str] = {}
        for k, v in raw_pos.items():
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
                    col_f = (6 - rc_k[1]) if mirror_side else rc_k[1]
                    out[(rc_k[0], col_f)] = ck
                continue
            ck_k = normalize_champ_key(str(k or ""))
            if not ck_k or ck_k == "unknown":
                continue
            if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                r_v, c_v = int(v[0]), int(v[1])
                if 0 <= r_v <= 3 and 0 <= c_v <= 6:
                    col_f = (6 - c_v) if mirror_side else c_v
                    out.setdefault((r_v, col_f), ck_k)
        return out

    def _serialize_step_guide_for_ui(self, guide: Any) -> Dict[str, Any]:
        """Serialize ActiveStepGuide to a UI-ready dict with alias fields for MainWindow & HUD overlays."""
        if guide is None:
            return {}
        if isinstance(guide, dict):
            payload = dict(guide)
        elif callable(getattr(guide, "to_ui_dict", None)):
            payload = dict(guide.to_ui_dict())
        elif callable(getattr(guide, "to_dict", None)):
            payload = dict(guide.to_dict())
        elif is_dataclass(guide):
            payload = asdict(guide)
        else:
            payload = {k: v for k, v in vars(guide).items() if not k.startswith("_")}

        # Populate UI-friendly alias keys expected by MainWindow, FloatingLiquidOverlay & PoolWinOverlay
        summary_vi = str(payload.get("summary_vi") or payload.get("step_summary_vi") or "").strip()
        phase_lbl = str(payload.get("phase_label_vi") or payload.get("phase_badge") or payload.get("phase") or "").strip()
        timing_lbl = str(payload.get("target_level_timing") or payload.get("next_level_timing") or "").strip()
        payload.setdefault("step_summary_vi", summary_vi)
        payload.setdefault("phase_badge", phase_lbl)
        payload.setdefault("phase_label", phase_lbl)
        payload.setdefault("next_level_timing", timing_lbl)
        cur_lvl_val = int(payload.get("current_level") or 0)
        payload.setdefault(
            "next_level",
            min(10, cur_lvl_val + 1) if cur_lvl_val > 0 else int(payload.get("target_level") or 0),
        )
        payload.setdefault("current_champs", list(payload.get("active_board_targets") or []))
        payload.setdefault("add_champs", list(payload.get("next_level_adds") or []))

        missions_raw = payload.get("active_unlock_missions") or []
        missions_dicts: List[Dict[str, Any]] = []
        for m in missions_raw:
            if isinstance(m, dict):
                missions_dicts.append(m)
            elif callable(getattr(m, "to_ui_dict", None)):
                missions_dicts.append(m.to_ui_dict())
            elif is_dataclass(m):
                missions_dicts.append(asdict(m))
        pending_m = [m for m in missions_dicts if not bool(m.get("completed", False))]
        all_done = bool(missions_dicts) and not pending_m
        unlock_badge = str(payload.get("unlock_badge_vi") or "").strip()
        if all_done:
            unlock_badge = ""
        elif not unlock_badge and pending_m:
            pick_m = next((m for m in pending_m if bool(m.get("urgent"))), None) or pending_m[0]
            m_desc = str(pick_m.get("desc_vi") or "").strip()
            m_prog = str(pick_m.get("progress_text") or "").strip()
            if m_desc and m_prog and m_prog not in m_desc:
                unlock_badge = f"{m_desc} ({m_prog})"
            else:
                unlock_badge = m_desc or m_prog
        payload["unlock_badge_vi"] = unlock_badge
        payload["unlock_done"] = all_done
        payload["unlock_pending"] = bool(pending_m)
        return payload

    @staticmethod
    def _step_guide_signature(payload: Dict[str, Any]) -> Tuple[Any, ...]:
        """Compute an immutable, hashable signature for step_guide_signal deduplication."""
        if not payload:
            return ()
        missions_sig = tuple(
            (
                str(m.get("mission_id") or m.get("champ_key") or ""),
                bool(m.get("completed", False)),
                str(m.get("progress_text") or ""),
                bool(m.get("urgent", False)),
            )
            for m in (payload.get("active_unlock_missions") or [])
            if isinstance(m, dict)
        )
        raw_sp = payload.get("step_positioning") or {}
        sp_sig = tuple(sorted((str(k), str(v)) for k, v in raw_sp.items())) if isinstance(raw_sp, dict) else ()
        return (
            str(payload.get("comp_id") or ""),
            str(payload.get("comp_title") or ""),
            str(payload.get("phase") or ""),
            str(payload.get("phase_label_vi") or ""),
            int(payload.get("current_level") or 0),
            int(payload.get("target_level") or 0),
            str(payload.get("target_level_timing") or ""),
            tuple(str(x) for x in (payload.get("active_board_targets") or ())),
            tuple(str(x) for x in (payload.get("bench_hold_targets") or ())),
            tuple(str(x) for x in (payload.get("unlock_bridge_champs") or ())),
            tuple(str(x) for x in (payload.get("cap_targets") or ())),
            tuple(str(x) for x in (payload.get("retire_units") or ())),
            tuple(str(x) for x in (payload.get("next_level_adds") or ())),
            tuple(str(x) for x in (payload.get("mandatory_3stars") or ())),
            tuple(str(x) for x in (payload.get("optional_3stars") or ())),
            int(payload.get("pending_unlock_rolls") or 0),
            int(payload.get("hold_gold_target") or 0),
            missions_sig,
            sp_sig,
            str(payload.get("summary_vi") or ""),
            str(payload.get("unlock_badge_vi") or ""),
            bool(payload.get("unlock_done", False)),
        )

    def _refresh_step_guide(
        self,
        comp_snap: Optional[MetaComp] = None,
        targets_snap: Optional[List[str]] = None,
        *,
        refresh_ghost_if_changed: bool = True,
    ) -> Optional[Any]:
        """Compute ActiveStepGuide via StageGuidePlanner and emit deduplicated step_guide_signal."""
        if self.stage_guide_planner is None:
            return None
        cur_targets, cur_comp = self._get_targets_snapshot()
        eff_comp = comp_snap if comp_snap is not None else cur_comp
        eff_targets = list(targets_snap) if targets_snap is not None else cur_targets
        if eff_comp is None:
            emit_empty = False
            with self._step_guide_lock:
                self._latest_step_guide = None
                if self._last_emitted_step_sig is not None:
                    self._last_emitted_step_sig = None
                    emit_empty = True
                self._last_ghost_step_sig = None
            if emit_empty:
                self.step_guide_signal.emit({})
            return None

        try:
            st_dict = self.state.to_dict()
            players_snap = self.live_pool.get_players_snapshot()
            guide = _call_compat(
                self.stage_guide_planner.build_step_guide,
                (eff_comp, st_dict),
                {},
                {
                    "target_champs": eff_targets,
                    "live_players": players_snap,
                },
            )
        except Exception:
            return self._latest_step_guide

        payload = self._serialize_step_guide_for_ui(guide)
        sig = self._step_guide_signature(payload)
        cur_lvl = max(1, int(st_dict.get("level") or self.current_level or 1))
        raw_sp = payload.get("step_positioning") or {}
        sp_sig = tuple(sorted((str(k), str(v)) for k, v in raw_sp.items())) if isinstance(raw_sp, dict) else ()
        ghost_sig = (str(payload.get("comp_id") or ""), str(payload.get("phase") or ""), cur_lvl < 8, sp_sig)

        should_emit = False
        should_refresh_ghost = False
        with self._step_guide_lock:
            self._latest_step_guide = guide
            if sig != self._last_emitted_step_sig:
                self._last_emitted_step_sig = sig
                should_emit = True
            if refresh_ghost_if_changed and self._last_ghost_step_sig is not None and ghost_sig != self._last_ghost_step_sig:
                self._last_ghost_step_sig = ghost_sig
                should_refresh_ghost = True
            elif self._last_ghost_step_sig is None:
                self._last_ghost_step_sig = ghost_sig

        if should_emit:
            self.step_guide_signal.emit(payload)
        if should_refresh_ghost:
            self.refresh_ghost_board()
        return guide

    def get_step_guide(self) -> Dict[str, Any]:
        """Return latest serialized ActiveStepGuide dict (used by FloatingLiquidOverlay on init)."""
        with self._step_guide_lock:
            guide = self._latest_step_guide
        return self._serialize_step_guide_for_ui(guide) if guide is not None else {}

    def _record_stage2_reroll_if_applicable(self) -> None:
        """Record a verified shop roll in Stage 2-1..2-3 for Set 19 Seraphine unlock tracking."""
        st_pair = parse_stage(self.state.stage)
        if st_pair is not None and (2, 1) <= st_pair <= (2, 3):
            rec_fn = getattr(self.state, "record_stage2_reroll", None)
            if callable(rec_fn):
                try:
                    rec_fn()
                except Exception:
                    pass

    def _resolve_comp_item_plan(self, comp: Optional[MetaComp], persist: bool = True) -> Optional[Any]:
        """Load persisted CompItemPlan for `comp` (reusing pinned non-empty champ_bis) or build & save a fresh one."""
        if comp is None or CompItemPlan is None:
            return None
        strict_bis = bool(getattr(self.cfg, "strict_bis_crafting", True))
        bp = self._lookup_tier_s_blueprint(comp)
        make_id_fn = getattr(CompItemPlan, "make_comp_id", None) or getattr(CompItemPlan, "comp_id_for", None)
        cid_candidates: List[str] = []
        if callable(make_id_fn):
            try:
                cid_m = str(make_id_fn(comp) or "").strip()
                if cid_m:
                    cid_candidates.append(cid_m)
            except Exception:
                pass
        for raw_c in (
            getattr(comp, "cluster_key", ""),
            getattr(comp, "cluster_id", ""),
            getattr(comp, "title", ""),
        ):
            s_c = str(raw_c or "").strip()
            if s_c and s_c not in cid_candidates:
                cid_candidates.append(s_c)
        primary_cid = cid_candidates[0] if cid_candidates else ""

        saved_plans: Dict[str, Any] = {}
        if callable(load_comp_item_plans):
            try:
                loaded_all = load_comp_item_plans()
                if isinstance(loaded_all, dict):
                    saved_plans = dict(loaded_all)
            except Exception:
                saved_plans = {}

        for cand_id in cid_candidates:
            saved_raw = saved_plans.get(cand_id)
            if saved_raw is None:
                continue
            loaded_plan: Optional[Any] = None
            try:
                if isinstance(saved_raw, CompItemPlan):
                    loaded_plan = saved_raw
                elif isinstance(saved_raw, dict):
                    from_dict_fn = getattr(CompItemPlan, "from_dict", None)
                    if callable(from_dict_fn):
                        loaded_plan = from_dict_fn(saved_raw)
                    else:
                        loaded_plan = CompItemPlan(**saved_raw)
            except Exception:
                loaded_plan = None
            if loaded_plan is not None and bool(getattr(loaded_plan, "champ_bis", None)):
                if hasattr(loaded_plan, "strict_bis_only"):
                    loaded_plan.strict_bis_only = strict_bis
                enriched = self._apply_tier_s_item_plan_enrichment(loaded_plan, comp, bp)
                if enriched and persist and callable(save_comp_item_plans):
                    save_cid_l = str(getattr(loaded_plan, "comp_id", "") or cand_id or primary_cid).strip()
                    if save_cid_l:
                        try:
                            to_dict_fn = getattr(loaded_plan, "to_dict", None)
                            saved_plans[save_cid_l] = to_dict_fn() if callable(to_dict_fn) else loaded_plan
                            save_comp_item_plans(saved_plans)
                        except Exception:
                            pass
                return loaded_plan

        from_meta_fn = getattr(CompItemPlan, "from_meta_comp", None)
        if not callable(from_meta_fn):
            return None
        try:
            built = from_meta_fn(comp, self.db, strict_bis_only=strict_bis)
        except TypeError:
            try:
                built = from_meta_fn(comp, self.db)
            except Exception:
                return None
        except Exception:
            return None

        self._apply_tier_s_item_plan_enrichment(built, comp, bp)
        save_cid = str(getattr(built, "comp_id", "") or primary_cid).strip()
        if persist and save_cid and bool(getattr(built, "champ_bis", None)) and callable(save_comp_item_plans):
            try:
                to_dict_fn = getattr(built, "to_dict", None)
                saved_plans[save_cid] = to_dict_fn() if callable(to_dict_fn) else built
                save_comp_item_plans(saved_plans)
            except Exception:
                pass
        return built

    def _refresh_active_item_plan(self, comp: Optional[MetaComp], persist: bool = True) -> Optional[Any]:
        plan = self._resolve_comp_item_plan(comp, persist=persist)
        had_items = bool(comp is not None and getattr(comp, "items", None))
        with self._targets_lock:
            if comp is None:
                self.active_item_plan = None
                self._active_item_plan_had_meta_items = False
            elif self.active_comp is comp:
                self.active_item_plan = plan
                self._active_item_plan_had_meta_items = had_items
        return plan

    def _get_active_item_plan_snapshot(self, comp_snap: Optional[MetaComp] = None) -> Optional[Any]:
        with self._targets_lock:
            comp_ref = comp_snap if comp_snap is not None else self.active_comp
            plan = self.active_item_plan
            had_meta = self._active_item_plan_had_meta_items
            is_active = comp_ref is not None and self.active_comp is comp_ref
        if (
            is_active
            and comp_ref is not None
            and CompItemPlan is not None
            and (
                plan is None
                or (bool(getattr(comp_ref, "items", None)) and not had_meta)
            )
        ):
            plan = self._refresh_active_item_plan(comp_ref, persist=True)
        return plan

    def set_targets(self, champs: List[str], comp: Optional[MetaComp] = None) -> None:
        clean = [normalize_champ_key(c) for c in champs if c]
        if comp is not None:
            self._ensure_comp_details_loaded(comp)
        item_plan = self._resolve_comp_item_plan(comp, persist=True) if comp is not None else None
        had_meta_items = bool(comp is not None and getattr(comp, "items", None))
        with self._targets_lock:
            self.target_champs = clean
            self.active_comp = comp
            self.active_item_plan = item_plan
            self._active_item_plan_had_meta_items = had_meta_items
        with self.state._lock:
            self.state.target_champs = list(clean)
            self.state.target_comp_title = comp.title if comp else "Đội hình tự chọn"
        with self._step_guide_lock:
            self._last_emitted_step_sig = None
            self._last_ghost_step_sig = None
        self._clear_llm_plan()
        step_guide = self._refresh_step_guide(comp_snap=comp, targets_snap=clean, refresh_ghost_if_changed=False)
        if comp is not None:
            bp = self._lookup_tier_s_blueprint(comp)
            if bp is not None:
                self.emit_log(self._format_tier_s_lock_log(comp, bp, step_guide=step_guide))
        self.refresh_ghost_board()

    def _get_llm_plan_snapshot(self) -> Optional[Dict[str, Any]]:
        fn = getattr(self.llm_advisor, "get_plan_copy", None)
        if callable(fn):
            return fn()
        plan = getattr(self.llm_advisor, "last_plan", None)
        return dict(plan) if isinstance(plan, dict) else None

    def _clear_llm_mirror_side(self) -> None:
        fn = getattr(self.llm_advisor, "clear_mirror_side", None)
        if callable(fn):
            fn()
            return
        plan = getattr(self.llm_advisor, "last_plan", None)
        if isinstance(plan, dict):
            plan["mirror_side"] = False

    def _clear_llm_plan(self) -> None:
        fn = getattr(self.llm_advisor, "clear_plan", None)
        if callable(fn):
            fn()
            return
        self.llm_advisor.last_plan = None

    def _build_augment_directives(
        self,
        st_dict: Optional[Dict[str, Any]] = None,
        augs: Optional[List[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        item_bench: Optional[List[Dict[str, Any]]] = None,
    ) -> AugmentDirectives:
        sd = st_dict if st_dict is not None else self.state.to_dict()
        aug_list = augs if augs is not None else list(sd.get("augments") or [])
        eq_map = equipped_counts if equipped_counts is not None else self._get_equipped_counts_snapshot()
        ib = item_bench if item_bench is not None else list(sd.get("item_bench") or [])
        return _call_compat(
            AugmentDirectives.from_augments,
            (aug_list,),
            {"equipped_items": eq_map, "db": self.db},
            {"item_bench": ib},
        )

    def _build_augment_context(
        self,
        state_dict: Dict[str, Any],
        *,
        live_players: Optional[List[Any]] = None,
        overall_win_chance: float = 50.0,
        contested_count: int = 0,
        round_timer_s: Optional[int] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        allow_pivot: Optional[bool] = None,
    ) -> AugmentContext:
        eff_allow_pivot = (bool(self.flex_enabled) and self._pivots_used < 2) if allow_pivot is None else bool(allow_pivot)
        ctx = _call_compat(
            AugmentContext.from_state_dict,
            (state_dict,),
            {
                "live_players": live_players,
                "overall_win_chance": overall_win_chance,
                "contested_count": contested_count,
                "round_timer_s": round_timer_s,
                "equipped_counts": equipped_counts,
            },
            {"allow_pivot": eff_allow_pivot},
        )
        if hasattr(ctx, "allow_pivot"):
            ctx.allow_pivot = eff_allow_pivot
        return ctx

    def _compute_own_bench_copies(self) -> Dict[str, int]:
        copies: Dict[str, int] = {}
        with self.state._lock:
            for u_b in self.state.bench.values():
                raw_k = u_b.get("key", "") if isinstance(u_b, dict) else getattr(u_b, "key", "")
                uk_b = normalize_champ_key(str(raw_k or ""))
                if not uk_b or uk_b == "unknown":
                    continue
                raw_st = u_b.get("star", 1) if isinstance(u_b, dict) else getattr(u_b, "star", 1)
                st_b = int(raw_st or 1)
                c_val = 9 if st_b >= 3 else (3 if st_b == 2 else 1)
                copies[uk_b] = copies.get(uk_b, 0) + c_val
        return copies

    def apply_pivoted_comp(self, new_comp: MetaComp, reason: str = "") -> None:
        """Atomically apply a pivoted MetaComp (Augment or Auto-Flex), resetting stale positioning/override state."""
        cfg_changed = False
        has_meta_items_now = bool(getattr(new_comp, "items", None))
        init_item_plan = self._resolve_comp_item_plan(new_comp, persist=has_meta_items_now)
        with self._targets_lock:
            clean_champs = [normalize_champ_key(c) for c in (new_comp.champs or []) if c]
            self.active_comp = new_comp
            self.target_champs = clean_champs
            self.active_item_plan = init_item_plan
            self._active_item_plan_had_meta_items = has_meta_items_now
            if self.play_style_override != "auto" or getattr(self.cfg, "play_style_override", "auto") != "auto":
                cfg_changed = True
            self.play_style_override = "auto"
            setattr(self.cfg, "play_style_override", "auto")
            self._round_swaps_done = 0
            self._round_mirrors_done = 0
            if hasattr(self.agent_executor, "_swap_cooldowns"):
                self.agent_executor._swap_cooldowns.clear()
            if hasattr(self.agent_executor, "_swap_champ_cooldowns"):
                self.agent_executor._swap_champ_cooldowns.clear()
            with self.state._lock:
                self.state.target_champs = list(clean_champs)
                self.state.target_comp_title = new_comp.title
            self._clear_llm_plan()
        if cfg_changed:
            try:
                self.cfg.save()
            except Exception:
                pass
        with self._step_guide_lock:
            self._last_emitted_step_sig = None
            self._last_ghost_step_sig = None
        if self._ensure_comp_details_loaded(new_comp):
            self._refresh_active_item_plan(new_comp, persist=True)
        self._refresh_step_guide(comp_snap=new_comp, targets_snap=clean_champs, refresh_ghost_if_changed=False)
        self.refresh_ghost_board()
        self.auto_pivot_signal.emit(new_comp)
        self._emit_status()
        if reason:
            self.emit_log(f"🔄 [Xoay bài] → {new_comp.title} ({reason})")
        else:
            self.emit_log(f"🔄 [Xoay bài] → {new_comp.title}")

    def _get_equipped_counts_snapshot(self) -> Dict[str, int]:
        fn = getattr(self.state, "get_equipped_counts_copy", None)
        if callable(fn):
            return fn()
        with self.state._lock:
            return dict(self.state.equipped_counts)

    def _get_augments_snapshot(self) -> List[str]:
        fn = getattr(self.state, "get_augments_copy", None)
        if callable(fn):
            return fn()
        with self.state._lock:
            return list(self.state.augments_picked)

    def _get_board_keys_snapshot(self) -> List[str]:
        fn = getattr(self.state, "get_board_keys_copy", None)
        if callable(fn):
            return fn()
        with self.state._lock:
            return [u.key for u in self.state.board.values() if u.key and u.key != "unknown"]

    def _sync_augment_round_safe(self) -> set[int]:
        with self._modal_lock:
            has_payload = self._latest_aug_payload is not None
        modal_open = bool(getattr(self.event_stream, "augment_modal_open", False) or has_payload)
        picked_cnt = len(self._get_augments_snapshot())
        try:
            return self.agent_executor.sync_augment_round(
                self.state.stage,
                picked_cnt,
                modal_open=modal_open,
            )
        except TypeError:
            return self.agent_executor.sync_augment_round(self.state.stage, picked_cnt)

    def _reclaim_unused_buy_credit(self, ck: str, credit_ts: float) -> bool:
        """Pop an unused pre-dispatch BUY_SHOP credit unless TFT.log already matched it within <=1.0s.

        Returns True iff TFT.log matched this purchase despite local verification failure.
        """
        if not ck:
            return False
        now = time.time()
        with self._event_lock:
            matched_ts = self._log_matched_buys.get(ck, 0.0)
            if matched_ts > 0.0 and (now - matched_ts) <= 1.0 and matched_ts >= (credit_ts - 0.10):
                return True
            q = self._pending_bot_buys.get(ck)
            if q:
                try:
                    q.remove(credit_ts)
                except ValueError:
                    q.pop()
                if not q:
                    self._pending_bot_buys.pop(ck, None)
            return False

    def refresh_ghost_board(self) -> None:
        with self._targets_lock:
            comp = self.active_comp
        if comp is None:
            self.ghost_board_signal.emit({})
            return
        st_dict = self.state.to_dict()
        cur_level = max(1, int(st_dict.get("level") or self.current_level or 1))
        with self._step_guide_lock:
            sg = self._latest_step_guide
        sg_pos_raw = (
            (sg.get("step_positioning") if isinstance(sg, dict) else getattr(sg, "step_positioning", None))
            if sg is not None
            else None
        )
        if cur_level < 8 and sg_pos_raw:
            step_layout = self._normalize_step_positioning_for_ghost(sg_pos_raw, mirror_side=self.mirror_flipped)
            if step_layout:
                display_map = {
                    rc: (self.db.champions[ck].name if ck in self.db.champions else ck.title())
                    for rc, ck in step_layout.items()
                }
                self.ghost_board_signal.emit(display_map)
                return
        directives = self._build_augment_directives(st_dict)
        live_players = self.live_pool.get_players_snapshot()
        layout = _call_compat(
            build_counter_positioning,
            (comp, self.db),
            {"mirror_side": self.mirror_flipped, "enemy_side": self.enemy_carry_side},
            {
                "board_state": st_dict.get("board"),
                "directives": directives,
                "live_players": live_players,
            },
        )
        display_map = {
            rc: (self.db.champions[ck].name if ck in self.db.champions else ck.title())
            for rc, ck in layout.items()
        }
        self.ghost_board_signal.emit(display_map)

    # ---- Safe Co-Pilot Mode Hard Lock ----
    def set_safe_copilot_mode(self, enabled: bool) -> None:
        log_msg = ""
        with self._toggle_lock:
            self.safe_mode = bool(enabled)
            self.cfg.safe_copilot_mode = self.safe_mode
            self.controller.safe_mode = self.safe_mode
            if self.safe_mode:
                self.auto_running = False
                self.xa_running = False
                self._auto_started_by_xa = False
                self.auto_roll = False
                self.orb_pickup_enabled = False
                self.agent_autoplay_enabled = False
                self.agent_executor.shadow_only = True
                getattr(self.controller, "request_abort", lambda: None)()
                log_msg = "🛡️ Đã BẬT Safe Co-Pilot Mode: khóa cứng 100% chuột/phím tự động (Shadow HUD chỉ vẽ mũi tên gợi ý)."
            else:
                getattr(self.controller, "clear_abort", lambda: None)()
                # C8: Keep orb_pickup_enabled disarmed until user starts Auto or explicitly toggles Orb Pickup
                self.orb_pickup_enabled = False
                log_msg = "⚠️ Đã TẮT Safe Co-Pilot Mode: mở khóa các phím Auto & Computer-Use Agent. Lưu ý rủi ro điều khoản Riot."
            self.cfg.save()
        if log_msg:
            self.emit_log(log_msg)
        self.register_hotkeys()
        self._emit_status()

    # ---- Do-Not-Disturb (DND) Mode ----
    def set_dnd_mode(self, enabled: bool) -> None:
        self.dnd_mode = bool(enabled)
        self.cfg.dnd_mode = self.dnd_mode
        self.controller.dnd_mode = self.dnd_mode
        self.cfg.save()
        if self.dnd_mode:
            self.emit_log("🌙 Đã BẬT Không làm phiền (DND): ẩn toàn bộ HUD/Overlay & chặn phím tắt khi làm việc ngoài TFT; nhường tay 1.5s.")
        else:
            self.emit_log("🔔 Đã TẮT Không làm phiền (DND): phím tắt & thanh nổi hoạt động toàn màn hình.")
        self._emit_status()

    def toggle_dnd_mode(self) -> None:
        self.set_dnd_mode(not self.dnd_mode)

    @staticmethod
    def _normalize_play_style_mode(mode: str) -> str:
        raw = str(mode or "auto").strip()
        if raw in VALID_PLAY_STYLES:
            return raw
        low = raw.lower()
        alias_map = {
            "auto": "auto",
            "lvl 5": "lvl 5",
            "lv 5": "lvl 5",
            "lv5": "lvl 5",
            "slow 5": "lvl 5",
            "lvl 6": "lvl 6",
            "lv 6": "lvl 6",
            "lv6": "lvl 6",
            "slow 6": "lvl 6",
            "lvl 7": "lvl 7",
            "lv 7": "lvl 7",
            "lv7": "lvl 7",
            "slow 7": "lvl 7",
            "fast 8": "Fast 8",
            "fast8": "Fast 8",
            "fast 9": "Fast 9",
            "fast9": "Fast 9",
        }
        return alias_map.get(low, "auto")

    def set_play_style_override(self, mode: str) -> None:
        norm = self._normalize_play_style_mode(mode)
        self.play_style_override = norm
        setattr(self.cfg, "play_style_override", norm)
        self.cfg.save()
        desc_map = {
            "auto": "🎯 Lối chơi: Tự động theo đội hình",
            "lvl 5": "🎯 Đã chọn lối chơi: Slow Roll Lv 5 (khóa cấp 5 tìm tướng 1v 3★)",
            "lvl 6": "🎯 Đã chọn lối chơi: Slow Roll Lv 6 (khóa cấp 6 tìm tướng 2v 3★)",
            "lvl 7": "🎯 Đã chọn lối chơi: Slow Roll Lv 7 (khóa cấp 7 tìm tướng 3v 3★)",
            "Fast 8": "🎯 Đã chọn lối chơi: Fast 8 (ưu tiên lên cấp 8 tìm Carry 4v)",
            "Fast 9": "🎯 Đã chọn lối chơi: Fast 9 (ưu tiên lên cấp 9 tìm Carry 5v)",
        }
        self.emit_log(desc_map.get(norm, f"🎯 Đã chọn lối chơi: {norm}"))
        self._emit_status()

    @staticmethod
    def _pt_in_rect(mx: int, my: int, rect: Any) -> bool:
        if not isinstance(rect, (list, tuple)) or len(rect) < 4:
            return False
        rx, ry, rw, rh = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        return rw > 0 and rh > 0 and (rx <= mx <= rx + rw) and (ry <= my <= ry + rh)

    @staticmethod
    def _post_combat_orb_suppress_s(stage: str) -> float:
        """Shorter post-combat orb VFX suppression: 0.35s after Stage 1 PvE & X-7 creep rounds, 0.75s after PvP."""
        st_pair = parse_stage(str(stage or ""))
        if st_pair is not None:
            s_num, r_num = st_pair
            if (s_num == 1 and r_num in (2, 3, 4)) or (s_num >= 2 and r_num == 7):
                return 0.35
        st_clean = str(stage or "").strip()
        if st_clean in ("1-2", "1-3", "1-4") or st_clean.endswith("-7"):
            return 0.35
        return 0.75

    @staticmethod
    def _format_aug_name_with_raw(matched_name: str, raw_title: str) -> str:
        """Format matched augment name alongside raw OCR title when they differ (for transparent debugging)."""
        m = " ".join(str(matched_name or "").strip().split())
        r = " ".join(str(raw_title or "").strip().split())
        if not m:
            return r
        if not r:
            return m
        if m.lower() == r.lower():
            return m
        return f"{m} (OCR: '{r}')"

    def _is_pve_planning_idle_monsters(self) -> bool:
        """Return True on Stage 1-x or X-7 when TFT.log confirms planning (PvE creeps idle on board with red HP bars)."""
        st = str(self.state.stage or "").strip()
        log_planning = (
            self.event_stream.phase == "planning"
            or (self.live_pool.phase == "planning" and self.event_stream.phase != "combat")
        )
        return log_planning and (st.startswith("1-") or st.endswith("-7"))

    # ---- Global Hotkeys (Foreground-Scoped in DND Mode & Non-Blocking Hook Dispatch) ----
    def _guarded_hotkey(
        self,
        fn: Callable[[], None],
        global_stop_when: Optional[Callable[[], bool]] = None,
    ) -> Callable[[], None]:
        last_spawn_m = [0.0]
        last_exec_m = [0.0]

        def _worker(emergency: bool) -> None:
            if self.dnd_mode and not emergency:
                if global_stop_when is not None and global_stop_when():
                    pass
                elif not self.roi.is_tft_or_app_foreground():
                    return
            last_exec_m[0] = time.monotonic()
            fn()

        def _wrapped() -> None:
            # WH_KEYBOARD_LL hook callback MUST stay <0.1ms (NO Win32 foreground/psutil calls here!)
            now_m = time.monotonic()
            is_emergency = bool(self.dnd_mode and global_stop_when is not None and global_stop_when())
            if is_emergency:
                if (now_m - last_exec_m[0]) < 0.25:
                    return
            else:
                if (now_m - last_spawn_m[0]) < 0.25:
                    return
            last_spawn_m[0] = now_m
            threading.Thread(target=_worker, args=(is_emergency,), daemon=True).start()

        return _wrapped

    def _unregister_hotkeys_locked(self) -> None:
        for h in self._registered_hotkeys:
            try:
                keyboard.remove_hotkey(h)
            except Exception:
                pass
        self._registered_hotkeys.clear()

    def register_hotkeys(self) -> None:
        with self._toggle_lock:
            self._unregister_hotkeys_locked()
            panic_hk = str(getattr(self.cfg, "hotkey_panic", "pause") or "pause")
            mapping = [
                (
                    panic_hk,
                    self._guarded_hotkey(
                        self.panic_stop,
                        global_stop_when=lambda: True,
                    ),
                ),
                (self.cfg.hotkey_scout, self._guarded_hotkey(self.trigger_scout_7)),
                (self.cfg.hotkey_overlay, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("toggle_overlay"))),
                (self.cfg.hotkey_dinh_vi, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("roi_shop"))),
                (self.cfg.hotkey_dinh_vi_vang, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("roi_gold"))),
                (self.cfg.hotkey_dinh_vi_bc, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("roi_board"))),
                (self.cfg.hotkey_cat, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("capture_tpl"))),
                (self.cfg.hotkey_prev_team, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("prev_team"))),
                (self.cfg.hotkey_next_team, self._guarded_hotkey(lambda: self.hotkey_action_signal.emit("next_team"))),
            ]
            # Only bind input-automation hotkeys when Safe Co-Pilot Mode is explicitly disabled
            if not self.safe_mode:
                mapping.extend([
                    (
                        self.cfg.hotkey_auto,
                        self._guarded_hotkey(
                            self.toggle_auto,
                            global_stop_when=lambda: self.auto_running or self.agent_autoplay_enabled,
                        ),
                    ),
                    (
                        self.cfg.hotkey_xa,
                        self._guarded_hotkey(
                            self.toggle_xa,
                            global_stop_when=lambda: self.xa_running,
                        ),
                    ),
                    (
                        self.cfg.hotkey_roll,
                        self._guarded_hotkey(
                            self.toggle_roll,
                            global_stop_when=lambda: self.auto_roll,
                        ),
                    ),
                    (self.cfg.hotkey_dao, self._guarded_hotkey(self.trigger_mirror_board)),
                ])
            for hk, fn in mapping:
                hk_clean = (hk or "").strip().lower()
                if not hk_clean:
                    continue
                try:
                    handle = keyboard.add_hotkey(hk_clean, fn, suppress=False)
                    self._registered_hotkeys.append(handle)
                except Exception:
                    pass

    def unregister_hotkeys(self) -> None:
        with self._toggle_lock:
            self._unregister_hotkeys_locked()

    def _ensure_autoplay_targets(self) -> None:
        """Auto-pick the closest MetaTFT comp matching current board (or top S-Tier) if user hasn't picked a comp yet."""
        if self.target_champs:
            cur_targets, cur_comp = self._get_targets_snapshot()
            if cur_comp is not None:
                self._ensure_comp_details_loaded(cur_comp)
                if self._latest_step_guide is None:
                    self._refresh_step_guide(comp_snap=cur_comp, targets_snap=cur_targets, refresh_ghost_if_changed=False)
                    self.refresh_ghost_board()
            return
        if not self.db.comps:
            return
        own_keys = self.live_pool.get_own_board_keys()
        matched = self.db.match_closest_meta_comp(own_keys) if own_keys else None
        if matched is None:
            top3 = self.comp_selector.suggest_top_s_tier([], own_keys)
            matched = top3[0][0] if top3 else self.db.comps[0]
        if matched is not None:
            self.set_targets(list(matched.champs), matched)
            self.emit_log(f"🎯 Tự chọn đội hình khớp sân: {matched.title} ({len(matched.champs)} tướng • {matched.play_style})")

    # ---- Toggle Actions ----
    def panic_stop(self) -> None:
        """Global emergency kill-switch (works even during DND): halt all automation & abort controller immediately."""
        with self._toggle_lock:
            self.auto_running = False
            self.xa_running = False
            self._auto_started_by_xa = False
            self.auto_roll = False
            self.orb_pickup_enabled = False
            self.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            self.cfg.agent_autoplay_enabled = False
            getattr(self.controller, "request_abort", lambda: None)()
        self.emit_log("🛑 [DỪNG KHẨN CẤP] Đã ngắt toàn bộ Autoplay / Xả Vàng / Roll / Nhặt Bóng ngay lập tức!")
        self._emit_status()

    def toggle_auto(self) -> None:
        log_msg = ""
        need_ensure_targets = False
        with self._toggle_lock:
            if self.safe_mode:
                self.auto_running = False
                self.xa_running = False
                self.auto_roll = False
                self.orb_pickup_enabled = False
                self.agent_autoplay_enabled = False
                self.agent_executor.shadow_only = True
                getattr(self.controller, "request_abort", lambda: None)()
                log_msg = "🛡️ Safe Co-Pilot đang BẬT — đã khóa Auto mua (F2). Tắt Safe Co-Pilot nếu muốn mở khóa."
            else:
                self.auto_running = not self.auto_running
                if not self.auto_running:
                    self.xa_running = False
                    self._auto_started_by_xa = False
                    self.auto_roll = False
                    self.orb_pickup_enabled = False
                    self.agent_autoplay_enabled = False
                    self.cfg.agent_autoplay_enabled = False
                    self.agent_executor.shadow_only = True
                    getattr(self.controller, "request_abort", lambda: None)()
                    self.cfg.save()
                    log_msg = "⏹️ Autoplay đã dừng (đã tắt kèm Roll & Nhặt Bóng)."
                else:
                    getattr(self.controller, "clear_abort", lambda: None)()
                    self.agent_autoplay_enabled = True
                    self.agent_executor.shadow_only = False
                    self.orb_pickup_enabled = bool(self.cfg.auto_orb_pickup)
                    need_ensure_targets = True
        if need_ensure_targets:
            self._ensure_autoplay_targets()
            with self._targets_lock:
                n_targets = len(self.target_champs)
            log_msg = (
                f"▶️ Đã BẬT Autoplay Computer-Use (26 thao tác • {n_targets} tướng mục tiêu). "
                "Click vào cửa sổ TFT để Agent bắt đầu!"
            )
        if log_msg:
            self.emit_log(log_msg)
        self._emit_status()

    def _stop_xa_cleanly(self, log_msg: str) -> None:
        with self._toggle_lock:
            self.xa_running = False
            if self._auto_started_by_xa and not self.agent_autoplay_enabled:
                self.auto_running = False
            self._auto_started_by_xa = False
        self.emit_log(log_msg)

    def toggle_xa(self) -> None:
        logs: List[str] = []
        with self._toggle_lock:
            if self.safe_mode:
                self.xa_running = False
                self._auto_started_by_xa = False
                logs.append("🛡️ Safe Co-Pilot đang BẬT — đã khóa Xả Vàng (F3).")
            else:
                self.xa_running = not self.xa_running
                if self.xa_running:
                    getattr(self.controller, "clear_abort", lambda: None)()
                    self._auto_started_by_xa = not self.auto_running
                    self.auto_running = True
                    # Warn if all target champs have 0% odds at current level
                    targets_s, _ = self._get_targets_snapshot()
                    odds = self.live_pool.calc_targets_roll_odds(self.current_level, targets_s)
                    if targets_s and odds["hit_any_pct"] <= 0.0:
                        logs.append(f"⚠️ CẢNH BÁO CẤP ĐỘ (Lv{self.current_level}): 0% tỉ lệ ra tướng mục tiêu!")
                    logs.append("🔥 ĐÃ BẬT XẢ VÀNG (F3): bỏ qua mốc ECO, tự dừng khi bắt tướng thất bại 3 lần.")
                else:
                    self.xa_running = False
                    if self._auto_started_by_xa and not self.agent_autoplay_enabled:
                        self.auto_running = False
                    self._auto_started_by_xa = False
                    logs.append("🛑 ĐÃ TẮT XẢ VÀNG.")
        for m in logs:
            self.emit_log(m)
        self._emit_status()

    def toggle_roll(self) -> None:
        log_msg = ""
        with self._toggle_lock:
            if self.safe_mode:
                self.auto_roll = False
                log_msg = "🛡️ Safe Co-Pilot đang BẬT — đã khóa Tự động Roll (F4)."
            else:
                self.auto_roll = not self.auto_roll
                self.cfg.auto_roll_eco = self.auto_roll
                self.cfg.save()
                eco_val = max(0, min(100, int(self.cfg.eco_threshold)))
                if self.auto_roll:
                    if self.agent_autoplay_enabled:
                        log_msg = (
                            f"🎲 Tự động Roll ECO (>{eco_val}v): BẬT — Mode A sẽ tự slow-roll giữ sàn {eco_val}v "
                            "khi dư vàng (nhường ưu tiên Mua Tướng/Lên Cấp)."
                        )
                    else:
                        log_msg = (
                            f"🎲 Tự động Roll ECO (>{eco_val}v): BẬT — Mode B sẽ tự roll khi vàng ≥ {max(2, eco_val + 2)}v."
                        )
                else:
                    log_msg = f"🎲 Tự động Roll ECO (>{eco_val}v): TẮT."
        if log_msg:
            self.emit_log(log_msg)
        self._emit_status()

    def toggle_orb_pickup(self) -> None:
        log_msg = ""
        with self._toggle_lock:
            if self.safe_mode:
                self.orb_pickup_enabled = False
                log_msg = "🛡️ Safe Co-Pilot đang BẬT — đã khóa Tự nhặt bóng vật phẩm."
            else:
                self.orb_pickup_enabled = not self.orb_pickup_enabled
                self.cfg.auto_orb_pickup = self.orb_pickup_enabled
                self.cfg.save()
                if self.orb_pickup_enabled:
                    getattr(self.controller, "clear_abort", lambda: None)()
                    log_msg = "✨ BẬT NHẶT ĐỒ: Tự nhặt bóng vật phẩm & xu vàng (giữ chuột trái để nhường tay)."
                else:
                    log_msg = "⏹️ TẮT NHẶT ĐỒ (vẫn giữ gợi ý Lõi & Mốc lên cấp trên Overlay)."
        if log_msg:
            self.emit_log(log_msg)
        self._emit_status()

    def toggle_flex(self) -> None:
        self.flex_enabled = not self.flex_enabled
        self.cfg.auto_flex_comp = self.flex_enabled
        self.cfg.save()
        self.emit_log(f"🎯 FLEX BÀI TỰ ĐỘNG: {'BẬT' if self.flex_enabled else 'TẮT'}.")
        self._emit_status()

    def toggle_qwen(self) -> None:
        start_bg_init = False
        log_msg = ""
        with self._toggle_lock:
            if self._qwen_init_busy:
                log_msg = "⏳ Qwen3 AI đang khởi tạo ở nền, vui lòng chờ giây lát..."
            elif not self.llm_advisor.enabled:
                self._qwen_init_busy = True
                self.cfg.qwen_enabled = True
                self.cfg.save()
                start_bg_init = True
                log_msg = "🧠 Đang khởi chạy Qwen3 AI cục bộ ở nền..."
            else:
                self.llm_advisor.enabled = False
                self.cfg.qwen_enabled = False
                self.cfg.save()
                log_msg = "⏹️ Đã TẮT cố vấn chiến thuật Qwen3 (chạy thuần Rule + MetaTFT)."
        if log_msg:
            self.emit_log(log_msg)
        self._emit_status()

        if start_bg_init:
            def _qwen_init_worker() -> None:
                try:
                    ok, detail = self.llm_advisor.initialize()
                except Exception as exc:
                    ok, detail = False, f"Lỗi khởi tạo Qwen3: {exc}"
                with self._toggle_lock:
                    self._qwen_init_busy = False
                    still_wanted = bool(self.cfg.qwen_enabled) and not self._stop_event.is_set()
                    if still_wanted and ok:
                        self.llm_advisor.enabled = True
                        self.cfg.qwen_enabled = True
                    else:
                        self.llm_advisor.enabled = False
                        if not ok:
                            self.cfg.qwen_enabled = False
                            self.cfg.save()
                        elif not still_wanted:
                            try:
                                self.llm_advisor.shutdown()
                            except Exception:
                                pass
                if still_wanted:
                    if ok:
                        self.emit_log(f"🧠 Đã BẬT Qwen3 AI cục bộ ({detail}).")
                    else:
                        self.emit_log(f"ℹ️ {detail}")
                self._emit_status()

            threading.Thread(target=_qwen_init_worker, name="QwenInitWorker", daemon=True).start()

    def toggle_shadow_hud(self) -> None:
        self.shadow_hud_enabled = not self.shadow_hud_enabled
        self.cfg.agent_shadow_hud = self.shadow_hud_enabled
        self.cfg.save()
        if self.shadow_hud_enabled:
            self.emit_log("🤖 Đã BẬT Shadow Agent HUD: hiển thị mũi tên kế hoạch 22+ thao tác Computer-Use (0 click trong Safe Mode).")
        else:
            self.shadow_plan_signal.emit({"window": {"found": False}, "actions": [], "phase": "planning", "safe_mode": self.safe_mode})
            self.emit_log("⏹️ Đã TẮT Shadow Agent HUD.")
        self._emit_status()

    def toggle_agent_autoplay(self, enabled: Optional[bool] = None) -> None:
        log_msg = ""
        need_ensure_targets = False
        with self._toggle_lock:
            if self.safe_mode:
                self.agent_autoplay_enabled = False
                self.orb_pickup_enabled = False
                self.agent_executor.shadow_only = True
                log_msg = "🛡️ Safe Co-Pilot đang BẬT — Agent chỉ chạy chế độ Shadow Dry-Run (0 click). Tắt Safe Mode nếu muốn chạy Auto Agent."
            else:
                self.agent_autoplay_enabled = (not self.agent_autoplay_enabled) if enabled is None else bool(enabled)
                self.cfg.agent_autoplay_enabled = False  # Never auto-arm live clicks on cold restart!
                self.agent_executor.shadow_only = not self.agent_autoplay_enabled
                if self.agent_autoplay_enabled:
                    getattr(self.controller, "clear_abort", lambda: None)()
                    self.auto_running = True
                    if self.cfg.auto_orb_pickup:
                        self.orb_pickup_enabled = True
                    need_ensure_targets = True
                    log_msg = "🤖 Đã BẬT Computer-Use Auto Agent (26 thao tác, xác minh sau hành động & Anti-Loop 5s)."
                else:
                    # C9: Disable ONLY Agent Autoplay so user can run Classic Mode B (Shop Buy + F4 Eco-Roll) while auto_running=True!
                    if not self.auto_running and not self.orb_pickup_enabled:
                        getattr(self.controller, "request_abort", lambda: None)()
                    if self.auto_running:
                        eco_val = max(0, min(100, int(self.cfg.eco_threshold)))
                        log_msg = (
                            f"⏹️ Đã TẮT Computer-Use Auto Agent — chuyển sang Classic Mode B "
                            f"(Tự mua Shop + F4 Roll ECO >{eco_val}v)."
                        )
                    else:
                        log_msg = "⏹️ Đã TẮT Computer-Use Auto Agent (chuyển về Shadow Dry-Run)."
                self.cfg.save()
        if need_ensure_targets:
            self._ensure_autoplay_targets()
        if log_msg:
            self.emit_log(log_msg)
        self._emit_status()

    def scan_board_now(self) -> List[Tuple[int, int]]:
        """Scan ally green HP bars on the 28-hex board right now."""
        win = self.roi.find_tft_window()
        scan_rect = win["board_scan_rect"]
        bgr = grab_region_bgr(scan_rect)
        if bgr is None:
            return []
        bars = BoardVisionScanner.detect_green_hp_bars(bgr, scan_rect[0], scan_rect[1], win["scale"])
        board_hexes = self._get_active_board_hexes(win)
        occupied = BoardVisionScanner.map_bars_to_hexes(bars, board_hexes, win["scale"])
        self.detected_board_hexes = occupied
        self.board_scan_signal.emit(occupied)
        if occupied:
            self.emit_log(f"⬡ Sa bàn tự động: phát hiện {len(occupied)} tướng trên sân!")
        else:
            self.emit_log("⬡ Đã căn sẵn 28 ô sa bàn tự động (chưa thấy thanh máu tướng xanh trên sân).")
        return occupied

    def set_manual_board_hexes(self, hexes: List[Tuple[int, int]]) -> None:
        """Synchronize manually edited 28-hex board selections from TacticalBoardDialog back into BotRunner & HUD."""
        clean = [(int(r), int(c)) for r, c in hexes]
        self.detected_board_hexes = list(clean)
        self.board_scan_signal.emit(list(clean))

    def trigger_mirror_board(self) -> None:
        """Flip team formation horizontally (col <-> 6 - col) to counter enemy carry side."""
        if self.safe_mode:
            # In Safe Co-Pilot mode, flip ONLY the MetaTFT Ghost visual preview (ZERO mouse drags!)
            self.mirror_flipped = not self.mirror_flipped
            self.refresh_ghost_board()
            self.emit_log("🛡️ [Safe Co-Pilot] Đã lật cánh sơ đồ Bóng Ma MetaTFT trên HUD (không chạm chuột).")
            return
        def _worker() -> None:
            try:
                win = self.roi.find_tft_window()
                if not self.roi.is_tft_foreground():
                    self.emit_log("⚠️ Hãy click vào cửa sổ game TFT trước khi Đảo Bài (F10).")
                    return
                occupied = self.scan_board_now()
                if not occupied:
                    self.emit_log("⚠️ Chưa thấy ô tướng nào trên Sa Bàn (hãy quét trong pha chuẩn bị).")
                    return
                board_hexes = self._get_active_board_hexes(win)
                expected_pairs = 0
                seen_exp: set[Tuple[int, int]] = set()
                for r, c in sorted(set(occupied)):
                    if (r, c) in seen_exp or c == 3:
                        continue
                    mrc = (r, 6 - c)
                    if board_hexes.get((r, c)) and board_hexes.get(mrc):
                        seen_exp.add((r, c))
                        seen_exp.add(mrc)
                        expected_pairs += 1
                self._action_in_flight = True
                try:
                    swaps = self.controller.mirror_board_units(occupied, board_hexes)
                    mirrored_pairs = list(getattr(self.controller, "last_mirrored_pairs", []) or [])
                    try:
                        self.controller.last_mirrored_pairs = []
                    except Exception:
                        pass
                finally:
                    self._action_in_flight = False
                if swaps <= 0:
                    self.emit_log("⚠️ Đảo bài tự động (F10): Không đảo được cặp tướng nào (0 cặp — đang bận hoặc mất focus TFT).")
                    return
                if mirrored_pairs:
                    try:
                        self.state.mirror_board_state(pairs=mirrored_pairs)
                    except TypeError:
                        for src_rc, dst_rc in mirrored_pairs:
                            self.state.move_unit(("board", src_rc), ("board", dst_rc))
                else:
                    self.state.mirror_board_state()
                self._round_mirrors_done += 1
                self._clear_llm_mirror_side()
                if expected_pairs <= 0 or not mirrored_pairs or len(mirrored_pairs) >= expected_pairs:
                    self.mirror_flipped = not self.mirror_flipped
                    self.refresh_ghost_board()
                    self.emit_log(f"🔄 Đảo bài tự động (F10): Đã đảo đủ {swaps}/{max(swaps, expected_pairs)} cặp tướng trái ⇄ phải!")
                else:
                    self.refresh_ghost_board()
                    self.emit_log(
                        f"⚠️ Đảo bài tự động (F10): Chỉ đảo được {len(mirrored_pairs)}/{expected_pairs} cặp tướng (đã dừng giữa chừng)."
                    )
            finally:
                close_mss()

        threading.Thread(target=_worker, daemon=True).start()

    def trigger_scout_7(self) -> None:
        """Run 2-phase live lobby Scout 7 Houses report (instant from TFTEoGStats + optional board scan)."""
        with self._scout_lock:
            if self._manual_scout_active:
                return
            self._manual_scout_active = True

        def _worker() -> None:
            try:
                self.emit_log("🔭 Đang quét nhanh 7 nhà đối thủ...")
                targets_snap, comp_snap = self._get_targets_snapshot()
                if hasattr(self.live_pool, "set_current_stage"):
                    self.live_pool.set_current_stage(self.state.stage)
                getattr(self.live_pool, "set_own_bench_copies", lambda _: None)(self._compute_own_bench_copies())
                self.live_pool.poll(targets_snap)
                win = self.roi.find_tft_window()
                side = "center"
                # If TFT window is active & NOT in Safe Co-Pilot mode, optionally quick-scout enemy carry side via key '3'
                if not self.safe_mode and win.get("found") and self.roi.is_tft_foreground():
                    scan_rect = win["board_scan_rect"]
                    side_votes = {"left": 0, "right": 0}
                    try:
                        self.agent_executor.camera_away = True
                        for _ in range(3):
                            if is_any_mouse_button_held() or not self.controller.can_act():
                                break
                            self.controller.scout_next_board()
                            time.sleep(0.11)
                            frame = grab_region_bgr(scan_rect, reject_black=True)
                            if frame is not None:
                                red_bars = BoardVisionScanner.detect_red_hp_bars(frame, scan_rect[0], scan_rect[1], win["scale"])
                                hexes = self._get_active_board_hexes(win)
                                hex_items: Dict[Tuple[int, int], int] = {}
                                for rc_r, (bx, by, _bw, _bh) in self._map_bars_to_hexes_with_bars_safe(
                                    red_bars, hexes, win["scale"]
                                ):
                                    cnt = BoardVisionScanner.count_items_under_bar(
                                        frame, bx - scan_rect[0], by - scan_rect[1], win["scale"]
                                    )
                                    hex_items[rc_r] = max(hex_items.get(rc_r, 0), max(1, cnt))
                                s_i, _, _ = BoardVisionScanner.compute_carry_side(hex_items)
                                if s_i in side_votes:
                                    side_votes[s_i] += 1
                    finally:
                        returned = bool(self.controller.return_home_board())
                        if not returned:
                            time.sleep(0.12)
                            returned = bool(self.controller.return_home_board())
                        if returned:
                            self.agent_executor.camera_away = False
                        else:
                            self.agent_executor.camera_away = True
                    if side_votes["left"] > side_votes["right"]:
                        side = "left"
                    elif side_votes["right"] > side_votes["left"]:
                        side = "right"

                self.enemy_carry_side = side
                report = self.scout_analyzer.analyze_from_live_pool(
                    self.live_pool.players,
                    comp_snap,
                    enemy_carry_side=side,
                )
                four_rem = sum(
                    self.live_pool.get_pool_info(ck)["remaining"]
                    for ck, ch in self.db.champions.items()
                    if ch.cost == 4
                )
                report["four_cost_remaining"] = four_rem
                self.scout_toast_signal.emit(report)
                self.refresh_ghost_board()

                cnt = report["contested_count"]
                if cnt > 0:
                    self.emit_log(f"🔭 [Scout 7 nhà] ⚠️ Bị tranh bài ({cnt} nhà) • {report['side_advice']}")
                else:
                    self.emit_log(f"🔭 [Scout 7 nhà] ✅ Rộng bài (0 nhà tranh) • {report['side_advice']}")
            finally:
                with self._scout_lock:
                    self._manual_scout_active = False
                close_mss()

        try:
            threading.Thread(target=_worker, daemon=True).start()
        except Exception:
            with self._scout_lock:
                self._manual_scout_active = False
            raise

    # ---- Helpers ----
    @staticmethod
    def _map_bars_to_hexes_with_bars_safe(
        bars: List[Tuple[int, int, int, int]],
        board_hexes: Dict[Tuple[int, int], Tuple[int, int]],
        scale: float,
        item_counts: Optional[Any] = None,
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int, int, int]]]:
        """Single-pass 1-to-1 bar->hex matching returning [(rc, (bx, by, bw, bh)), ...] with compat fallback."""
        if not bars or not board_hexes:
            return []
        fn = getattr(BoardVisionScanner, "map_bars_to_hexes_with_bars", None)
        if callable(fn):
            try:
                raw = fn(bars, board_hexes, scale, item_counts=item_counts)
            except TypeError:
                raw = fn(bars, board_hexes, scale)
            items = list(raw.items()) if isinstance(raw, dict) else list(raw or [])
            out: List[Tuple[Tuple[int, int], Tuple[int, int, int, int]]] = []
            for a, b in items:
                if isinstance(a, (tuple, list)) and len(a) == 4 and isinstance(b, (tuple, list)) and len(b) == 2:
                    rc_p, bar_p = (int(b[0]), int(b[1])), (int(a[0]), int(a[1]), int(a[2]), int(a[3]))
                else:
                    rc_p, bar_p = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                out.append((rc_p, bar_p))
            return out
        y_foot_offset = 74.0 * scale
        max_dist = 78.0 * scale
        cand_pairs: List[Tuple[float, int, Tuple[int, int]]] = []
        for b_idx, (bx, by, _bw, _bh) in enumerate(bars):
            foot_y = by + y_foot_offset
            for rc_h, (hx, hy) in board_hexes.items():
                d_h = math.hypot(bx - hx, foot_y - hy)
                if d_h < max_dist:
                    cand_pairs.append((d_h, b_idx, rc_h))
        cand_pairs.sort(key=lambda t: t[0])
        used_b: set[int] = set()
        used_rc: set[Tuple[int, int]] = set()
        out_fb: List[Tuple[Tuple[int, int], Tuple[int, int, int, int]]] = []
        for _d_h, b_idx, rc_h in cand_pairs:
            if b_idx in used_b or rc_h in used_rc:
                continue
            used_b.add(b_idx)
            used_rc.add(rc_h)
            out_fb.append((rc_h, bars[b_idx]))
        return out_fb

    def _check_human_manual_drag_invalidation(self) -> None:
        """Invalidate cached board hex identities when TFT.log detects a human manual drag."""
        es_drag_ts = float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0)
        if es_drag_ts <= self._last_seen_human_drag_ts:
            return
        if bool(getattr(self.controller, "is_bot_dragging", False)):
            self._last_seen_human_drag_ts = es_drag_ts
            return
        bot_drag_end = float(getattr(self.controller, "last_bot_drag_end_ts", 0.0) or 0.0)
        if abs(es_drag_ts - bot_drag_end) <= 2.6:
            self._last_seen_human_drag_ts = es_drag_ts
            return
        self._last_seen_human_drag_ts = es_drag_ts
        inv_fn = getattr(self.state, "invalidate_board_identities", None)
        if callable(inv_fn):
            try:
                inv_fn(reason="human_drag")
            except TypeError:
                inv_fn()

    def _make_effective_window(self, win: Dict[str, Any]) -> Dict[str, Any]:
        """Return window dict with active manual/auto ROIs applied so Agent honors F7/F8/F11 calibration."""
        if self.cfg.auto_roi_standalone:
            return win
        eff = dict(win)
        sr, slots, grect = self._get_active_shop_and_gold_rects(win)
        eff["shop_rect"] = sr
        eff["shop_slots"] = slots
        eff["gold_rect"] = grect
        eff["board_hexes"] = self._get_active_board_hexes(win)
        return eff

    def _process_log_events(self) -> None:
        """Consume real-time incremental UE 5.7 TFT.log events (<0.2ms) for exact Carousel/Buy/3*/Streak/Drag sync."""
        with self._event_dispatch_lock:
            with self._event_lock:
                events = self.event_stream.poll()
                need_bootstrap = (not self._event_stream_bootstrapped) and self.event_stream._initialized
                if need_bootstrap:
                    self._event_stream_bootstrapped = True
                    boot_enc = self.event_stream.opening_encounter
                    boot_unlocks = list(self.event_stream.unlocked_champs)
                    boot_streak = self.event_stream.win_streak
                    boot_phase = self.event_stream.phase
                    boot_afks = list(self.event_stream.afk_players)
                    boot_stage_floor = getattr(self.event_stream, "stage_floor", "")
            if need_bootstrap:
                if boot_stage_floor:
                    self._promote_stage_floor_if_behind(boot_stage_floor)
                if boot_phase in ("planning", "combat", "carousel"):
                    self.live_pool.apply_log_phase(boot_phase)
                    self.state.update_hud(in_combat=(boot_phase == "combat"))
                if boot_streak != 0:
                    self.state.update_hud(streak=boot_streak)
                if boot_enc or boot_unlocks:
                    with self.state._lock:
                        if boot_enc:
                            self.state.opening_encounter = boot_enc
                        for ck_u in boot_unlocks:
                            if ck_u not in self.state.unlocked_champs:
                                self.state.unlocked_champs.append(ck_u)
                for pname in boot_afks:
                    self.live_pool.apply_afk_event(pname, True)
            if not events:
                self._check_human_manual_drag_invalidation()
                return
            now = time.time()
            for ev in events:
                k = ev.kind
                d = ev.data
                if k == "match_start":
                    self.reset_match_state(keep_log_stream=True)
                    self._last_match_reset_ts = time.time()
                    self.state.update_hud(streak=0, in_combat=False)
                    self.live_pool.apply_log_phase("planning")
                    self.emit_log("🏁 [Sự kiện TFT.log] Đã vào trận đấu mới — bắt đầu theo dõi sự kiện thời gian thực!")
                elif k == "match_end":
                    self._round_spell_champs.clear()
                    self._round_timer_s = None
                    self._round_timer_ts = 0.0
                    self.state.update_hud(in_combat=False)
                    self.live_pool.apply_log_phase("planning")
                    if d.get("victory"):
                        self.emit_log("🏆 [Sự kiện TFT.log] Chiến thắng TOP 1 — kết thúc trận đấu!")
                    else:
                        self.emit_log("🏁 [Sự kiện TFT.log] Kết thúc trận đấu.")
                elif k == "combat_spell":
                    st_sp = str(self.state.stage or "").strip()
                    is_pve_sp = st_sp.startswith("1-") or st_sp.endswith("-7")
                    if not self.agent_executor.camera_away and not is_pve_sp:
                        ck = normalize_champ_key(str(d.get("champ_key") or d.get("champ") or ""))
                        if ck:
                            self._round_spell_champs.add(ck)
                elif k == "phase_change":
                    ph = str(d.get("phase") or "")
                    prev_ph = str(d.get("prev") or "")
                    self._promote_stage_floor_if_behind(
                        d.get("stage_floor") or getattr(self.event_stream, "stage_floor", "")
                    )
                    if prev_ph == "carousel" or d.get("depart"):
                        self._last_carousel_exit_ts = now
                    self._round_timer_s = None
                    self._round_timer_ts = 0.0
                    self.live_pool.apply_log_phase(ph)
                    if ph == "combat":
                        self._round_spell_champs.clear()
                        self._combat_zero_streak = 0
                        self.state.update_hud(in_combat=True)
                    elif ph == "planning":
                        if prev_ph == "combat":
                            self._last_combat_exit_ts = now
                            orb_supp_s = self._post_combat_orb_suppress_s(self.state.stage)
                            with self._orb_lock:
                                self._orb_vfx_suppress_until = max(self._orb_vfx_suppress_until, now + orb_supp_s)
                                self._orb_prev_frame = []
                                self._latest_orbs_xy = []
                                self._orb_pending_confirm = False
                            if self._round_spell_champs and hasattr(self.live_pool, "identify_opponent_from_spells"):
                                own_c = set(self.live_pool.get_own_board_keys()) | set(self._get_board_keys_snapshot())
                                try:
                                    fought = self.live_pool.identify_opponent_from_spells(
                                        set(self._round_spell_champs), own_c
                                    )
                                except Exception:
                                    fought = None
                                if fought:
                                    fought_name = (
                                        getattr(fought, "name", None)
                                        or (fought.get("name") if isinstance(fought, dict) else str(fought))
                                    )
                                    self.emit_log(
                                        f"⚔️ [Matchmaking] Vừa giao tranh với: {fought_name} — cập nhật dự đoán 33% đối thủ kế!"
                                    )
                            self._round_spell_champs.clear()
                        st_val = d.get("streak")
                        self.state.update_hud(in_combat=False, streak=st_val if st_val is not None else None)
                        if prev_ph == "carousel" or d.get("depart"):
                            self._last_carousel_exit_ts = now
                            self._reset_carousel_runtime()
                    elif ph == "carousel":
                        self._round_spell_champs.clear()
                        self.state.update_hud(in_combat=False)
                        c_stage = (parse_stage(self.state.stage) or (2, 4))[0]
                        c_start = float(getattr(self.event_stream, "carousel_start_ts", 0.0) or time.time())
                        self._reset_carousel_runtime(stage_num=c_stage, start_ts=c_start)
                        self.emit_log("🎠 [Sự kiện TFT.log] Bắt đầu vòng Đi Chợ — khóa Shop & chuyển sang điều hướng vòng tròn!")
                elif k == "unit_purchase":
                    ck = normalize_champ_key(str(d.get("champ_key") or ""))
                    if ck:
                        # Consume pre-dispatched BUY_SHOP credit (FIFO, 3.0s TTL) or deduplicate passive Vision manual buys
                        should_record = False
                        with self._event_lock:
                            q = self._pending_bot_buys.get(ck)
                            if q:
                                while q and (now - q[0]) > 3.0:
                                    q.popleft()
                                if not q:
                                    self._pending_bot_buys.pop(ck, None)
                                    q = None
                            if q:
                                q.popleft()
                                if not q:
                                    self._pending_bot_buys.pop(ck, None)
                                self._log_matched_buys[ck] = now
                            else:
                                legacy_ts = self._recent_bot_buys.get(ck, 0.0)
                                recent_legacy = (now - legacy_ts) <= 3.0
                                recent_vis = (now - self._recent_vision_buys.get(ck, 0.0)) <= 2.5
                                if recent_legacy:
                                    self._recent_bot_buys.pop(ck, None)
                                    self._log_matched_buys[ck] = now
                                elif not recent_vis:
                                    self._recent_log_buys[ck] = now
                                    should_record = True
                        if should_record:
                            self.state.record_buy(ck)
                            self.live_pool.record_midround_buy(ck)
                elif k == "unit_star_up":
                    ck = str(d.get("champ_key") or "")
                    star = int(d.get("star") or 2)
                    with self._orb_lock:
                        self._orb_vfx_suppress_until = max(self._orb_vfx_suppress_until, now + 1.2)
                        self._orb_prev_frame = []
                        self._latest_orbs_xy = []
                        self._orb_pending_confirm = False
                    if ck:
                        self.state.confirm_star_up(ck, star)
                        disp = self.db.champions[ck].name if ck in self.db.champions else ck.title()
                        if star >= 3:
                            self._remove_target_champ(ck)
                            self.emit_log(f"⭐⭐⭐ [TFT.log] {disp} ĐÃ LÊN 3★ — tự động bỏ chọn mục tiêu!")
                        else:
                            self.emit_log(f"⭐⭐ [TFT.log] {disp} lên 2★!")
                elif k == "combat_victory":
                    streak = int(d.get("streak") or 0)
                    self.state.update_hud(streak=streak)
                    if streak >= 3:
                        self.emit_log(f"🔥 [Sự kiện TFT.log] Thắng giao tranh — Chuỗi thắng +{streak}!")
                elif k == "encounter":
                    enc = str(d.get("encounter") or "")
                    if enc:
                        with self.state._lock:
                            self.state.opening_encounter = enc
                        disp = self.db.champions[enc].name if enc in self.db.champions else enc.title()
                        self.emit_log(f"🎭 [Khởi đầu Mùa 19] Sự kiện Encounter: {disp}")
                elif k == "champ_unlock":
                    ck = str(d.get("champ_key") or "")
                    if ck:
                        with self.state._lock:
                            if ck not in self.state.unlocked_champs:
                                self.state.unlocked_champs.append(ck)
                        disp = self.db.champions[ck].name if ck in self.db.champions else ck.title()
                        self.emit_log(f"🔓 [Mở khóa Mùa 19] Đã mở khóa tướng đặc biệt: {disp}")
                        self._refresh_step_guide()
                elif k == "player_afk":
                    self.live_pool.apply_afk_event(str(d.get("player") or ""), bool(d.get("is_afk")))
                elif k == "item_obtain":
                    self._force_item_scan = True
                elif k == "armory_open":
                    with self._modal_lock:
                        self._anvil_opened_ts = now
                        self._anvil_opened_until = now + 15.0
                        self._armory_suppress_until = 0.0
                elif k == "armory_close":
                    with self._modal_lock:
                        self._latest_armory_items = []
                        self._anvil_opened_ts = 0.0
                        self._anvil_opened_until = 0.0
                        self._last_armory_sig = ""
                        self._last_armory_action_ts = now
                    self.armory_hud_signal.emit([])
                elif k == "augment_open":
                    self._promote_stage_floor_if_behind(
                        d.get("stage_floor") or getattr(self.event_stream, "stage_floor", "")
                    )
                    if (parse_stage(self.state.stage) or (1, 1))[0] == 1:
                        self.state.update_hud(stage="2-1")
                    self.agent_executor.rerolled_aug_slots.clear()
                    self.agent_executor._reroll_fail_slots.clear()
                    with self._modal_lock:
                        self._aug_suppress_until = 0.0
                        self._last_aug_sig = ""
                        self._aug_confirm_sig = ""
                        self._aug_confirm_streak = 0
                        self._last_aug_scan_ts = 0.0
                        self._last_seen_aug_cards = []
                        self._user_clicked_aug_idx = None
                    self.emit_log("⚡ [TFT.log] Xuất hiện bảng chọn 3 Lõi nâng cấp!")
                elif k == "augment_close":
                    picked_card = None
                    with self._modal_lock:
                        if (
                            self._user_clicked_aug_idx is not None
                            and 0 <= self._user_clicked_aug_idx < len(self._last_seen_aug_cards)
                        ):
                            picked_card = dict(self._last_seen_aug_cards[self._user_clicked_aug_idx])
                        self._last_seen_aug_cards = []
                        self._user_clicked_aug_idx = None
                        self._last_aug_action_ts = now
                    if picked_card is not None:
                        p_name = str(picked_card.get("name") or "").strip()
                        p_api = str(picked_card.get("api_name") or "").strip()
                        p_conf = float(picked_card.get("confidence", 0.0) or 0.0)
                        if (p_name or p_api) and p_conf >= 0.55:
                            self.state.add_augment(p_name or p_api, canonical_key=p_api)
                            p_raw = str(picked_card.get("raw_title") or "").strip()
                            self.emit_log(
                                f"⚡ [Tự nhận diện Lõi đã chọn] {self._format_aug_name_with_raw(p_name or p_api, p_raw)}"
                            )
                    self._clear_augment_state(force_emit=True)
            self._check_human_manual_drag_invalidation()

    def get_live_augment_context(self) -> Dict[str, Any]:
        """Return live AugmentContext, target comp, and latest modal payload for AugmentAdvisorDialog."""
        targets_snap, comp_snap = self._get_targets_snapshot()
        st_dict = self.state.to_dict()
        players_snap = self.live_pool.get_players_snapshot()
        contested_cnt = 0
        if comp_snap is not None and players_snap:
            try:
                contested_cnt = self.comp_selector._count_live_contesters(comp_snap, players_snap)
            except Exception:
                contested_cnt = 0
        aug_ctx = self._build_augment_context(
            st_dict,
            live_players=players_snap,
            overall_win_chance=self._overall_win_chance,
            contested_count=contested_cnt,
            round_timer_s=self._round_timer_s,
            equipped_counts=self._get_equipped_counts_snapshot(),
            allow_pivot=(bool(self.flex_enabled) and self._pivots_used < 2),
        )
        with self._modal_lock:
            latest_payload = dict(self._latest_aug_payload) if self._latest_aug_payload else None
            latest_titles = list(self._latest_aug_titles)
        return {
            "ctx": aug_ctx,
            "target_comp": comp_snap,
            "target_champs": targets_snap,
            "stage": aug_ctx.stage,
            "hp": aug_ctx.hp,
            "gold": aug_ctx.gold,
            "level": aug_ctx.level,
            "picked_augments": list(aug_ctx.picked_augments),
            "latest_payload": latest_payload,
            "latest_titles": latest_titles,
            "modal_open": bool(latest_payload or getattr(self.event_stream, "augment_modal_open", False)),
            "rerolled_slots": sorted(self.agent_executor.rerolled_aug_slots),
        }

    def _promote_stage_floor_if_behind(self, stage_floor_raw: Any) -> None:
        """Promote self.state.stage immediately when TFT.log reports a reliable stage_floor ahead of OCR."""
        sf_str = str(stage_floor_raw or "").strip()
        sf_pair = parse_stage(sf_str) if sf_str else None
        if sf_pair is None:
            return
        cur_raw = str(self.state.stage or "").strip()
        cur_pair = parse_stage(cur_raw) if cur_raw else None
        if not cur_raw or cur_pair is None or cur_pair < sf_pair:
            self.state.update_hud(stage=sf_str)

    def _clear_augment_state(self, force_emit: bool = False) -> None:
        with self._modal_lock:
            was_active = bool(self._latest_aug_titles or self._latest_aug_payload or self._last_aug_sig)
            self._latest_aug_titles = []
            self._latest_aug_scan = None
            self._latest_aug_payload = None
            self._last_aug_sig = ""
            self._aug_confirm_sig = ""
            self._aug_confirm_streak = 0
        if was_active or force_emit:
            self.augment_hud_signal.emit([])

    def _should_probe_augments(self, now: float) -> bool:
        """Cheap pre-capture gate deciding whether a decoupled Augment scan is due right now."""
        with self._modal_lock:
            if now < self._aug_suppress_until:
                return False
            has_armory = bool(self._latest_armory_items)
            has_payload = self._latest_aug_payload is not None
            last_scan_ts = self._last_aug_scan_ts
        if self.agent_executor.camera_away or has_armory:
            return False
        log_modal_open = bool(getattr(self.event_stream, "augment_modal_open", False))
        st_pair = parse_stage(self.state.stage) or (2, 1)
        if log_modal_open:
            if st_pair[0] == 1:
                self.state.update_hud(stage="2-1")
                st_pair = (2, 1)
            elif st_pair == (3, 1):
                self.state.update_hud(stage="3-2")
                st_pair = (3, 2)
            elif st_pair == (4, 1):
                self.state.update_hud(stage="4-2")
                st_pair = (4, 2)
        if self._compute_active_phase() != "planning":
            return False
        if log_modal_open:
            aug_open_ts = float(getattr(self.event_stream, "augment_open_ts", 0.0) or 0.0)
            if aug_open_ts > 0.0 and (now - aug_open_ts) < 0.55:
                return False
            return (now - last_scan_ts) >= 0.35
        path_b_stage_ok = st_pair in ((2, 1), (3, 1), (3, 2), (4, 1), (4, 2)) or (
            st_pair[0] == 1 and (self.state.level >= 3 or (self.current_gold or self.state.gold or 0) >= 2)
        )
        if path_b_stage_ok or has_payload:
            return (now - last_scan_ts) >= 2.0
        return False

    def _scan_and_emit_augments(
        self,
        win_bgr,
        eff_win: Dict[str, Any],
        comp_snap: Optional[MetaComp],
        now: Optional[float] = None,
        force: bool = False,
        cap_ts: Optional[float] = None,
    ) -> bool:
        """Tiered Anti-FP Augment Modal Scanner + Challenger 5-Factor Evaluator + Rich HUD Payload Emitter."""
        now_ts = time.time() if now is None else float(now)
        frame_ts = now_ts if cap_ts is None else float(cap_ts)
        log_modal_open = bool(getattr(self.event_stream, "augment_modal_open", False))
        st_pair = parse_stage(self.state.stage) or (2, 1)
        if log_modal_open:
            if st_pair[0] == 1:
                self.state.update_hud(stage="2-1")
                st_pair = (2, 1)
            elif st_pair == (3, 1):
                self.state.update_hud(stage="3-2")
                st_pair = (3, 2)
            elif st_pair == (4, 1):
                self.state.update_hud(stage="4-2")
                st_pair = (4, 2)
        cur_phase = self._compute_active_phase()

        with self._modal_lock:
            has_armory = bool(self._latest_armory_items)
            has_aug = bool(self._latest_aug_payload or self._latest_aug_titles)
            aug_suppress_until = self._aug_suppress_until
            last_aug_action_ts = self._last_aug_action_ts
            last_aug_scan_ts = self._last_aug_scan_ts
            has_payload = self._latest_aug_payload is not None

        path_b_stage1_ok = bool(
            st_pair[0] == 1 and (self.state.level >= 3 or (self.current_gold or self.state.gold or 0) >= 2)
        )
        # Universal exclusions: planning only, stage != 1-x (unless log_modal_open or Path B post-1-2 fallback), home board, no Armory modal
        if (
            cur_phase != "planning"
            or (st_pair[0] == 1 and not log_modal_open and not path_b_stage1_ok)
            or self.agent_executor.camera_away
            or has_armory
        ):
            if has_aug:
                self._clear_augment_state(force_emit=False)
            return False
        if now_ts < aug_suppress_until or frame_ts < last_aug_action_ts or win_bgr is None:
            return False

        rerolled_slots = self._sync_augment_round_safe()
        aug_open_ts = float(getattr(self.event_stream, "augment_open_ts", 0.0) or 0.0)
        if log_modal_open and aug_open_ts > 0.0 and (now_ts - aug_open_ts) < 0.55:
            return False

        if not force:
            if log_modal_open:
                if (now_ts - last_aug_scan_ts) < 0.35:
                    return False
            else:
                path_b_stage_ok = st_pair in ((2, 1), (3, 1), (3, 2), (4, 1), (4, 2)) or path_b_stage1_ok
                if not path_b_stage_ok and not has_payload:
                    return False
                if (now_ts - last_aug_scan_ts) < 2.0:
                    return False

        with self._modal_lock:
            self._last_aug_scan_ts = now_ts

        # Scan via Builder B's AugmentModalScanner if available, else fallback to OCR augment card reader
        scan_res: Optional[Dict[str, Any]] = None
        if self.aug_scanner is not None and callable(getattr(self.aug_scanner, "scan_augment_modal", None)):
            try:
                scan_res = self.aug_scanner.scan_augment_modal(
                    win_bgr,
                    eff_win,
                    self.ocr,
                    log_modal_open=log_modal_open,
                )
            except TypeError:
                try:
                    scan_res = self.aug_scanner.scan_augment_modal(win_bgr, eff_win, self.ocr)
                except Exception:
                    scan_res = None
            except Exception:
                scan_res = None
        elif self.ocr.has_ddddocr:
            titles_fb = self.ocr.detect_and_read_augment_cards(
                win_bgr, eff_win["left"], eff_win["top"], eff_win["augment_cards"]
            )
            if titles_fb:
                cards_fb = []
                for idx_c, raw_t in enumerate(titles_fb[:3]):
                    wc = eff_win["augment_cards"][idx_c] if idx_c < len(eff_win.get("augment_cards") or []) else {}
                    cards_fb.append({
                        "index": idx_c,
                        "raw_title": raw_t,
                        "tier": "",
                        "tier_conf": 0.0,
                        "reroll_available": idx_c not in rerolled_slots,
                        "reroll_conf": 0.5,
                        "card_rect": list(wc.get("card_rect") or [0, 0, 1, 1]),
                        "title_rect": list(wc.get("title_rect") or [0, 0, 1, 1]),
                        "icon_rect": list(wc.get("icon_rect") or []),
                        "reroll_rect": list(wc.get("reroll_rect") or []),
                        "click_pt": tuple(wc.get("click_pt") or (0, 0)),
                        "reroll_pt": tuple(wc.get("reroll_pt") or (0, 0)),
                    })
                scan_res = {"cards": cards_fb, "modal_tier": "", "geom_conf": 0.7}

        if not scan_res or not scan_res.get("cards"):
            should_clear = False
            with self._modal_lock:
                if frame_ts >= self._last_aug_action_ts:
                    self._aug_confirm_sig = ""
                    self._aug_confirm_streak = 0
                    should_clear = bool(self._last_aug_sig or self._latest_aug_payload)
            if should_clear:
                self._clear_augment_state(force_emit=False)
            return False

        cards = list(scan_res.get("cards") or [])[:3]
        modal_tier = str(scan_res.get("modal_tier") or "")
        titles = [str(c.get("raw_title") or "") for c in cards]
        card_tiers = [str(c.get("tier") or modal_tier or "") for c in cards]
        reroll_avail = [bool(c.get("reroll_available", True)) for c in cards]

        players_snap = self.live_pool.get_players_snapshot()
        contested_cnt = 0
        if comp_snap is not None and players_snap:
            try:
                contested_cnt = self.comp_selector._count_live_contesters(comp_snap, players_snap)
            except Exception:
                contested_cnt = 0

        if st_pair[0] == 1:
            eff_stage = "2-1"
        elif st_pair == (3, 1):
            eff_stage = "3-2"
        elif st_pair == (4, 1):
            eff_stage = "4-2"
        else:
            eff_stage = self.state.stage
        st_dict_aug = self.state.to_dict()
        if eff_stage and st_dict_aug.get("stage") != eff_stage:
            st_dict_aug["stage"] = eff_stage
        aug_ctx = self._build_augment_context(
            st_dict_aug,
            live_players=players_snap,
            overall_win_chance=self._overall_win_chance,
            contested_count=contested_cnt,
            round_timer_s=self._round_timer_s,
            equipped_counts=self._get_equipped_counts_snapshot(),
            allow_pivot=(bool(self.flex_enabled) and self._pivots_used < 2),
        )
        aug_res = self.augment_advisor.score_choices(
            titles,
            comp_snap,
            stage=eff_stage,
            ctx=aug_ctx,
            rerolled_slots=rerolled_slots,
            comp_selector=self.comp_selector,
            card_tiers=card_tiers,
            reroll_available=reroll_avail,
        )

        choices = aug_res.get("choices") or []

        # Detect single-card fade-out on the frame right before modal close when user manually clicks 1 of 3 cards.
        # Ignore rerolled slots & 2.5s post-reroll window; clear clicked latch whenever all 3 cards recover conf >= 0.55!
        with self._modal_lock:
            if len(choices) == 3 and all(float(c.get("confidence", 0.0) or 0.0) >= 0.55 for c in choices):
                self._user_clicked_aug_idx = None
            elif (
                self._user_clicked_aug_idx is None
                and (now_ts - self._last_aug_reroll_ts) >= 2.5
                and len(self._last_seen_aug_cards) == 3
                and len(choices) == 3
            ):
                same_indices: List[int] = []
                missing_indices: List[int] = []
                for idx_chk in range(3):
                    prev_c = self._last_seen_aug_cards[idx_chk]
                    curr_c = choices[idx_chk]
                    prev_id = str(prev_c.get("api_name") or prev_c.get("name") or "").strip()
                    curr_id = str(curr_c.get("api_name") or curr_c.get("name") or "").strip()
                    prev_conf = float(prev_c.get("confidence", 0.0) or 0.0)
                    curr_conf = float(curr_c.get("confidence", 0.0) or 0.0)
                    if prev_id and curr_id == prev_id and curr_conf >= 0.55:
                        same_indices.append(idx_chk)
                    elif curr_conf < 0.35 and prev_conf >= 0.65:
                        missing_indices.append(idx_chk)
                if (
                    len(same_indices) == 2
                    and len(missing_indices) == 1
                    and missing_indices[0] not in self.agent_executor.rerolled_aug_slots
                ):
                    self._user_clicked_aug_idx = missing_indices[0]

        matched_cnt = sum(1 for ch in choices if float(ch.get("confidence", 0.0)) >= 0.55)
        min_matches = 1 if log_modal_open else 2
        if len(choices) < 1 or matched_cnt < min_matches:
            should_clear = False
            with self._modal_lock:
                if frame_ts >= self._last_aug_action_ts:
                    self._aug_confirm_sig = ""
                    self._aug_confirm_streak = 0
                    should_clear = bool(self._last_aug_sig or self._latest_aug_payload)
            if should_clear:
                self._clear_augment_state(force_emit=False)
            return False

        # Path B (visual-only): require 2 consecutive matching frames to eliminate transient false positives
        confirm_sig = "|".join(
            f"{ch.get('api_name') or ch.get('name')}:{int(bool(ch.get('reroll_available', True)))}"
            for ch in choices
        )

        # Attach calibrated card geometry to every choice for Builder D's Augment HUD Overlay
        win_cards = eff_win.get("augment_cards") or []
        enriched_choices: List[Dict[str, Any]] = []
        for ch in choices:
            idx_c = int(ch.get("index", 0))
            sc_card = cards[idx_c] if idx_c < len(cards) else {}
            wc_card = win_cards[idx_c] if idx_c < len(win_cards) else {}
            c_rect = sc_card.get("card_rect") or wc_card.get("card_rect") or [0, 0, 1, 1]
            t_rect = sc_card.get("title_rect") or wc_card.get("title_rect") or [0, 0, 1, 1]
            r_rect = sc_card.get("reroll_rect") or wc_card.get("reroll_rect")
            r_pt = sc_card.get("reroll_pt") or wc_card.get("reroll_pt") or (0, 0)
            enriched = dict(ch)
            raw_t_c = str(
                ch.get("raw_title")
                or sc_card.get("raw_title")
                or (titles[idx_c] if 0 <= idx_c < len(titles) else "")
                or ""
            ).strip()
            enriched["raw_title"] = raw_t_c
            enriched["card_rect"] = [int(v) for v in c_rect]
            enriched["title_rect"] = [int(v) for v in t_rect]
            if isinstance(r_rect, (list, tuple)) and len(r_rect) >= 4:
                enriched["reroll_rect"] = [int(v) for v in r_rect]
            enriched["reroll_pt"] = (int(r_pt[0]), int(r_pt[1]))
            enriched_choices.append(enriched)

        payload: Dict[str, Any] = {
            "stage": str(aug_res.get("stage") or eff_stage or self.state.stage),
            "hp": int(aug_res.get("hp", self.state.hp)),
            "gold": int(aug_res.get("gold", self.state.gold)),
            "picked_augments": list(aug_res.get("picked_augments") or []),
            "comp_title": str(aug_res.get("comp_title") or ""),
            "modal_lang": str(aug_res.get("modal_lang") or ""),
            "best_idx": int(aug_res.get("best_idx", 0)),
            "reroll_indices": [int(i) for i in (aug_res.get("reroll_indices") or [])],
            "recommended_action": str(aug_res.get("recommended_action") or "pick"),
            "reroll_plan": dict(aug_res.get("reroll_plan") or {}),
            "choices": enriched_choices,
        }

        emit_payload: Optional[Dict[str, Any]] = None
        with self._modal_lock:
            # Modal resurrection lock: reject stale pre-action frames or active suppression windows!
            if time.time() < self._aug_suppress_until or frame_ts < self._last_aug_action_ts:
                return False
            if not log_modal_open and not force:
                if confirm_sig == self._aug_confirm_sig:
                    self._aug_confirm_streak += 1
                else:
                    self._aug_confirm_sig = confirm_sig
                    self._aug_confirm_streak = 1
                if self._aug_confirm_streak < 2 and self._latest_aug_payload is None:
                    return False
            else:
                self._aug_confirm_sig = confirm_sig
                self._aug_confirm_streak = 2

            self._latest_aug_titles = list(titles)
            self._latest_aug_scan = scan_res
            self._latest_aug_payload = payload
            if eff_stage and eff_stage != self.state.stage:
                self.state.update_hud(stage=eff_stage)

            # Remember valid scored cards (all 3 or >=2 solid matches) for manual click & close-time tracking;
            # preserve prior >=0.65 card slot if 1 card just faded below 0.35 right before augment_close!
            if len(enriched_choices) == 3 and all(float(c.get("confidence", 0.0) or 0.0) >= 0.55 for c in enriched_choices):
                self._last_seen_aug_cards = list(enriched_choices)
                self._user_clicked_aug_idx = None
            elif matched_cnt >= 2:
                if len(self._last_seen_aug_cards) == len(enriched_choices):
                    merged_seen: List[Dict[str, Any]] = []
                    for idx_m, ec in enumerate(enriched_choices):
                        ec_conf = float(ec.get("confidence", 0.0) or 0.0)
                        prev_ec = self._last_seen_aug_cards[idx_m]
                        prev_ec_conf = float(prev_ec.get("confidence", 0.0) or 0.0)
                        if ec_conf < 0.35 and prev_ec_conf >= 0.65:
                            merged_seen.append(prev_ec)
                        else:
                            merged_seen.append(ec)
                    self._last_seen_aug_cards = merged_seen
                else:
                    self._last_seen_aug_cards = list(enriched_choices)

            emit_sig = (
                f"{confirm_sig}|{payload['best_idx']}|{payload['recommended_action']}|"
                f"{payload['reroll_indices']}|{payload['comp_title']}"
            )
            if emit_sig != self._last_aug_sig:
                self._last_aug_sig = emit_sig
                emit_payload = payload

        if emit_payload is not None:
            self.augment_hud_signal.emit(emit_payload)
            c_summary = " | ".join(
                f"{int(ch['index']) + 1}) [{ch['tier']} {int(round(ch['score']))}đ] "
                f"{self._format_aug_name_with_raw(str(ch.get('name') or ''), str(ch.get('raw_title') or ''))}"
                for ch in enriched_choices
            )
            if emit_payload["recommended_action"] == "reroll" and emit_payload["reroll_indices"]:
                r_idx = emit_payload["reroll_indices"][0]
                rec_str = f"↻ ĐỔI Ô #{r_idx + 1} (dự phòng #{emit_payload['best_idx'] + 1})"
            else:
                best_ch = next((c for c in enriched_choices if c["index"] == emit_payload["best_idx"]), enriched_choices[0])
                best_disp = self._format_aug_name_with_raw(
                    str(best_ch.get("name") or ""),
                    str(best_ch.get("raw_title") or ""),
                )
                rec_str = f"★ CHỌN #{emit_payload['best_idx'] + 1} ({best_disp})"
            self.emit_log(f"✨ Cố vấn 3 Lõi ({emit_payload['stage']}): {c_summary} → {rec_str}")
        return True

    def _compute_active_phase(self) -> str:
        lp_phase = self.live_pool.phase
        es_phase = self.event_stream.phase
        st_pair = parse_stage(self.state.stage)
        # Real-time UE 5.7 TFT.log Carousel event is authoritative; stale Stage 1-1 / X-4 OCR must NOT override es_phase='planning'!
        if lp_phase == "carousel" or es_phase == "carousel":
            return "carousel"
        if st_pair is not None:
            if (
                st_pair == (1, 1)
                and es_phase == "unknown"
                and not bool(getattr(self.event_stream, "augment_modal_open", False))
                and self.state.level <= 1
                and (self.current_gold or self.state.gold or 0) == 0
                and not self.state.board
                and not self.state.bench
            ):
                return "carousel"
            depart_ts = float(getattr(self.event_stream, "carousel_depart_ts", 0.0) or 0.0)
            just_departed = depart_ts > 0.0 and (time.time() - depart_ts) < 6.0
            if st_pair[0] >= 2 and st_pair[1] == 4 and es_phase == "unknown" and not just_departed:
                return "carousel"
        if self.state.in_combat or lp_phase == "combat" or es_phase == "combat":
            return "combat"
        return "planning"

    def _compute_eff_max_board(self) -> int:
        st_dict = self.state.to_dict()
        directives = self._build_augment_directives(st_dict)
        base_max = max(1, int(st_dict.get("level") or self.current_level or 1) + directives.bonus_team_size)
        ovr = self.agent_executor.max_board_override
        eff_max = max(1, int(ovr)) if ovr is not None else base_max
        # Cap against unmapped live green HP bars so a full board with overlapping hexes never loops DEPLOY!
        vis_bars = int(getattr(self.state, "visible_board_bar_count", 0) or 0)
        tracked_n = len(st_dict.get("board") or {})
        if not st_dict.get("in_combat") and tracked_n > 0 and vis_bars > tracked_n:
            unmapped_bars = vis_bars - tracked_n
            eff_max = max(1, min(eff_max, eff_max - unmapped_bars))
        return eff_max

    def _emit_armory_tags(self, armory_items: List[Dict[str, Any]], comp_snap: Optional[MetaComp]) -> None:
        if not armory_items:
            emit_clear = False
            with self._modal_lock:
                if self._last_armory_sig:
                    self._last_armory_sig = ""
                    emit_clear = True
            if emit_clear:
                self.armory_hud_signal.emit([])
            return
        st_snap = self.state.to_dict()
        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (st_snap.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        eq_counts = self._get_equipped_counts_snapshot()
        directives_arm = self._build_augment_directives(st_snap, equipped_counts=eq_counts)
        eff_pandora = bool(directives_arm.pandora_items or self._pandora_items_detected)
        scored = _call_compat(
            self.item_planner.score_armory_choices,
            (armory_items, comp_snap, bench_comps),
            {"equipped_counts": eq_counts},
            {"pandora_items": eff_pandora},
        )
        sig = "|".join(f"{it.get('slot_idx', i)}:{it.get('key', '')}" for i, it in enumerate(armory_items))
        with self._modal_lock:
            if sig == self._last_armory_sig:
                return
            self._last_armory_sig = sig
        tags = []
        for rank, sc in enumerate(scored):
            rect = sc.get("rect")
            if not rect:
                continue
            col = "#34D399" if rank == 0 else ("#38BDF8" if rank == 1 else "#94A3B8")
            slot_num = int(sc.get("slot_idx", sc.get("index", rank))) + 1
            badge = f"★ #{rank + 1} • {int(sc['score'])}đ" if sc.get("key") else f"Mở #{slot_num}"
            tags.append((rect, badge, col))
        self.armory_hud_signal.emit(tags)

    def _score_carousel_candidates_safe(
        self,
        tracked_items: List[Dict[str, Any]],
        comp_snap: Optional[MetaComp],
        bench_comps: List[str],
        eq_counts: Dict[str, int],
        stage_num: int,
        directives: AugmentDirectives,
        owned_copies: Dict[str, int],
        enemy_tacticians_xy: List[Tuple[int, int]],
        tac_xy: Optional[Tuple[int, int]],
        center_xy: Tuple[int, int],
        scale: float,
        eff_pandora: bool = False,
        comp_item_plan: Optional[Any] = None,
        owned_board_champs: Optional[List[str]] = None,
        nav_state: str = "",
        target_champs: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Invoke ItemCraftPlanner.score_carousel_candidates() defensively with cached signature & legacy fallback."""
        scorer = getattr(self.item_planner, "score_carousel_candidates", None)
        if callable(scorer):
            try:
                self._refresh_carousel_scorer_sig()
                params = self._carousel_scorer_params
                has_varkw = self._carousel_scorer_has_varkw
                live_board = (
                    list(owned_board_champs)
                    if owned_board_champs is not None
                    else self._get_board_keys_snapshot()
                )
                targets_list = list(target_champs) if target_champs is not None else self._get_targets_snapshot()[0]
                pool_vals: Dict[str, Any] = {
                    "candidates": tracked_items,
                    "items": tracked_items,
                    "tracked_items": tracked_items,
                    "target_comp": comp_snap,
                    "comp": comp_snap,
                    "bench_components": bench_comps,
                    "bench_comps": bench_comps,
                    "equipped_counts": eq_counts,
                    "stage_num": stage_num,
                    "stage": self.state.stage,
                    "directives": directives,
                    "owned_copies": owned_copies,
                    "enemy_tacticians_xy": enemy_tacticians_xy,
                    "enemies_xy": enemy_tacticians_xy,
                    "locked_track_id": self._carousel_locked_track_id,
                    "tactician_xy": tac_xy,
                    "center_xy": center_xy,
                    "scale": scale,
                    "owned_champs": live_board,
                    "owned_board_champs": live_board,
                    "gold": int(self.state.gold or 0),
                    "hp": int(self.state.hp or 100),
                    "pandora_items": eff_pandora,
                    "comp_item_plan": comp_item_plan,
                    "nav_state": nav_state,
                    "target_champs": targets_list,
                }
                if has_varkw:
                    res = scorer(
                        tracked_items,
                        target_comp=comp_snap,
                        bench_components=bench_comps,
                        equipped_counts=eq_counts,
                        stage_num=stage_num,
                        directives=directives,
                        owned_copies=owned_copies,
                        tactician_xy=tac_xy,
                        enemy_tacticians_xy=enemy_tacticians_xy,
                        scale=scale,
                        locked_track_id=self._carousel_locked_track_id,
                        hp=int(self.state.hp or 100),
                        pandora_items=eff_pandora,
                        comp_item_plan=comp_item_plan,
                        owned_board_champs=live_board,
                        nav_state=nav_state,
                        target_champs=targets_list,
                    )
                else:
                    call_kwargs: Dict[str, Any] = {}
                    first_positional: List[Any] = []
                    for idx_p, p in enumerate(params):
                        if p.name in pool_vals:
                            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                                first_positional.append(pool_vals[p.name])
                            else:
                                call_kwargs[p.name] = pool_vals[p.name]
                        elif idx_p == 0 and p.default is inspect.Parameter.empty:
                            first_positional.append(tracked_items)
                    res = scorer(*first_positional, **call_kwargs)
                if res:
                    return list(res)
            except Exception:
                pass

        if not tracked_items:
            return []
        if stage_num >= 4 or any(normalize_item_key(it.get("key", "")) not in BASE_COMPONENTS_VI for it in tracked_items):
            scored_c = _call_compat(
                self.item_planner.score_armory_choices,
                (tracked_items, comp_snap, bench_comps),
                {"equipped_counts": eq_counts},
                {"pandora_items": eff_pandora},
            )
            return scored_c if scored_c else list(tracked_items)
        ranked = _call_compat(
            self.item_planner.rank_carousel_priorities,
            (comp_snap, bench_comps),
            {"equipped_counts": eq_counts},
            {"pandora_items": eff_pandora, "top_k": 10},
        )
        prio_rank = {str(row["key"]): i for i, row in enumerate(ranked)}
        return sorted(
            tracked_items,
            key=lambda it: (prio_rank.get(str(it.get("key", "")), 99), -float(it.get("score", 0.0))),
        )

    def _scan_carousel_context(
        self,
        win_bgr,
        eff_win: Dict[str, Any],
        comp_snap: Optional[MetaComp],
        arena_origin: Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run 12.5Hz Carousel vision -> ring tracker -> candidate scorer -> wave/barrier navigator (thread-safe!)."""
        with self._carousel_lock:
            return self._scan_carousel_context_unlocked(win_bgr, eff_win, comp_snap, arena_origin=arena_origin)

    def _scan_carousel_context_unlocked(
        self,
        win_bgr,
        eff_win: Dict[str, Any],
        comp_snap: Optional[MetaComp],
        arena_origin: Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Unlocked Carousel pipeline (caller MUST hold self._carousel_lock)."""
        now = time.time()
        if win_bgr is None:
            return None
        stage_num = (parse_stage(self.state.stage) or (2, 1))[0]
        sc = max(0.5, float(eff_win.get("scale") or 1.0))

        # Reset tracker/navigator cleanly on a brand-new Carousel event or stage change
        es_start = float(getattr(self.event_stream, "carousel_start_ts", 0.0) or 0.0)
        if es_start > 0.0 and abs(es_start - self._carousel_active_start_ts) > 1.0:
            self._reset_carousel_runtime(stage_num=stage_num, start_ts=es_start)
        elif self._carousel_active_start_ts <= 0.0 or (
            self._carousel_active_stage_num > 0 and stage_num != self._carousel_active_stage_num
        ):
            eff_start = es_start if es_start > 0.0 else (now - 12.0)
            self._reset_carousel_runtime(stage_num=stage_num, start_ts=eff_start)

        frame_idx = self._carousel_scan_frame_idx
        self._carousel_scan_frame_idx += 1

        # Build track-guided predicted ROIs when >=6 active tracks exist (refresh full ring every 6th frame)
        predicted_tracks: Optional[List[Dict[str, Any]]] = None
        if self.carousel_tracker is not None and (frame_idx % 6 != 0):
            pred_fn = getattr(self.carousel_tracker, "predict_tracks", None)
            if callable(pred_fn):
                try:
                    cand_pt = pred_fn(now)
                    if cand_pt and len(cand_pt) >= 6:
                        predicted_tracks = list(cand_pt)
                except Exception:
                    predicted_tracks = None
            else:
                raw_tracks = getattr(self.carousel_tracker, "_tracks", None) or {}
                active_tracks = [tr for tr in raw_tracks.values() if not getattr(tr, "is_static", False)]
                if len(active_tracks) >= 6:
                    cx_t, cy_t = getattr(self.carousel_tracker, "_center_xy", (0.0, 0.0))
                    rx_t, ry_t = getattr(self.carousel_tracker, "_ring_radii", (245.0 * sc, 170.0 * sc))
                    om_t = float(getattr(self.carousel_tracker, "omega", -0.33) or -0.33)
                    last_upd = float(getattr(self.carousel_tracker, "_last_update_ts", now) or now)
                    pred_list: List[Dict[str, Any]] = []
                    for tr in active_tracks:
                        # Audit L2: tr.theta is already extrapolated to last_upd inside tracker.update(); avoid double-extrapolating occlusion time!
                        dt_p = max(0.0, min(0.5, now - last_upd))
                        th_p = float(tr.theta) + om_t * dt_p
                        rho_p = float(getattr(tr, "rho", 1.0) or 1.0)
                        gx_p = cx_t + rx_t * rho_p * math.cos(th_p)
                        gy_p = cy_t + ry_t * rho_p * math.sin(th_p)
                        pred_list.append({
                            "track_id": tr.track_id,
                            "key": tr.best_key,
                            "cost": tr.best_cost,
                            "champ_cost": tr.best_cost,
                            "xy": (int(round(gx_p)), int(round(gy_p))),
                            "icon_xy": (int(round(gx_p)), int(round(gy_p - 58.0 * sc))),
                            "theta": th_p,
                            "rho": rho_p,
                        })
                    predicted_tracks = pred_list
        scan_emblems = (frame_idx < 3) or ((frame_idx % 6) == 0)

        # 1) Vision scan on arena crop (or full frame fallback) with safe TypeError compatibility
        t_scan0 = time.perf_counter()
        try:
            scan = self.item_scanner.scan_carousel_ring(
                win_bgr,
                eff_win,
                stage_num=stage_num,
                arena_origin=arena_origin,
                my_hp=int(self.state.hp or 100),
                predicted_tracks=predicted_tracks,
                scan_emblems=scan_emblems,
            )
        except TypeError:
            try:
                scan = self.item_scanner.scan_carousel_ring(
                    win_bgr,
                    eff_win,
                    stage_num=stage_num,
                    arena_origin=arena_origin,
                    my_hp=int(self.state.hp or 100),
                )
            except TypeError:
                scan = self.item_scanner.scan_carousel_ring(win_bgr, eff_win, stage_num=stage_num)
        self._carousel_last_scan_s = max(0.0, time.perf_counter() - t_scan0)
        if not isinstance(scan, dict):
            return None

        # 2) ALWAYS update CarouselRingTracker first so ring velocity & track IDs stay warm with 0 blind periods!
        tracker_res: Dict[str, Any] = {}
        if self.carousel_tracker is not None and callable(getattr(self.carousel_tracker, "update", None)):
            try:
                tracker_res = self.carousel_tracker.update(scan, now, sc) or {}
            except Exception:
                tracker_res = {}

        # Audit Fix C2: explicit key checks — NEVER use truthiness `or` that resurrects purged static FPs or un-gated Tacticians!
        tac_xy = tracker_res["tactician_xy"] if "tactician_xy" in tracker_res else scan.get("tactician_xy")
        center_xy = tracker_res.get("center_xy") or scan.get("center_xy")
        if "tracked_items" in tracker_res:
            tracked_items = list(tracker_res["tracked_items"] or [])
        elif "items" in tracker_res:
            tracked_items = list(tracker_res["items"] or [])
        else:
            tracked_items = list(scan.get("items") or [])
        omega = tracker_res.get("omega")
        tactician_speed = tracker_res.get("tactician_speed")
        ring_radii = (
            tracker_res.get("ring_radii")
            or scan.get("ring_radii")
            or (max(120.0, 245.0 * sc), max(85.0, 172.0 * sc))
        )
        enemy_tacticians_xy = list(
            (tracker_res["enemy_tacticians_xy"] if "enemy_tacticians_xy" in tracker_res else scan.get("enemy_tacticians_xy"))
            or []
        )

        if not center_xy:
            return None

        # Measure barrier glow/gradient energy patch directly between Tactician and arena center
        barrier_energy = (
            scan.get("barrier_energy")
            if scan.get("barrier_energy") is not None
            else tracker_res.get("barrier_energy")
        )
        if barrier_energy is None and tac_xy is not None:
            be_fn = scan.get("barrier_energy_patch_fn")
            if (
                callable(be_fn)
                and self.carousel_nav is not None
                and callable(getattr(self.carousel_nav, "barrier_sample_point", None))
            ):
                try:
                    sample_pt = self.carousel_nav.barrier_sample_point(tac_xy, center_xy, ring_radii)
                    barrier_energy = float(be_fn(sample_pt))
                except Exception:
                    barrier_energy = None

        # 3) Score Carousel candidates (ALL non-consumable bench items + CompItemPlan + live board + nav_state + targets)
        st_snap = self.state.to_dict()
        bench_comps: List[str] = []
        for it in (st_snap.get("item_bench") or []):
            ik_c = normalize_item_key(str(it.get("key") or ""))
            if (
                not ik_c
                or ik_c in CONSUMABLE_KEYS
                or any(
                    w in ik_c
                    for w in ("anvil", "duplicator", "remover", "reforger", "tomeoftraits", "masterwork")
                )
            ):
                continue
            bench_comps.append(ik_c)
        eq_counts = self._get_equipped_counts_snapshot()
        directives = self._build_augment_directives(st_snap, equipped_counts=eq_counts)
        eff_pandora = bool(directives.pandora_items or self._pandora_items_detected)
        targets_snap, _ = self._get_targets_snapshot()
        item_plan_snap = self._get_active_item_plan_snapshot(comp_snap)
        live_board_champs = self._get_board_keys_snapshot()
        cur_nav_state_pre = str(getattr(self.carousel_nav, "nav_state", "") or "")
        owned_copies: Dict[str, int] = {}
        for u_dict in list((st_snap.get("board") or {}).values()) + list((st_snap.get("bench") or {}).values()):
            uk = normalize_champ_key(str(u_dict.get("key") or ""))
            if uk and uk != "unknown":
                st_u = int(u_dict.get("star", 1) or 1)
                owned_copies[uk] = owned_copies.get(uk, 0) + (9 if st_u >= 3 else (3 if st_u == 2 else 1))

        scored_items = self._score_carousel_candidates_safe(
            tracked_items=tracked_items,
            comp_snap=comp_snap,
            bench_comps=bench_comps,
            eq_counts=eq_counts,
            stage_num=stage_num,
            directives=directives,
            owned_copies=owned_copies,
            enemy_tacticians_xy=enemy_tacticians_xy,
            tac_xy=tac_xy,
            center_xy=center_xy,
            scale=sc,
            eff_pandora=eff_pandora,
            comp_item_plan=item_plan_snap,
            owned_board_champs=live_board_champs,
            nav_state=cur_nav_state_pre,
            target_champs=targets_snap,
        )
        best_item = scored_items[0] if scored_items else None
        best_track_id = best_item.get("track_id", best_item.get("id")) if best_item else None
        if best_track_id is not None:
            self._carousel_locked_track_id = best_track_id

        # 4) Update CarouselNavigator state machine (HP wave timing, barrier energy, encounter zoom, pickup detection)
        encounter_zoom_active = bool(now < float(getattr(self.event_stream, "encounter_zoom_until", 0.0) or 0.0))
        nav_res: Dict[str, Any] = {}
        if self.carousel_nav is not None and callable(getattr(self.carousel_nav, "update_state", None)):
            try:
                if omega is not None:
                    nav_res = self.carousel_nav.update_state(
                        tac_xy,
                        center_xy,
                        ring_radii,
                        now,
                        sc,
                        tracked_items,
                        self._carousel_locked_track_id,
                        barrier_energy=barrier_energy,
                        encounter_zoom_active=encounter_zoom_active,
                        omega=float(omega),
                    ) or {}
                else:
                    nav_res = self.carousel_nav.update_state(
                        tac_xy,
                        center_xy,
                        ring_radii,
                        now,
                        sc,
                        tracked_items,
                        self._carousel_locked_track_id,
                        barrier_energy=barrier_energy,
                        encounter_zoom_active=encounter_zoom_active,
                    ) or {}
            except TypeError:
                try:
                    nav_res = self.carousel_nav.update_state(
                        tac_xy,
                        center_xy,
                        ring_radii,
                        now,
                        sc,
                        tracked_items,
                        self._carousel_locked_track_id,
                        barrier_energy=barrier_energy,
                        encounter_zoom_active=encounter_zoom_active,
                    ) or {}
                except Exception:
                    nav_res = {}
            except Exception:
                nav_res = {}

        self._carousel_last_nav_res = dict(nav_res) if isinstance(nav_res, dict) else None
        nav_state = str(nav_res.get("nav_state") or nav_res.get("state") or "")
        should_click = nav_res.get("should_click", True)
        if nav_state == "PICKED_DONE":
            return None

        # Audit Fix M5: Legacy stationary-barrier backoff preserves barrier-probe test WITHOUT throttling CAGED_PROBE's 0.35s cadence!
        rx = max(120.0, float(ring_radii[0]))
        ry = max(85.0, float(ring_radii[1]))
        nav_confirmed_open = nav_state in ("FREE_NAV", "OPEN", "INTERCEPT", "GRAB", "RUSH")
        if nav_confirmed_open:
            self._carousel_barrier_until = 0.0
        else:
            probe_cadence = float(getattr(self.carousel_nav, "PROBE_CADENCE_S", 0.35) or 0.35) if self.carousel_nav is not None else 0.35
            if (
                nav_state == "CAGED_PROBE"
                and self._carousel_barrier_until > 0.0
                and self._carousel_last_click_ts > 0.0
                and now >= (self._carousel_last_click_ts + probe_cadence)
            ):
                self._carousel_barrier_until = 0.0
            if now < self._carousel_barrier_until:
                return None
            if tac_xy is not None:
                r_norm = (((tac_xy[0] - center_xy[0]) / rx) ** 2 + ((tac_xy[1] - center_xy[1]) / ry) ** 2) ** 0.5
                if self._carousel_clicked_since_tac and self._carousel_prev_tac is not None and r_norm > 1.35:
                    moved = math.hypot(tac_xy[0] - self._carousel_prev_tac[0], tac_xy[1] - self._carousel_prev_tac[1])
                    if moved < 8.0 * sc:
                        if nav_state == "CAGED_PROBE" and self.carousel_nav is not None:
                            ref_click = float(
                                self._carousel_last_click_ts
                                or getattr(self.carousel_nav, "_last_probe_click_ts", 0.0)
                                or now
                            )
                            rem_probe = max(0.0, (ref_click + probe_cadence) - now)
                            backoff_s = min(probe_cadence, max(0.05, rem_probe))
                        else:
                            backoff_s = 0.65
                        self._carousel_barrier_until = now + backoff_s
                        self._carousel_prev_tac = None
                        self._carousel_clicked_since_tac = False
                        return None
        if tac_xy is not None:
            self._carousel_prev_tac = (int(round(tac_xy[0])), int(round(tac_xy[1])))

        if should_click is False:
            return None

        mode_override = nav_res.get("mode_override")
        override_wp = nav_res.get("override_wp") or nav_res.get("preposition_wp")
        if mode_override is None and override_wp is not None and nav_state in ("CAGED_WAIT", "WAIT_BARRIER", "PREPOSITION"):
            mode_override = "preposition"
        elif mode_override is None and override_wp is not None and nav_state == "CAGED_PROBE":
            mode_override = "probe"

        best_xy_raw = (best_item.get("xy") or best_item.get("pos_xy")) if best_item else None
        best_xy = (int(round(best_xy_raw[0])), int(round(best_xy_raw[1]))) if best_xy_raw else None
        best_key = str(best_item.get("key") or best_item.get("name") or "") if best_item else ""
        best_cost = int(best_item.get("champ_cost") or best_item.get("cost") or 0) if best_item else 0

        obstacles: List[Tuple[int, int]] = []
        for it in tracked_items:
            it_xy = it.get("xy") or it.get("pos_xy")
            if not it_xy:
                continue
            it_tid = it.get("track_id", it.get("id"))
            if best_track_id is not None and it_tid == best_track_id:
                continue
            ix, iy = int(round(it_xy[0])), int(round(it_xy[1]))
            if best_xy is not None and abs(ix - best_xy[0]) <= 8 and abs(iy - best_xy[1]) <= 8:
                continue
            obstacles.append((ix, iy))

        ctx_latency_s = round(max(0.08, min(0.35, float(self._carousel_est_latency_s))), 3)
        t_rel_est_val = nav_res.get("t_rel_est")

        if mode_override in ("preposition", "probe") and override_wp is not None:
            return {
                "tactician_xy": (int(round(tac_xy[0])), int(round(tac_xy[1]))) if tac_xy else None,
                "target_xy": best_xy,
                "center_xy": (int(round(center_xy[0])), int(round(center_xy[1]))),
                "obstacles_xy": obstacles,
                "target_name": best_key,
                "target_cost": best_cost,
                "track_id": best_track_id,
                "omega": omega,
                "ring_radii": (float(ring_radii[0]), float(ring_radii[1])),
                "tactician_speed": tactician_speed,
                "prev_orbit_dir": self._carousel_prev_orbit_dir,
                "nav_state": nav_state or ("CAGED_WAIT" if mode_override == "preposition" else "CAGED_PROBE"),
                "should_click": True,
                "mode_override": mode_override,
                "override_wp": (int(round(override_wp[0])), int(round(override_wp[1]))),
                "latency_s": ctx_latency_s,
                "t_rel_est": t_rel_est_val,
                "reason": str(
                    nav_res.get("reason")
                    or ("Canh mép rào chờ mở cửa" if mode_override == "preposition" else "Thử cổng rào chờ mở cửa")
                ),
            }

        if not tac_xy or not best_xy:
            return None

        return {
            "tactician_xy": (int(round(tac_xy[0])), int(round(tac_xy[1]))),
            "target_xy": best_xy,
            "center_xy": (int(round(center_xy[0])), int(round(center_xy[1]))),
            "obstacles_xy": obstacles,
            "target_name": best_key,
            "target_cost": best_cost,
            "track_id": best_track_id,
            "omega": omega,
            "ring_radii": (float(ring_radii[0]), float(ring_radii[1])),
            "tactician_speed": tactician_speed,
            "prev_orbit_dir": self._carousel_prev_orbit_dir,
            "nav_state": nav_state or "FREE_NAV",
            "should_click": bool(should_click),
            "latency_s": ctx_latency_s,
            "t_rel_est": t_rel_est_val,
        }

    def _sync_swap_round_memory(self) -> None:
        """Reset per-round board swap/mirror caps & free-roll counters whenever stage advances."""
        st_cur = str(self.state.stage or "").strip()
        if st_cur and st_cur != self._swap_stage_key:
            self._swap_stage_key = st_cur
            self._round_swaps_done = 0
            self._round_mirrors_done = 0
            if self._free_roll_used_stage and self._free_roll_used_stage != st_cur:
                self._free_roll_used_stage = ""
            self._free_rolls_used_this_stage_count = 0

    def _compute_free_rolls_remaining(
        self,
        st_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, int, str]:
        """Compute (free_rolls_per_round, free_rolls_remaining, compat_free_roll_used_stage) incl. Commerce Core (3/round)."""
        self._sync_swap_round_memory()
        st_cur = str(self.state.stage or "").strip()
        augs = list((st_dict or {}).get("augments") or []) if st_dict is not None else self._get_augments_snapshot()
        directives = self._build_augment_directives(st_dict=st_dict, augs=augs)
        commerce_core = bool(getattr(directives, "commerce_core", False))
        if not commerce_core and augs:
            for a_raw in augs:
                tok = "".join(c for c in strip_accents(str(a_raw or "")).lower() if c.isalnum())
                if "commercecore" in tok or "trungtamthuongmai" in tok:
                    commerce_core = True
                    break
        explicit_per_round = int(getattr(directives, "free_rolls_per_round", 0) or 0)
        if explicit_per_round > 0:
            free_rolls_per_round = explicit_per_round
        elif commerce_core:
            free_rolls_per_round = 3
        elif bool(getattr(directives, "free_roll_each_round", False)):
            free_rolls_per_round = 1
        else:
            free_rolls_per_round = 0
        used_this_stage = (
            max(0, int(self._free_rolls_used_this_stage_count))
            if (st_cur and (self._swap_stage_key == st_cur or self._free_roll_used_stage == st_cur))
            else 0
        )
        if used_this_stage == 0 and st_cur and self._free_roll_used_stage == st_cur:
            used_this_stage = 1
        free_rolls_remaining = max(0, free_rolls_per_round - used_this_stage)
        compat_used_stage = st_cur if (free_rolls_per_round > 0 and free_rolls_remaining <= 0) else ""
        return free_rolls_per_round, free_rolls_remaining, compat_used_stage

    def _sync_orb_round_memory(self) -> None:
        """Clear per-round orb click counters/blacklist & swap counter whenever stage advances so later drops never get blocked."""
        st_cur = str(self.state.stage or "").strip()
        with self._orb_lock:
            if st_cur and st_cur != self._orb_stage_key:
                was_nonempty = bool(self._orb_stage_key)
                self._orb_stage_key = st_cur
                self._orb_click_counts.clear()
                self._orb_fail_counts.clear()
                self._orb_suppress_until.clear()
                self._orb_blacklist.clear()
                self._orb_prev_frame = []
                self._orb_pending_confirm = False
                self._orb_fast_yield_ts.clear()
                self._last_orb_target_xy = None
                if was_nonempty:
                    self._round_timer_s = None
                    self._round_timer_ts = 0.0
        self._sync_swap_round_memory()

    def _compute_orb_walk_target_safe(
        self,
        orb_xy: Tuple[int, int],
        unit_bars: List[Tuple[int, int, int, int]],
        tactician_xy: Optional[Tuple[int, int]],
        scale: float,
        attempt: int,
        win: Dict[str, Any],
    ) -> Tuple[int, int]:
        """Invoke BoardVisionScanner.compute_orb_walk_target(...) safely with direct orb_xy fallback."""
        fn = getattr(BoardVisionScanner, "compute_orb_walk_target", None)
        if not callable(fn):
            return orb_xy
        board_hexes_map = win.get("board_hexes") or {}
        occ_hex_pts: List[Tuple[int, int]] = []
        with self.state._lock:
            occ_rcs = list(self.state.board.keys())
        if not occ_rcs and self.detected_board_hexes:
            occ_rcs = list(self.detected_board_hexes)
        for rc_o in occ_rcs:
            hpt = board_hexes_map.get(rc_o)
            if hpt and len(hpt) >= 2:
                occ_hex_pts.append((int(hpt[0]), int(hpt[1])))
        try:
            res = fn(orb_xy, tactician_xy, unit_bars, occ_hex_pts, win, attempt=int(attempt))
            if isinstance(res, (tuple, list)) and len(res) >= 2:
                if isinstance(res[0], (tuple, list)) and len(res[0]) >= 2:
                    return (int(round(res[0][0])), int(round(res[0][1])))
                return (int(round(res[0])), int(round(res[1])))
        except TypeError:
            arena_rect = win.get("orb_scan_rect") or win.get("board_scan_rect")
            opt_args: Dict[str, Any] = {
                "unit_bars": unit_bars,
                "unit_bars_xy": unit_bars,
                "exclude_bars": unit_bars,
                "tactician_xy": tactician_xy,
                "tac_xy": tactician_xy,
                "board_hexes_occ": occ_hex_pts,
                "win": win,
                "scale": scale,
                "attempt": int(attempt),
                "arena_rect": arena_rect,
            }
            try:
                res2 = _call_compat(fn, (orb_xy,), {}, opt_args)
                if isinstance(res2, (tuple, list)) and len(res2) >= 2:
                    if isinstance(res2[0], (tuple, list)) and len(res2[0]) >= 2:
                        return (int(round(res2[0][0])), int(round(res2[0][1])))
                    return (int(round(res2[0])), int(round(res2[1])))
            except Exception:
                pass
        except Exception:
            pass
        return orb_xy

    def _scan_live_orbs_now(
        self,
        win: Dict[str, Any],
        phase: str,
        shop_hud_visible: Optional[bool] = None,
        sell_banner_active: bool = False,
        orb_crop_bgr: Optional[Any] = None,
    ) -> Tuple[List[Tuple[int, int, str]], Optional[Tuple[int, int]]]:
        """Fast (<3ms) full-arena Prismatic/Gold/Blue/Silver orb + Tactician scan with 2-frame temporal confirmation & VFX suppression."""
        with self._orb_lock:
            self._sync_orb_round_memory()
            now = time.time()
            with self._modal_lock:
                aug_or_armory_active = bool(
                    self._latest_aug_titles
                    or self._latest_armory_items
                    or now < self._anvil_opened_until
                )
            _ret_attr = getattr(self.event_stream, "is_carousel_returning", False)
            is_car_ret = bool(_ret_attr() if callable(_ret_attr) else _ret_attr)
            enc_zoom_active = now < float(getattr(self.event_stream, "encounter_zoom_until", 0.0) or 0.0)
            star_up_ts_es = float(getattr(self.event_stream, "last_star_up_ts", 0.0) or 0.0)
            star_up_vfx_active = star_up_ts_es > 0.0 and now < (star_up_ts_es + 1.2)
            st_orb = str(self.state.stage or "").strip()
            pvp_portal_window = bool(
                self._round_timer_s is not None
                and (now - self._round_timer_ts) < 3.5
                and self._round_timer_s <= 3
                and not (st_orb.startswith("1-") or st_orb.endswith("-7"))
            )
            if (
                phase != "planning"
                or self.agent_executor.camera_away
                or sell_banner_active
                or bool(getattr(self.event_stream, "augment_modal_open", False))
                or aug_or_armory_active
                or now < self._orb_vfx_suppress_until
                or star_up_vfx_active
                or is_car_ret
                or enc_zoom_active
                or pvp_portal_window
            ):
                self._orb_prev_frame = []
                self._latest_orbs_xy = []
                self._orb_pending_confirm = False
                return [], None

            st_pair = parse_stage(self.state.stage)
            # Guard against end-of-Carousel fade frames where TFT.log emits planning 1-2s before home HUD returns (Stage 1-2 hides shop legitimately)
            if shop_hud_visible is False and st_pair != (1, 2):
                self._orb_prev_frame = []
                self._latest_orbs_xy = []
                self._orb_pending_confirm = False
                return [], None

            orb_rect = win.get("orb_scan_rect") or win["board_scan_rect"]
            orb_bgr = orb_crop_bgr if orb_crop_bgr is not None else grab_region_bgr(orb_rect, reject_black=True)
            if orb_bgr is None or getattr(orb_bgr, "size", 0) == 0:
                return [], None

            sc = float(win.get("scale") or 1.0)
            # Fast combat check: abort orb scan immediately if live enemy red HP bars are visible outside PvE planning!
            if not self._is_pve_planning_idle_monsters():
                if len(BoardVisionScanner.detect_red_hp_bars(orb_bgr, orb_rect[0], orb_rect[1], sc)) >= 1:
                    self._orb_prev_frame = []
                    self._latest_orbs_xy = []
                    self._orb_pending_confirm = False
                    return [], None

            tbars = BoardVisionScanner.detect_tactician_bars(orb_bgr, orb_rect[0], orb_rect[1], sc)
            tac_xy = (int(tbars[0][0]), int(round(tbars[0][1] + 58.0 * sc))) if tbars else None
            if tac_xy is not None:
                self._latest_tactician_xy = tac_xy
                self._latest_tactician_ts = now
            elif self._latest_tactician_ts > 0.0 and (now - self._latest_tactician_ts) >= 1.5:
                self._latest_tactician_xy = None
            tac_fallback = (
                self._latest_tactician_xy
                if (self._latest_tactician_xy is not None and (now - self._latest_tactician_ts) < 1.5)
                else None
            )

            g_bars = BoardVisionScanner.detect_green_hp_bars(orb_bgr, orb_rect[0], orb_rect[1], sc)
            self._latest_unit_bars = list(g_bars)
            try:
                raw_orbs = BoardVisionScanner.detect_loot_orbs(
                    orb_bgr,
                    orb_rect[0],
                    orb_rect[1],
                    sc,
                    exclude_bars=g_bars,
                    arena_cx=win.get("cx"),
                    arena_top=win.get("top"),
                    tactician_bars=tbars,
                    tactician_xy_fallback=tac_fallback,
                )
            except TypeError:
                raw_orbs = BoardVisionScanner.detect_loot_orbs(
                    orb_bgr,
                    orb_rect[0],
                    orb_rect[1],
                    sc,
                    exclude_bars=g_bars,
                    arena_cx=win.get("cx"),
                    arena_top=win.get("top"),
                    tactician_bars=tbars,
                )

            cand_orbs: List[Tuple[int, int, str]] = []
            for ox, oy, otier in raw_orbs:
                bkey = (int(ox) // 48, int(oy) // 48)
                if now < self._orb_suppress_until.get(bkey, 0.0):
                    continue
                if any(abs(int(ox) - bx) <= 55 and abs(int(oy) - by) <= 55 for bx, by in self._orb_blacklist):
                    continue
                cand_orbs.append((int(ox), int(oy), str(otier or "blue")))

            # 2-Frame Temporal Confirmation: (ox, oy, tier, first_ts, last_ts, hits)
            match_r = 18.0 * sc
            prev_valid: List[Tuple[int, int, str, float, float, int]] = []
            for ent in self._orb_prev_frame:
                if isinstance(ent, tuple) and len(ent) == 6 and (now - float(ent[4])) <= 2.0:
                    prev_valid.append(ent)

            used_prev: set[int] = set()
            next_prev: List[Tuple[int, int, str, float, float, int]] = []
            confirmed: List[Tuple[int, int, str]] = []
            has_pending = False

            for ox, oy, otier in cand_orbs:
                best_idx = -1
                best_d = match_r + 1.0
                for idx_p, (px, py, ptier, _fts, _lts, _hits) in enumerate(prev_valid):
                    if idx_p in used_prev or ptier != otier:
                        continue
                    d_p = math.hypot(ox - px, oy - py)
                    if d_p <= match_r and d_p < best_d:
                        best_d = d_p
                        best_idx = idx_p
                if best_idx >= 0:
                    used_prev.add(best_idx)
                    _px, _py, ptier, first_ts, last_ts, hits = prev_valid[best_idx]
                    if (now - last_ts) >= 0.16:
                        hits += 1
                        last_ts = now
                    next_prev.append((ox, oy, ptier, first_ts, last_ts, hits))
                    if hits >= 2:
                        confirmed.append((ox, oy, otier))
                    else:
                        has_pending = True
                else:
                    next_prev.append((ox, oy, otier, now, now, 1))
                    has_pending = True

            for idx_p, ent in enumerate(prev_valid):
                if idx_p not in used_prev:
                    age_p = now - float(ent[4])
                    if age_p <= 2.0 and (int(ent[5]) >= 2 or age_p < 0.16):
                        next_prev.append(ent)

            self._orb_prev_frame = next_prev

            ordered = BoardVisionScanner.order_orbs_nearest_neighbor(
                confirmed,
                start_xy=tac_xy or tac_fallback or self._last_orb_target_xy,
                max_orbs=6,
            )
            self._latest_orbs_xy = list(ordered)
            self._orb_pending_confirm = bool(has_pending and not ordered)
            return ordered, tac_xy

    def _refresh_items_after_orb_pickup(self, win: Dict[str, Any], trigger_full_scan: bool = True) -> None:
        """Immediately refresh 10-slot item bench (<1.5ms) so new/shifted items plan accurately without stale slots."""
        if trigger_full_scan:
            self._force_item_scan = True
        i_slots = win.get("item_slots") or []
        if not i_slots:
            return
        x0 = min(r[0] for r in i_slots)
        y0 = min(r[1] for r in i_slots)
        x1 = max(r[0] + r[2] for r in i_slots)
        y1 = max(r[1] + r[3] for r in i_slots)
        cap_ts = time.time()
        col_bgr = grab_region_bgr([x0, y0, max(1, x1 - x0), max(1, y1 - y0)], reject_black=True)
        if col_bgr is not None and getattr(col_bgr, "size", 0) > 0:
            items_now = self.item_scanner.scan_slots(col_bgr, x0, y0, i_slots)
            self.state.update_hud(item_bench=items_now, capture_ts=cap_ts)

    def _plan_with_context(self, eff_win: Dict[str, Any], phase: str) -> Tuple[List[AgentAction], int]:
        self._sync_swap_round_memory()
        targets_snap, comp_snap = self._get_targets_snapshot()
        eff_max_board = self._compute_eff_max_board()
        now = time.time()
        gold_known = (self.current_gold is not None) and ((now - self._last_gold_ok_ts) < 20.0)
        with self._modal_lock:
            aug_titles_snap = list(self._latest_aug_titles)
            aug_scan = dict(self._latest_aug_scan) if self._latest_aug_scan else {}
            armory_items_snap = list(self._latest_armory_items)
            anvil_ts_snap = self._anvil_opened_ts
            anvil_until_snap = self._anvil_opened_until
        # Cap anvil_opening_wait to 2.5s from _anvil_opened_ts (decoupled from the 15s scan-sensitivity window!)
        anvil_wait = bool(
            anvil_ts_snap > 0.0
            and (now - anvil_ts_snap) < 2.5
            and now < anvil_until_snap
            and not armory_items_snap
        )
        rerolled_slots = self._sync_augment_round_safe()
        swap_cd_pairs = (
            self.agent_executor.get_active_swap_cooldowns()
            if callable(getattr(self.agent_executor, "get_active_swap_cooldowns", None))
            else self.agent_executor.get_swap_cooldown_pairs()
        )
        swap_cd_champs = getattr(self.agent_executor, "get_swap_cooldown_champs", lambda: set())()
        with self._orb_lock:
            orbs_snap = list(self._latest_orbs_xy)
            orb_blacklist_snap = list(self._orb_blacklist)
            tac_xy_snap = (
                self._latest_tactician_xy
                if (
                    self._latest_tactician_xy is not None
                    and (self._latest_tactician_ts <= 0.0 or (now - self._latest_tactician_ts) < 1.5)
                )
                else None
            )
            unit_bars_snap = list(self._latest_unit_bars)
            orb_fail_counts_snap = dict(self._orb_fail_counts)
        item_plan_snap = self._get_active_item_plan_snapshot(comp_snap)
        if phase == "carousel":
            with self._step_guide_lock:
                step_guide_snap = self._latest_step_guide
        else:
            step_guide_snap = self._refresh_step_guide(comp_snap=comp_snap, targets_snap=targets_snap)
        item_cd_locs_fn = getattr(self.agent_executor, "get_item_cooldown_locs", None)
        item_cd_locs = item_cd_locs_fn() if callable(item_cd_locs_fn) else set()
        shop_cd_slots: Any = set()
        if hasattr(self.agent_executor, "get_shop_cooldown_slots"):
            shop_cd_fn = getattr(self.agent_executor, "get_shop_cooldown_slots", None)
            if callable(shop_cd_fn):
                try:
                    raw_shop_cd = shop_cd_fn()
                    shop_cd_slots = raw_shop_cd if raw_shop_cd is not None else set()
                except TypeError:
                    shop_cd_slots = set()
        aug_cards = list(aug_scan.get("cards") or [])[:3] or None
        aug_tiers: Optional[List[str]] = None
        aug_reroll_avail: Optional[List[bool]] = None
        if aug_cards:
            m_tier = str(aug_scan.get("modal_tier") or "")
            aug_tiers = [str(c.get("tier") or m_tier or "") for c in aug_cards]
            aug_reroll_avail = [bool(c.get("reroll_available", True)) for c in aug_cards]
        plan_kwargs: Dict[str, Any] = dict(
            target_comp=comp_snap,
            target_champs=targets_snap,
            phase=phase,
            augment_choices=aug_titles_snap or None,
            armory_items=armory_items_snap or None,
            loot_orbs_xy=orbs_snap or None,
            carousel_ctx=self._latest_carousel_ctx if phase == "carousel" else None,
            llm_plan=self._get_llm_plan_snapshot(),
            enemy_side=self.enemy_carry_side,
            mirror_side=self.mirror_flipped,
            shop_locked=self.agent_executor.shop_locked,
            max_board_override=eff_max_board,
            camera_away=self.agent_executor.camera_away,
            rerolled_aug_slots=rerolled_slots,
            bench_full_hint=self.agent_executor.bench_full_detected,
            gold_known=gold_known,
            orb_blacklist=orb_blacklist_snap,
            swap_cooldown_pairs=swap_cd_pairs,
            last_scout_ts=self.agent_executor.last_scout_ts,
            allow_carousel_fallback=False,
            anvil_opening_wait=anvil_wait,
            overall_win_chance=self._overall_win_chance,
            allow_scout_in_combat=False,
            remover_cooldown_locs=self.agent_executor.get_remover_cooldown_locs(),
            round_timer_s=self._round_timer_s,
            live_players=self.live_pool.get_players_snapshot(),
            aug_reroll_available=aug_reroll_avail,
            aug_tiers=aug_tiers,
            aug_card_geoms=aug_cards,
        )
        _free_per_rnd, free_rolls_rem, compat_free_used_stage = self._compute_free_rolls_remaining()
        eco_floor_cfg = max(0, min(100, int(getattr(self.cfg, "eco_threshold", 50))))
        uninsp_bench_fn = getattr(self.agent_executor, "get_uninspectable_bench_slots", None)
        uninsp_bench_slots = uninsp_bench_fn() if callable(uninsp_bench_fn) else set()
        opt_plan_kwargs: Dict[str, Any] = dict(
            play_style_override=self.play_style_override,
            pandora_items_override=self._pandora_items_detected,
            tactician_xy=tac_xy_snap,
            unit_bars_xy=unit_bars_snap,
            orb_fail_counts=orb_fail_counts_snap,
            comp_item_plan=item_plan_snap,
            step_guide=step_guide_snap,
            item_cooldown_locs=item_cd_locs,
            shop_cooldown_slots=shop_cd_slots,
            uninspectable_bench_slots=uninsp_bench_slots,
            swap_cooldown_champs=swap_cd_champs,
            swap_cooldowns=swap_cd_pairs,
            round_swaps_done=self._round_swaps_done,
            free_roll_used_stage=compat_free_used_stage,
            free_rolls_remaining=free_rolls_rem,
            round_mirrors_done=self._round_mirrors_done,
            allow_pivot=(bool(self.flex_enabled) and self._pivots_used < 2),
            eco_threshold=eco_floor_cfg,
            auto_roll_eco=bool(self.auto_roll),
        )
        planned = _call_compat(
            self.fsm_planner.plan,
            (self.state, eff_win),
            plan_kwargs,
            opt_plan_kwargs,
        )
        planned = self._apply_eco_roll_policy_mode_a(
            planned,
            eff_win=eff_win,
            phase=phase,
            eff_max_board=eff_max_board,
            gold_known=gold_known,
            comp_snap=comp_snap,
            targets_snap=targets_snap,
            step_guide_snap=step_guide_snap,
            aug_titles_snap=aug_titles_snap,
            armory_items_snap=armory_items_snap,
            anvil_wait=anvil_wait,
        )
        return planned, eff_max_board

    def _apply_eco_roll_policy_mode_a(
        self,
        planned: List[AgentAction],
        *,
        eff_win: Dict[str, Any],
        phase: str,
        eff_max_board: int,
        gold_known: bool,
        comp_snap: Optional[MetaComp],
        targets_snap: List[str],
        step_guide_snap: Optional[Any],
        aug_titles_snap: List[str],
        armory_items_snap: List[Dict[str, Any]],
        anvil_wait: bool,
    ) -> List[AgentAction]:
        """Honor custom `cfg.eco_threshold` (!=50) and `F4` (`self.auto_roll`) cleanly in Mode A without breaking Slow-Roll discipline."""
        eco_floor = max(0, min(100, int(getattr(self.cfg, "eco_threshold", 50))))
        auto_roll_on = bool(self.auto_roll)
        if eco_floor == 50 and not auto_roll_on:
            return planned
        if not gold_known or phase not in ("planning", "combat"):
            return planned
        if (
            self.agent_executor.shop_locked
            or self.agent_executor.camera_away
            or aug_titles_snap
            or armory_items_snap
            or anvil_wait
            or bool(getattr(self.event_stream, "augment_modal_open", False))
        ):
            return planned
        exclusive_types = (
            ActionType.PICK_AUGMENT,
            ActionType.REROLL_AUGMENT,
            ActionType.PICK_ARMORY,
            ActionType.RETURN_HOME_BOARD,
            ActionType.CAROUSEL_MOVE,
            ActionType.LOCK_SHOP,
        )
        if any(a.action_type in exclusive_types for a in planned):
            return planned

        st_dict = self.state.to_dict()
        gold = int(st_dict.get("gold") or 0)
        hp = int(st_dict.get("hp") or 100)
        level = max(1, int(st_dict.get("level") or 1))
        bench = st_dict.get("bench") or {}

        # 1) Higher custom ECO floor (>50): suppress non-emergency paid rolls that dip below eco_floor
        if eco_floor > 50 and hp > 30:
            filtered: List[AgentAction] = []
            for act in planned:
                if (
                    act.action_type == ActionType.ROLL_SHOP
                    and not bool(act.params.get("free_roll"))
                    and int(getattr(act, "priority", 0)) < 80
                    and (gold - 2) < eco_floor
                ):
                    continue
                filtered.append(act)
            planned = filtered

        # 2) Lower custom ECO floor (<50) OR explicit F4 Auto Eco-Roll: emit grounded eco ROLL_SHOP when eligible
        if any(a.action_type in (ActionType.ROLL_SHOP, ActionType.BUY_SHOP) for a in planned):
            return planned
        shop_norm = {normalize_champ_key(s) for s in (st_dict.get("shop") or []) if s}
        target_norm = {normalize_champ_key(t) for t in targets_snap if t}
        if shop_norm and (shop_norm & target_norm):
            return planned
        min_roll_gold = max(2, eco_floor + 2)
        if gold < min_roll_gold:
            return planned
        if phase == "planning" and self._round_timer_s is not None and self._round_timer_s <= 3:
            return planned
        is_bench_full = (
            len(bench) >= (8 if phase == "combat" else 9)
            or (self.agent_executor.bench_full_detected and len(bench) >= 1)
        )
        if is_bench_full:
            return planned
        directives = self._build_augment_directives(st_dict)
        if phase == "combat" and directives.bench_mode == "clear":
            return planned
        hold_gold = int(
            (
                step_guide_snap.get("hold_gold_target", 0)
                if isinstance(step_guide_snap, dict)
                else getattr(step_guide_snap, "hold_gold_target", 0)
            )
            or 0
        )
        if hold_gold >= 85 and hp >= 40 and (gold - 2) < hold_gold:
            return planned

        should_emit = False
        roll_label = f"Đổi Shop ECO [D] ({gold}g)"
        roll_reason = ""
        if auto_roll_on:
            should_emit = True
            roll_label = f"Đổi Shop ECO [D] ({gold}g > {eco_floor}g)"
            roll_reason = f"F4 Tự Roll ECO (giữ sàn {eco_floor}v)"
        elif (
            eco_floor < 50
            and gold < 52
            and getattr(directives, "interest_cap", 50) <= 50
            and getattr(directives, "free_roll_gold_cap", 0) < 80
        ):
            play_style = str(getattr(comp_snap, "play_style", "") or "Fast 8")
            if callable(infer_play_style):
                try:
                    play_style, _stars = _call_compat(
                        infer_play_style,
                        (list(targets_snap), comp_snap, self.db),
                        {"override": self.play_style_override},
                        {"hero_augment_champ": normalize_champ_key(directives.hero_augment_champ) if directives.hero_augment_champ else ""},
                    )
                except Exception:
                    pass
            ps_low = play_style.lower()
            slow_roll_lvl = next(
                (tl for tl in (5, 6, 7) if f"lvl {tl}" in ps_low or f"lv{tl}" in ps_low or f"lv {tl}" in ps_low),
                0,
            )
            stabilized = False
            if callable(is_board_stabilized):
                try:
                    stabilized = bool(
                        _call_compat(
                            is_board_stabilized,
                            (st_dict, list(targets_snap), self.db),
                            {"target_comp": comp_snap, "play_style": play_style},
                            {"step_guide": step_guide_snap},
                        )
                    )
                except Exception:
                    stabilized = False
            if (slow_roll_lvl in (5, 6, 7) and level >= slow_roll_lvl and not stabilized) or (
                slow_roll_lvl == 0
                and level >= 8
                and ("9" not in ps_low or level >= 9)
                and not (stabilized and level < 9 and hp > 32)
            ):
                should_emit = True
                roll_label = f"Đổi Shop ECO [D] ({gold}g ≥ {eco_floor}g)"
                roll_reason = f"Slow Roll theo Ngưỡng ECO tùy chỉnh ({eco_floor}v)"

        if not should_emit:
            return planned

        roll_params: Dict[str, Any] = {"gold": gold, "eco_floor": eco_floor, "auto_roll_eco": auto_roll_on}
        if bool(getattr(directives, "prismatic_ticket", False)):
            roll_params["prismatic_ticket"] = True
        roll_act = AgentAction(
            action_type=ActionType.ROLL_SHOP,
            params=roll_params,
            priority=48,
            label=roll_label,
            reason=roll_reason,
        )
        if ActionInvariantValidator is not None:
            ok_v, _why = ActionInvariantValidator.validate(roll_act, phase, st_dict, eff_max_board)
            if not ok_v:
                return planned
        try:
            self.som_grounder.attach_coordinates(eff_win, roll_act)
        except Exception:
            if eff_win.get("roll_btn_pt"):
                roll_act.dst_xy = (int(eff_win["roll_btn_pt"][0]), int(eff_win["roll_btn_pt"][1]))
        out = sorted(list(planned) + [roll_act], key=lambda a: a.priority, reverse=True)
        return out[:8]
    def _get_active_shop_and_gold_rects(self, win: Dict[str, Any]) -> Tuple[List[int], List[List[int]], List[int]]:
        if self.cfg.auto_roi_standalone:
            return win["shop_rect"], win["shop_slots"], win["gold_rect"]
        sr = list(self.cfg.vung_cua_hang)
        sw = sr[2] / 5.0
        slots = [[int(sr[0] + i * sw), sr[1], max(1, int(sw)), sr[3]] for i in range(5)]
        return sr, slots, list(self.cfg.vung_vang)

    @staticmethod
    def _make_hud_roi_thumb(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Convert a HUD ROI into native-resolution grayscale uint8 (<0.02ms; preserves single-digit glyph flips)."""
        if img is None or img.size == 0:
            return None
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.ndim == 3 and img.shape[2] == 4:
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.ndim == 3:
            gray = img[:, :, 0].copy()
        else:
            gray = img.copy()
        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)
        return gray

    def _invalidate_hud_roi_thumb(self, *keys: str) -> None:
        """Evict one or more cached HUD ROI thumbnails so the next poll runs fresh OCR."""
        with self._hud_thumb_lock:
            for k in keys:
                self._hud_roi_thumbs.pop(k, None)

    def _has_pending_hud_confirm(self, roi_key: str) -> bool:
        """Return True if TFTGameStateTracker has an unconfirmed multi-frame spike/drop pending for roi_key."""
        st = getattr(self, "state", None)
        if st is None:
            return False
        if roi_key == "gold":
            return bool(
                getattr(st, "_pending_gold_spike", None) is not None
                or getattr(st, "_pending_gold_drop", None) is not None
            )
        if roi_key == "level":
            return bool(getattr(st, "_pending_level", None) is not None)
        if roi_key == "xp":
            return bool(getattr(st, "_pending_xp_drop", None) is not None)
        if roi_key in ("stage", "stage_wide"):
            return bool(
                getattr(st, "_pending_stage", None) is not None
                or getattr(st, "_pending_stage_down", None) is not None
            )
        return False

    def _hud_roi_changed(
        self,
        roi_key: str,
        bgr: Optional[np.ndarray],
        *,
        force: bool = False,
        force_ocr: bool = False,
        max_age_s: float = 3.0,
    ) -> bool:
        """Return True if native-grayscale HUD ROI changed (MAD >= 1.2 or >= 8px diff >= 35), expired TTL, or bypassed."""
        if bgr is None or bgr.size == 0:
            return False
        gray = self._make_hud_roi_thumb(bgr)
        if gray is None:
            return False
        now = time.monotonic()
        bypass = bool(force or force_ocr or self._has_pending_hud_confirm(roi_key))
        with self._hud_thumb_lock:
            if bypass:
                self._hud_roi_thumbs[roi_key] = (gray, now)
                return True
            prev = self._hud_roi_thumbs.get(roi_key)
            if prev is None:
                self._hud_roi_thumbs[roi_key] = (gray, now)
                return True
            if isinstance(prev, tuple) and len(prev) == 2:
                prev_gray, prev_ts = prev
            else:
                prev_gray, prev_ts = prev, 0.0
            if (now - float(prev_ts)) >= float(max_age_s) or prev_gray.shape != gray.shape:
                self._hud_roi_thumbs[roi_key] = (gray, now)
                return True
            diff = cv2.absdiff(gray, prev_gray)
            mad = float(diff.mean())
            changed_px = int(np.count_nonzero(diff >= 35))
            if mad >= 1.2 or changed_px >= 8:
                self._hud_roi_thumbs[roi_key] = (gray, now)
                return True
            return False

    def _clear_post_roll_shop_bgr(self) -> None:
        """Clear any buffered post-roll shop frame on agent_executor safely."""
        clear_fn = getattr(self.agent_executor, "clear_post_roll_shop_bgr", None)
        if callable(clear_fn):
            clear_fn()
            return
        if hasattr(self.agent_executor, "last_post_roll_shop_bgr"):
            self.agent_executor.last_post_roll_shop_bgr = None
        if hasattr(self.agent_executor, "last_post_roll_ts"):
            self.agent_executor.last_post_roll_ts = 0.0

    def _consume_post_roll_shop_bgr(self, max_age_s: float = 0.25) -> Tuple[Optional[np.ndarray], float]:
        """Atomically consume a fresh post-roll shop frame from agent_executor if <= max_age_s old."""
        consume_fn = getattr(self.agent_executor, "consume_post_roll_shop_bgr", None)
        if callable(consume_fn):
            peek_ts = float(getattr(self.agent_executor, "last_post_roll_ts", 0.0) or 0.0)
            res = consume_fn(max_age_s=max_age_s)
            if isinstance(res, tuple):
                bgr = res[0] if len(res) >= 1 else None
                ts_val = float(res[1]) if (len(res) >= 2 and res[1] is not None) else peek_ts
                return bgr, ts_val
            return res, peek_ts
        post_roll_bgr = getattr(self.agent_executor, "last_post_roll_shop_bgr", None)
        if post_roll_bgr is not None:
            post_roll_ts = float(getattr(self.agent_executor, "last_post_roll_ts", 0.0) or 0.0)
            self.agent_executor.last_post_roll_shop_bgr = None
            if hasattr(self.agent_executor, "last_post_roll_ts"):
                self.agent_executor.last_post_roll_ts = 0.0
            if (time.time() - post_roll_ts) <= float(max_age_s):
                return post_roll_bgr, post_roll_ts
        return None, 0.0

    def _scan_shop_now(
        self,
        win: Dict[str, Any],
        force_fresh: bool = False,
        *,
        shop_bgr: Optional[np.ndarray] = None,
        target_keys: Optional[List[str]] = None,
        reuse_post_roll: bool = False,
    ) -> Tuple[Optional[np.ndarray], List[Optional[Tuple[str, float]]], bool]:
        """Scan 5 shop slots cleanly, optionally reusing Mode A's fresh post-roll capture (<=0.25s) in auto-ROI mode."""
        if force_fresh:
            self._clear_post_roll_shop_bgr()
            if hasattr(self.shop_scanner, "clear_shop_cache"):
                try:
                    self.shop_scanner.clear_shop_cache()
                except Exception:
                    pass
        elif (
            shop_bgr is None
            and reuse_post_roll
            and getattr(self.cfg, "auto_roi_standalone", True)
        ):
            post_roll_bgr, _ = self._consume_post_roll_shop_bgr(max_age_s=0.25)
            if post_roll_bgr is not None:
                shop_bgr = post_roll_bgr

        if shop_bgr is None:
            shop_rect, _slots, _grect = self._get_active_shop_and_gold_rects(win)
            shop_bgr = grab_region_bgr(shop_rect, reject_black=True)

        if shop_bgr is None or shop_bgr.size == 0:
            return None, [None] * 5, False

        sell_banner_active = bool(ShopTemplateScanner.is_sell_banner(shop_bgr))
        if sell_banner_active:
            return shop_bgr, [None] * 5, True

        hits = self.shop_scanner.scan_shop(
            shop_bgr,
            target_keys=target_keys,
            threshold=self.cfg.match_threshold,
            use_nameplate_ocr=True,
        )
        return shop_bgr, hits, False

    def _refresh_hud_fast(self, win: Dict[str, Any], force_ocr: bool = False) -> Dict[str, Any]:
        """Batch-capture bottom HUD ROIs in 1 MSS call and skip ONNX OCR on unchanged ROIs via thumbnail pixel-diff."""
        shop_rect, _shop_slots, manual_gold_rect = self._get_active_shop_and_gold_rects(win)
        use_wide_gold = bool(self.cfg.auto_roi_standalone and win.get("gold_wide_rect"))
        eff_gold_rect = win["gold_wide_rect"] if use_wide_gold else manual_gold_rect

        named_specs: List[Tuple[str, Any]] = [
            ("gold", eff_gold_rect),
            ("level", win.get("level_rect")),
            ("xp", win.get("xp_rect")),
            ("shop", shop_rect),
            ("xp_btn", win.get("xp_btn_rect")),
            ("roll_btn", win.get("roll_btn_rect")),
            ("shop_lock", win.get("shop_lock_rect")),
        ]
        valid_pairs: List[Tuple[str, List[int]]] = [
            (name, [int(r[0]), int(r[1]), int(r[2]), int(r[3])])
            for name, r in named_specs
            if r is not None and len(r) == 4 and int(r[2]) > 0 and int(r[3]) > 0
        ]
        valid_rects = [r for _, r in valid_pairs]

        batch_fn = grab_subregions_bgr
        if batch_fn is None:
            try:
                from ..vision import capture as _cap_mod
                batch_fn = getattr(_cap_mod, "grab_subregions_bgr", None)
            except Exception:
                batch_fn = None

        crops_list: Optional[List[Optional[np.ndarray]]] = None
        if valid_rects and callable(batch_fn):
            try:
                res_batch = batch_fn(valid_rects, reject_black=True)
                if isinstance(res_batch, (list, tuple)) and len(res_batch) == len(valid_rects):
                    crops_list = list(res_batch)
            except Exception:
                crops_list = None
        if crops_list is None:
            crops_list = [grab_region_bgr(r, reject_black=True) for r in valid_rects]

        crops: Dict[str, Optional[np.ndarray]] = {
            name: crop for (name, _), crop in zip(valid_pairs, crops_list)
        }
        cap_now = time.time()

        ran_gold_ocr = False
        gold_img = crops.get("gold")
        if gold_img is not None and gold_img.size > 0:
            gold_pending = bool(
                getattr(self.state, "_pending_gold_spike", None) is not None
                or getattr(self.state, "_pending_gold_drop", None) is not None
            )
            if self._hud_roi_changed("gold", gold_img, force=(force_ocr or gold_pending)):
                ran_gold_ocr = True
                gold = (
                    self.ocr.read_gold_with_coin_anchor(gold_img)
                    if use_wide_gold
                    else self.ocr.read_gold(gold_img)
                )
                if gold is not None:
                    self.current_gold = gold
                    self._last_gold_ok_ts = cap_now
                    self.state.update_hud(gold=gold, capture_ts=cap_now)
                else:
                    self._invalidate_hud_roi_thumb("gold")
            elif self.current_gold is not None and self._last_gold_ok_ts > 0.0:
                self._last_gold_ok_ts = cap_now

        ran_lvl_ocr = False
        lvl: Optional[int] = None
        lvl_img = crops.get("level")
        if lvl_img is not None and lvl_img.size > 0:
            lvl_pending = bool(getattr(self.state, "_pending_level", None) is not None)
            if self._hud_roi_changed("level", lvl_img, force=(force_ocr or lvl_pending)):
                ran_lvl_ocr = True
                lvl = self.ocr.read_level(lvl_img)
                if lvl is None:
                    self._invalidate_hud_roi_thumb("level")

        ran_xp_ocr = False
        cxp_ab: Optional[int] = None
        mxp_ab: Optional[int] = None
        xp_img = crops.get("xp")
        if xp_img is not None and xp_img.size > 0:
            xp_pending = bool(getattr(self.state, "_pending_xp_drop", None) is not None)
            if self._hud_roi_changed("xp", xp_img, force=(force_ocr or xp_pending)):
                ran_xp_ocr = True
                cxp_ab, mxp_ab = self.ocr.read_xp(xp_img)
                if cxp_ab is None or mxp_ab is None:
                    self._invalidate_hud_roi_thumb("xp")

        if mxp_ab in MAX_XP_TO_LEVEL:
            xp_lvl = MAX_XP_TO_LEVEL[mxp_ab]
            if lvl is None or (lvl == 1 and xp_lvl >= 2) or xp_lvl > lvl:
                lvl = xp_lvl
        if lvl is not None or cxp_ab is not None or mxp_ab is not None:
            self.state.update_hud(level=lvl, cur_xp=cxp_ab, max_xp=mxp_ab, capture_ts=cap_now)
            self.current_level = self.state.level

        xp_btn_img = crops.get("xp_btn")
        roll_btn_img = crops.get("roll_btn")
        shop_hud_visible = True
        if win.get("xp_btn_rect") and win.get("roll_btn_rect"):
            shop_hud_visible = ShopTemplateScanner.is_shop_hud_visible(xp_btn_img, roll_btn_img)

        shop_locked: Optional[bool] = None
        lock_img = crops.get("shop_lock")
        if lock_img is not None:
            shop_locked = ShopTemplateScanner.is_shop_locked(lock_img)
            self.agent_executor.shop_locked = shop_locked

        return {
            "capture_ts": cap_now,
            "gold": self.current_gold,
            "level": self.current_level,
            "shop_bgr": crops.get("shop"),
            "shop_hud_visible": shop_hud_visible,
            "shop_locked": shop_locked,
            "ocr_ran": {
                "gold": ran_gold_ocr,
                "level": ran_lvl_ocr,
                "xp": ran_xp_ocr,
            },
        }

    def _get_active_board_hexes(self, win: Dict[str, Any]) -> Dict[Tuple[int, int], Tuple[int, int]]:
        if self.cfg.auto_roi_standalone:
            return win["board_hexes"]
        return self.roi.compute_board_hexes(
            win["left"],
            win["top"],
            win["width"],
            win["height"],
            manual_cfg=(self.cfg.start_x, self.cfg.start_y, self.cfg.hex_w, self.cfg.hex_h),
        )

    def _emit_status(self) -> None:
        payload = {
            "gold": self.current_gold,
            "level": self.current_level,
            "eco": self.cfg.eco_threshold,
            "safe_mode": self.safe_mode,
            "dnd_mode": self.dnd_mode,
            "shadow_hud": self.shadow_hud_enabled,
            "agent_auto": self.agent_autoplay_enabled,
            "auto": self.auto_running,
            "xa": self.xa_running,
            "roll": self.auto_roll,
            "orb": self.orb_pickup_enabled,
            "flex": self.flex_enabled,
            "qwen": self.llm_advisor.enabled,
            "play_style_override": self.play_style_override,
            "lmb_held": is_left_mouse_held(),
        }
        now_st = time.time()
        with self._status_emit_lock:
            if (
                self._last_emitted_status == payload
                and (now_st - self._last_status_emit_ts) < 1.0
            ):
                return
            self._last_emitted_status = dict(payload)
            self._last_status_emit_ts = now_st
        self.status_signal.emit(payload)

    # ---- Lifecycle ----
    def start(self) -> None:
        with self._toggle_lock:
            if self._started:
                return
            self._started = True
            self._stop_event.clear()
            threads = [
                threading.Thread(target=self._auto_buy_loop, name="AutoBuyLoop", daemon=True),
                threading.Thread(target=self._live_tracker_loop, name="LivePoolLoop", daemon=True),
                threading.Thread(target=self._riot_gameflow_loop, name="RiotGameflowLoop", daemon=True),
            ]
            self._worker_threads = list(threads)
        self.register_hotkeys()
        for t in threads:
            t.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._toggle_lock:
            self.auto_running = False
            self.xa_running = False
            self._auto_started_by_xa = False
            self.auto_roll = False
            self.orb_pickup_enabled = False
            self.agent_autoplay_enabled = False
            self.cfg.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            getattr(self.controller, "request_abort", lambda: None)()
            threads = list(self._worker_threads)
            self._worker_threads.clear()
            self._started = False
        self.unregister_hotkeys()
        self.llm_advisor.shutdown()
        cur_thread = threading.current_thread()
        for t in threads:
            if t is not cur_thread and t.is_alive():
                try:
                    t.join(timeout=1.5)
                except Exception:
                    pass

    # ---- Worker Thread 1: Auto Buy / Roll / Xả Vàng / Orb Pickup / 8Hz Carousel ----
    def _auto_buy_loop(self) -> None:
        xa_fail_streak = 0
        last_roll_ts = 0.0
        last_mode_a_roll_ts = 0.0
        last_orb_ts = 0.0
        last_agent_step_ts = 0.0
        last_carousel_step_ts = 0.0
        last_carousel_status_ts = 0.0
        last_hud_ocr_ts = 0.0
        cached_hud_snap: Optional[Dict[str, Any]] = None
        cached_hud_ts = 0.0
        force_shop_rescan = False
        was_tft_fg = False

        try:
            while not self._stop_event.is_set():
                loop_sleep_s = 0.04
                # Keep user cursor/keyboard idle tracker continuously updated
                self.controller.poll_user_mouse_activity()

                if self.safe_mode or (not self.auto_running and not self.orb_pickup_enabled):
                    was_tft_fg = False
                    if self._stop_event.wait(0.18 if self.dnd_mode else 0.12):
                        break
                    continue

                bot_drag_recent = bool(
                    self.controller.is_bot_dragging
                    or (time.time() - float(getattr(self.controller, "last_bot_drag_end_ts", 0.0) or 0.0)) < 1.0
                )
                if (
                    is_any_mouse_button_held() and not getattr(self.controller, "is_bot_input_active", False)
                ) or (self.event_stream.cursor_dragging and not bot_drag_recent):
                    self._emit_status()
                    if self._stop_event.wait(0.08):
                        break
                    continue

                try:
                    win = self.roi.find_tft_window()
                    is_tft_fg = bool(win.get("found") and self.roi.is_tft_foreground())
                    if not is_tft_fg:
                        was_tft_fg = False
                        if self._stop_event.wait(0.35 if self.dnd_mode else 0.22):
                            break
                        continue

                    now_fg = time.time()
                    if not was_tft_fg:
                        was_tft_fg = True
                        self._tft_regained_fg_ts = now_fg
                        if self._stop_event.wait(0.15):
                            break
                        continue

                    # Focus-regain grace window (1.5s in DND, 0.8s normal) so Alt-Tab back to TFT never insta-clicks
                    fg_grace = 1.5 if self.dnd_mode else 0.8
                    if (now_fg - self._tft_regained_fg_ts) < fg_grace:
                        if self._stop_event.wait(0.10):
                            break
                        continue

                    eff_win = self._make_effective_window(win)
                    shop_rect, shop_slots, gold_rect = self._get_active_shop_and_gold_rects(win)

                    # Compute active phase BEFORE HUD OCR & step-interval gating (enables decoupled 8Hz Carousel!)
                    self._process_log_events()
                    cur_phase = self._compute_active_phase()
                    if cur_phase != "carousel" and self._carousel_active_start_ts > 0.0:
                        self._reset_carousel_runtime()

                    # Pause planning board/shop actions during ~1.6s return fly-back after Carousel departure
                    _ret_attr = getattr(self.event_stream, "is_carousel_returning", False)
                    is_carousel_returning = bool(_ret_attr() if callable(_ret_attr) else _ret_attr)
                    if cur_phase != "carousel" and is_carousel_returning:
                        if self._stop_event.wait(0.08):
                            break
                        continue

                    # ===================================================================
                    # DECOUPLED 12.5 Hz CAROUSEL FAST LOOP (skips Gold/Level OCR & roll_delay_ms!)
                    # ===================================================================
                    if cur_phase == "carousel":
                        loop_sleep_s = 0.015
                        if (
                            self.auto_running
                            and self.agent_autoplay_enabled
                            and not self.xa_running
                            and not self._manual_scout_active
                            and not self.safe_mode
                            and not bool(getattr(self.controller, "abort_requested", False))
                        ):
                            now = time.time()
                            carousel_step_s = 0.080
                            if (now - last_carousel_step_ts) >= carousel_step_s:
                                last_carousel_step_ts = now
                                _targets_s, comp_snap = self._get_targets_snapshot()
                                c_rect = eff_win.get("carousel_arena_rect") or win.get("carousel_arena_rect")
                                if c_rect and len(c_rect) == 4:
                                    arena_origin = (int(c_rect[0]), int(c_rect[1]))
                                    win_bgr_c = grab_region_bgr(c_rect, reject_black=True)
                                else:
                                    arena_origin = (int(win["left"]), int(win["top"]))
                                    win_bgr_c = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                                self._latest_carousel_ctx = self._scan_carousel_context(
                                    win_bgr_c, eff_win, comp_snap, arena_origin=arena_origin
                                )
                                planned, eff_max_board = self._plan_with_context(eff_win, "carousel")
                                self._latest_agent_plan = planned
                                if self.shadow_hud_enabled:
                                    self.shadow_plan_signal.emit({
                                        "window": eff_win,
                                        "actions": planned,
                                        "phase": "carousel",
                                        "safe_mode": self.safe_mode,
                                        "foreground": True,
                                    })

                                clicked_this_tick = False
                                if planned:
                                    chosen = planned[0]
                                    if (
                                        chosen.action_type == ActionType.CAROUSEL_MOVE
                                        and not self.agent_executor.is_in_cooldown(chosen.signature)
                                        and self.auto_running
                                        and self.agent_autoplay_enabled
                                        and not self.safe_mode
                                        and not bool(getattr(self.controller, "abort_requested", False))
                                    ):
                                        c_ctx = self._latest_carousel_ctx or {}
                                        nav_state = str(c_ctx.get("nav_state") or "")
                                        should_click = bool(c_ctx.get("should_click", True))
                                        mode = str(chosen.params.get("mode") or "")
                                        wp = chosen.params.get("waypoint_xy") or chosen.dst_xy
                                        if chosen.params.get("orbit_dir") is not None:
                                            self._carousel_prev_orbit_dir = int(chosen.params["orbit_dir"])
                                        sc_c = max(0.5, float(eff_win.get("scale") or 1.0))
                                        wp_moved = True
                                        if wp is not None and self._carousel_last_wp is not None:
                                            wp_moved = math.hypot(
                                                float(wp[0]) - float(self._carousel_last_wp[0]),
                                                float(wp[1]) - float(self._carousel_last_wp[1]),
                                            ) >= (12.0 * sc_c)
                                        click_min_dt = 0.09 if mode == "grab" else 0.16
                                        gate_ok = (
                                            nav_state != "PICKED_DONE"
                                            and should_click
                                            and wp is not None
                                            and (
                                                mode != self._carousel_last_mode
                                                or wp_moved
                                                or (now - self._carousel_last_click_ts) >= click_min_dt
                                            )
                                        )
                                        if gate_ok:
                                            clicked_this_tick = True
                                            self._action_in_flight = True
                                            try:
                                                res = self.agent_executor.step(
                                                    chosen,
                                                    eff_win,
                                                    phase="carousel",
                                                    max_board_size=eff_max_board,
                                                    log_trajectory=False,
                                                )
                                            finally:
                                                self._action_in_flight = False
                                            if res.status == "executed":
                                                click_now = time.time()
                                                with self._carousel_lock:
                                                    self._carousel_clicked_since_tac = True
                                                    self._carousel_last_click_ts = click_now
                                                    self._carousel_last_wp = (int(wp[0]), int(wp[1]))
                                                    meas_lat_s = max(
                                                        0.06,
                                                        min(
                                                            0.45,
                                                            float(self._carousel_last_scan_s)
                                                            + (float(getattr(res, "latency_ms", 0.0) or 0.0) / 1000.0),
                                                        ),
                                                    )
                                                    self._carousel_est_latency_s = max(
                                                        0.08,
                                                        min(0.35, 0.70 * self._carousel_est_latency_s + 0.30 * meas_lat_s),
                                                    )
                                                    if self.carousel_nav is not None and callable(getattr(self.carousel_nav, "record_click", None)):
                                                        try:
                                                            self.carousel_nav.record_click(click_now, tac_xy=c_ctx.get("tactician_xy"))
                                                        except Exception:
                                                            pass
                                                prev_mode_log = self._carousel_last_mode
                                                self._carousel_last_mode = mode
                                                cur_tgt_k = str(c_ctx.get("target_name") or chosen.params.get("target_name") or "")
                                                changed = (mode != prev_mode_log) or (cur_tgt_k != self._carousel_last_target_key)
                                                if changed or (click_now - self._carousel_last_log_ts) >= 1.0:
                                                    self._carousel_last_log_ts = click_now
                                                    self._carousel_last_target_key = cur_tgt_k
                                                    self.emit_log(f"🎠 [Chợ {res.latency_ms}ms] {chosen.label} — {res.detail}")
                                            elif res.status in ("failed_verify", "cooldown"):
                                                err_now = time.time()
                                                if (err_now - self._carousel_last_log_ts) >= 1.0:
                                                    self._carousel_last_log_ts = err_now
                                                    self.emit_log(f"⚠️ [Chợ] {chosen.label}: {res.detail}")

                                # Pre-hover cursor smoothly (no click!) toward override_wp (probe_wp) just before gate drop (once per Carousel!)
                                if (
                                    not clicked_this_tick
                                    and not self._carousel_prehovered
                                    and not self.safe_mode
                                    and not bool(getattr(self.controller, "abort_requested", False))
                                    and not self.controller.is_user_busy()
                                    and self.controller.can_act()
                                ):
                                    with self._carousel_lock:
                                        nav_snap_ph = dict(self._carousel_last_nav_res) if self._carousel_last_nav_res else {}
                                        c_ctx_ph = dict(self._latest_carousel_ctx) if self._latest_carousel_ctx else {}
                                    ph_state = str(c_ctx_ph.get("nav_state") or nav_snap_ph.get("nav_state") or "")
                                    t_rel_ph = c_ctx_ph.get("t_rel_est")
                                    if t_rel_ph is None:
                                        t_rel_ph = nav_snap_ph.get("t_rel_est")
                                    ph_wp = c_ctx_ph.get("override_wp") or nav_snap_ph.get("override_wp") or nav_snap_ph.get("preposition_wp")
                                    sc_ph = max(0.5, float(eff_win.get("scale") or 1.0))
                                    if (
                                        ph_state in ("CAGED_WAIT", "CAGED_PROBE")
                                        and t_rel_ph is not None
                                        and ph_wp is not None
                                        and 0.0 < (float(t_rel_ph) - now) <= 0.9
                                    ):
                                        cur_mx, cur_my = get_cursor_pos()
                                        if math.hypot(float(ph_wp[0]) - cur_mx, float(ph_wp[1]) - cur_my) > (35.0 * sc_ph):
                                            move_fn = getattr(self.controller, "move_to", None)
                                            if callable(move_fn):
                                                if move_fn(int(round(ph_wp[0])), int(round(ph_wp[1])), require_foreground=True):
                                                    self._carousel_prehovered = True
                                            else:
                                                self._carousel_prehovered = True
                                        else:
                                            self._carousel_prehovered = True

                                if (now - last_carousel_status_ts) >= 0.45:
                                    last_carousel_status_ts = now
                                    self._emit_status()
                        if self._stop_event.wait(loop_sleep_s):
                            break
                        continue

                    # Fast batched Bottom-HUD Refresh (0.22s planning / 0.35s combat, pixel-diff ROI OCR skip, 0Hz while user busy)
                    cap_now = time.time()
                    ocr_interval = 0.35 if self.state.in_combat else 0.22
                    if (cap_now - last_hud_ocr_ts) >= ocr_interval and not self.controller.is_user_busy():
                        cached_hud_snap = self._refresh_hud_fast(win, force_ocr=False)
                        cached_hud_ts = float(cached_hud_snap.get("capture_ts") or cap_now)
                        last_hud_ocr_ts = cached_hud_ts

                    # Mode A: Unified 26-Op Computer-Use Closed-Loop Autoplay (requires BOTH auto_running & agent_autoplay_enabled!)
                    if (
                        self.auto_running
                        and self.agent_autoplay_enabled
                        and not self.xa_running
                        and not self._manual_scout_active
                    ):
                        now = time.time()
                        pre_phase = self._compute_active_phase()
                        step_interval = 0.25 if pre_phase == "carousel" else max(0.65, self.cfg.roll_delay_ms / 1000.0)
                        if (now - last_agent_step_ts) >= step_interval:
                            # Advance tick timestamp immediately to prevent busy-spin when nothing to do!
                            last_agent_step_ts = now
                            self._process_log_events()

                            # Wait out UE 5.7 0.55s Augment Modal fade-in or post-reroll suppress window: NEVER click behind modal!
                            aug_modal_open = bool(getattr(self.event_stream, "augment_modal_open", False))
                            aug_open_ts = float(getattr(self.event_stream, "augment_open_ts", 0.0) or 0.0)
                            with self._modal_lock:
                                aug_supp_until = self._aug_suppress_until
                            if aug_modal_open and (
                                (aug_open_ts > 0.0 and (now - aug_open_ts) < 0.55)
                                or now < aug_supp_until
                            ):
                                last_agent_step_ts = now - step_interval + 0.08
                                if self._stop_event.wait(0.06):
                                    break
                                continue

                            phase = self._compute_active_phase()
                            if phase == "carousel":
                                if self._stop_event.wait(0.015):
                                    break
                                continue
                            _targets_s, comp_snap = self._get_targets_snapshot()

                            # Verify Shop HUD visibility & refresh shop via post-roll frame reuse OR single batched bottom-HUD grab
                            post_roll_bgr_a: Optional[np.ndarray] = None
                            post_roll_ts_a: float = 0.0
                            if not force_shop_rescan and getattr(self.cfg, "auto_roi_standalone", True):
                                post_roll_bgr_a, post_roll_ts_a = self._consume_post_roll_shop_bgr(max_age_s=0.25)
                            shop_hud_visible = True
                            sell_banner_active = False
                            shop_bgr = None
                            hits: List[Optional[Tuple[str, float]]] = [None] * 5
                            cap_ts_shop_a = time.time()

                            if post_roll_bgr_a is not None:
                                if post_roll_ts_a > 1_000_000_000.0:
                                    cap_ts_shop_a = post_roll_ts_a
                                shop_bgr, hits, sell_banner_active = self._scan_shop_now(
                                    win,
                                    force_fresh=False,
                                    shop_bgr=post_roll_bgr_a,
                                    reuse_post_roll=True,
                                )
                            elif (
                                not force_shop_rescan
                                and cached_hud_snap is not None
                                and (time.time() - cached_hud_ts) <= 0.12
                            ):
                                shop_hud_visible = bool(cached_hud_snap.get("shop_hud_visible", True))
                                cap_ts_shop_a = float(cached_hud_snap.get("capture_ts") or cap_ts_shop_a)
                                if shop_hud_visible:
                                    shop_bgr, hits, sell_banner_active = self._scan_shop_now(
                                        win,
                                        force_fresh=False,
                                        shop_bgr=cached_hud_snap.get("shop_bgr"),
                                        reuse_post_roll=True,
                                    )
                            else:
                                hud_a = self._refresh_hud_fast(win, force_ocr=False)
                                cached_hud_snap = hud_a
                                cached_hud_ts = float(hud_a.get("capture_ts") or cap_ts_shop_a)
                                last_hud_ocr_ts = cached_hud_ts
                                shop_hud_visible = bool(hud_a.get("shop_hud_visible", True))
                                cap_ts_shop_a = cached_hud_ts
                                if shop_hud_visible:
                                    shop_bgr, hits, sell_banner_active = self._scan_shop_now(
                                        win,
                                        force_fresh=force_shop_rescan,
                                        shop_bgr=hud_a.get("shop_bgr"),
                                        reuse_post_roll=True,
                                    )
                            force_shop_rescan = False

                            if shop_hud_visible and shop_bgr is not None and not sell_banner_active:
                                curr_keys = [h[0] if h else None for h in hits]
                                self._last_shop_keys = curr_keys
                                self.state.update_hud(shop=curr_keys, capture_ts=cap_ts_shop_a)

                            # Fast post-Anvil Armory scan (0.45s after OPEN_ANVIL) so PICK_ARMORY fires without delay
                            with self._modal_lock:
                                need_fast_armory = bool(
                                    now < self._anvil_opened_until
                                    and (now - self._anvil_opened_ts) >= 0.45
                                    and not self._latest_armory_items
                                )
                            if need_fast_armory:
                                arm_cap_ts = time.time()
                                win_bgr_a = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                                if win_bgr_a is not None:
                                    armory_found = self.item_scanner.scan_armory_modal(win_bgr_a, eff_win, anvil_pending=True)
                                    if armory_found:
                                        committed_armory = None
                                        with self._modal_lock:
                                            if time.time() >= self._armory_suppress_until and arm_cap_ts >= self._last_armory_action_ts:
                                                self._latest_armory_items = armory_found
                                                committed_armory = armory_found
                                        if committed_armory is not None:
                                            self._emit_armory_tags(committed_armory, comp_snap)

                            # Immediate synchronous Augment scan if TFT.log signaled modal open before planning (Mode A never acts behind modal!)
                            with self._modal_lock:
                                need_sync_aug = bool(
                                    getattr(self.event_stream, "augment_modal_open", False)
                                    and not self._latest_aug_titles
                                    and now >= self._aug_suppress_until
                                )
                            if need_sync_aug:
                                aug_cap_ts = time.time()
                                win_bgr_aug = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                                if win_bgr_aug is not None:
                                    self._scan_and_emit_augments(
                                        win_bgr_aug, eff_win, comp_snap, now=time.time(), force=True, cap_ts=aug_cap_ts
                                    )

                            # Zero-latency synchronous Loot Orb + Tactician scan so PICKUP_ORB (#1 prio 95) always runs FIRST!
                            orbs_now_a, _ = self._scan_live_orbs_now(
                                win,
                                phase,
                                shop_hud_visible=shop_hud_visible,
                                sell_banner_active=sell_banner_active,
                            )
                            with self._orb_lock:
                                orb_pending_a = bool(self._orb_pending_confirm and not orbs_now_a)
                            if orb_pending_a and phase == "planning":
                                with self._modal_lock:
                                    modal_blocks_orb_a = bool(
                                        self._latest_aug_titles
                                        or self._latest_armory_items
                                        or time.time() < self._anvil_opened_until
                                    )
                                aug_open_orb_a = bool(getattr(self.event_stream, "augment_modal_open", False))
                                can_fast_yield = False
                                if not modal_blocks_orb_a and not aug_open_orb_a:
                                    now_fy = time.time()
                                    with self._orb_lock:
                                        while self._orb_fast_yield_ts and (now_fy - self._orb_fast_yield_ts[0]) > 3.0:
                                            self._orb_fast_yield_ts.popleft()
                                        if len(self._orb_fast_yield_ts) < 2:
                                            self._orb_fast_yield_ts.append(now_fy)
                                            can_fast_yield = True
                                if can_fast_yield:
                                    # Brief 0.18s interruptible yield so Frame 2 confirms real orbs in <0.25s before buy/roll/deploy starves it!
                                    if self._stop_event.wait(0.18):
                                        break
                                    if self.safe_mode or not (self.auto_running and self.agent_autoplay_enabled):
                                        continue
                                    self._process_log_events()
                                    phase_re = self._compute_active_phase()
                                    if phase_re == "carousel":
                                        continue
                                    phase = phase_re
                                    with self._modal_lock:
                                        modal_blocks_re = bool(
                                            self._latest_aug_titles
                                            or self._latest_armory_items
                                            or time.time() < self._anvil_opened_until
                                        )
                                    if (
                                        phase == "planning"
                                        and not modal_blocks_re
                                        and not bool(getattr(self.event_stream, "augment_modal_open", False))
                                    ):
                                        orbs_now_a, _ = self._scan_live_orbs_now(
                                            win,
                                            phase,
                                            shop_hud_visible=shop_hud_visible,
                                            sell_banner_active=sell_banner_active,
                                        )
                                        with self._orb_lock:
                                            orb_pending_a = bool(self._orb_pending_confirm and not orbs_now_a)
                                if orb_pending_a:
                                    # Still pending (cap hit or transient flash): schedule fast retry without stalling!
                                    last_agent_step_ts = min(last_agent_step_ts, time.time() - step_interval + 0.20)

                            # Synchronous <1.5ms 10-slot Item-Bench scan right before planning so craft/equip NEVER sees stale slots!
                            with self._modal_lock:
                                modal_blocks_items = bool(self._latest_aug_titles or self._latest_armory_items)
                            if (
                                phase != "carousel"
                                and not self.agent_executor.camera_away
                                and not bool(getattr(self.event_stream, "augment_modal_open", False))
                                and not modal_blocks_items
                            ):
                                self._refresh_items_after_orb_pickup(win, trigger_full_scan=False)

                            planned, eff_max_board = self._plan_with_context(eff_win, phase)
                            self._latest_agent_plan = planned
                            if self.shadow_hud_enabled:
                                self.shadow_plan_signal.emit({
                                    "window": eff_win,
                                    "actions": planned,
                                    "phase": phase,
                                    "safe_mode": self.safe_mode,
                                    "foreground": True,
                                })

                            _item_settle_actions = (
                                ActionType.EQUIP_ITEM,
                                ActionType.CRAFT_BIS_PAIR,
                                ActionType.USE_MAGNETIC_REMOVER,
                                ActionType.USE_REFORGER,
                                ActionType.OPEN_ANVIL,
                                ActionType.PICK_ARMORY,
                            )
                            _cooldown_skip_actions = (
                                ActionType.BUY_SHOP,
                                ActionType.EQUIP_ITEM,
                                ActionType.CRAFT_BIS_PAIR,
                                ActionType.USE_MAGNETIC_REMOVER,
                                ActionType.USE_REFORGER,
                                ActionType.USE_DUPLICATOR,
                                ActionType.INSPECT_UNIT,
                            )
                            aug_lock_active = bool(getattr(self.event_stream, "augment_modal_open", False))
                            if aug_lock_active and not any(
                                a.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) for a in planned
                            ):
                                # Modal open but cards not yet parsed: fast-retry scan without executing any non-augment action!
                                last_agent_step_ts = time.time() - step_interval + 0.25

                            # Iterate non-cooldown candidates; if one hits blocked_invariant, try next cleanly
                            executed_any_a = False
                            roll_throttle_wait = 0.0
                            for chosen in planned:
                                if self.agent_executor.is_in_cooldown(chosen.signature):
                                    continue
                                # Preserve human-safe delay between consecutive ROLL_SHOP clicks while allowing fast buy/sell/lock chains
                                if chosen.action_type == ActionType.ROLL_SHOP and last_mode_a_roll_ts > 0.0:
                                    roll_min_gap = max(0.25, self.cfg.roll_delay_ms / 1000.0)
                                    rem_roll_wait = roll_min_gap - (time.time() - last_mode_a_roll_ts)
                                    if rem_roll_wait > 0.005:
                                        roll_throttle_wait = rem_roll_wait
                                        if getattr(chosen, "priority", 0) >= 80:
                                            break
                                        continue
                                # Hard Augment Modal Lock: NEVER execute non-augment actions while Augment modal is open!
                                if bool(getattr(self.event_stream, "augment_modal_open", False)) and chosen.action_type not in (
                                    ActionType.PICK_AUGMENT,
                                    ActionType.REROLL_AUGMENT,
                                ):
                                    continue
                                # Post-combat & post-carousel deploy grace: avoid deploy spam while board units animate back
                                if chosen.action_type == ActionType.DEPLOY_BENCH_TO_BOARD:
                                    with self.state._lock:
                                        cur_board_len = len(self.state.board)
                                    _car_ret_dep = getattr(self.event_stream, "is_carousel_returning", False)
                                    is_car_ret_dep = bool(_car_ret_dep() if callable(_car_ret_dep) else _car_ret_dep)
                                    if cur_board_len == 0 and (
                                        (time.time() - max(self._last_combat_exit_ts, self._last_carousel_exit_ts)) < 3.5
                                        or is_car_ret_dep
                                    ):
                                        continue
                                # Block shop/XP/roll actions while UE 5.7 "Sell for Xg" banner replaces the shop or Shop HUD is hidden!
                                if (sell_banner_active or not shop_hud_visible) and chosen.action_type in (
                                    ActionType.BUY_SHOP, ActionType.ROLL_SHOP, ActionType.BUY_XP
                                ):
                                    continue
                                # Fast <2ms pre-drag red-bar combat guard before any board-modifying action!
                                if (
                                    chosen.action_type in PLANNING_ONLY_ACTIONS
                                    and not self.agent_executor.camera_away
                                    and not self._is_pve_planning_idle_monsters()
                                ):
                                    cs_img = grab_region_bgr(win["combat_scan_rect"], reject_black=True)
                                    if cs_img is not None:
                                        rb_now = BoardVisionScanner.detect_red_hp_bars(
                                            cs_img, win["combat_scan_rect"][0], win["combat_scan_rect"][1], win["scale"]
                                        )
                                        if len(rb_now) >= 1:
                                            self.state.update_hud(in_combat=True)
                                            self._combat_zero_streak = 0
                                            break

                                # Pre-dispatch BUY_SHOP credit queue push so concurrent TFT.log unit_purchase never double-buys!
                                buy_credit_ck = ""
                                buy_credit_ts = 0.0
                                if chosen.action_type == ActionType.BUY_SHOP:
                                    buy_credit_ck = normalize_champ_key(str(chosen.params.get("champ_key") or ""))
                                    if buy_credit_ck:
                                        buy_credit_ts = time.time()
                                        with self._event_lock:
                                            self._pending_bot_buys.setdefault(buy_credit_ck, deque()).append(buy_credit_ts)

                                self.agent_executor.match_threshold = float(self.cfg.match_threshold)
                                self._action_in_flight = True
                                try:
                                    res = self.agent_executor.step(
                                        chosen,
                                        eff_win,
                                        phase=phase,
                                        max_board_size=eff_max_board,
                                        log_trajectory=True,
                                    )
                                except Exception:
                                    if buy_credit_ck:
                                        self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                    raise
                                finally:
                                    self._action_in_flight = False

                                if res.status == "executed":
                                    at = chosen.action_type
                                    aug_exec_suffix = ""
                                    if at in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT):
                                        aug_m_name = str(chosen.params.get("name") or "").strip()
                                        aug_raw_t = str(chosen.params.get("raw_title") or "").strip()
                                        if not aug_raw_t:
                                            aug_idx_p = int(chosen.params.get("index", -1))
                                            with self._modal_lock:
                                                if 0 <= aug_idx_p < len(self._latest_aug_titles):
                                                    aug_raw_t = str(self._latest_aug_titles[aug_idx_p] or "").strip()
                                        disp_aug = self._format_aug_name_with_raw(aug_m_name, aug_raw_t)
                                        if disp_aug and (
                                            (aug_raw_t and aug_raw_t.lower() != aug_m_name.lower())
                                            or (aug_m_name and aug_m_name not in str(chosen.label or ""))
                                        ):
                                            aug_exec_suffix = f" [{disp_aug}]"
                                    if at == ActionType.BUY_SHOP:
                                        ck = buy_credit_ck or normalize_champ_key(str(chosen.params.get("champ_key") or ""))
                                        if ck:
                                            info = self.live_pool.record_midround_buy(ck)
                                            if info.get("reached_3star") and self._is_confirmed_three_star(ck):
                                                self._remove_target_champ(ck)
                                                self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                    elif at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
                                        ck = str(chosen.params.get("champ_key") or "")
                                        if ck and ck != "unknown":
                                            star_sold = int(chosen.params.get("star") or 1)
                                            self.live_pool.record_midround_sell(ck, copies=3 if star_sold >= 2 else 1)
                                    elif at == ActionType.OPEN_ANVIL:
                                        now_anv = time.time()
                                        with self._modal_lock:
                                            self._anvil_opened_ts = now_anv
                                            self._anvil_opened_until = now_anv + 3.0
                                            self._armory_suppress_until = 0.0
                                            self._latest_armory_items = []
                                    elif at == ActionType.PICK_ARMORY:
                                        now_arm = time.time()
                                        with self._event_lock:
                                            self.event_stream.armory_modal_open = False
                                            if hasattr(self.event_stream, "armory_open_ts"):
                                                self.event_stream.armory_open_ts = 0.0
                                        with self._modal_lock:
                                            self._latest_armory_items = []
                                            self._anvil_opened_ts = 0.0
                                            self._anvil_opened_until = 0.0
                                            self._armory_suppress_until = now_arm + 2.0
                                            self._last_armory_action_ts = now_arm
                                            self._last_armory_sig = ""
                                        self._force_item_scan = True
                                        self.armory_hud_signal.emit([])
                                    elif at == ActionType.CAROUSEL_MOVE:
                                        self._carousel_clicked_since_tac = True
                                    elif at == ActionType.PICKUP_ORB:
                                        xy = chosen.params.get("xy")
                                        if xy:
                                            ox_i, oy_i = int(xy[0]), int(xy[1])
                                            bkey = (ox_i // 48, oy_i // 48)
                                            with self._orb_lock:
                                                self._last_orb_target_xy = (ox_i, oy_i)
                                                # Separate success suppress (1.2s ONLY) from 3-fail blacklist so stacked orbs never blacklist!
                                                self._orb_fail_counts.pop(bkey, None)
                                                self._orb_suppress_until[bkey] = time.time() + 1.2
                                                self._latest_orbs_xy = [
                                                    pt for pt in self._latest_orbs_xy
                                                    if abs(int(pt[0]) - ox_i) > 48 or abs(int(pt[1]) - oy_i) > 48
                                                ]
                                                self._orb_prev_frame = [
                                                    ent for ent in self._orb_prev_frame
                                                    if not (
                                                        isinstance(ent, tuple)
                                                        and len(ent) >= 2
                                                        and abs(int(ent[0]) - ox_i) <= 48
                                                        and abs(int(ent[1]) - oy_i) <= 48
                                                    )
                                                ]
                                        # Immediately refresh item bench + gold OCR and fast-chain (80ms) into remaining orbs / BIS / Anvil!
                                        self._refresh_items_after_orb_pickup(win)
                                        last_hud_ocr_ts = 0.0
                                        last_agent_step_ts = time.time() - step_interval + 0.08
                                    elif at == ActionType.PICK_AUGMENT:
                                        now_aug = time.time()
                                        with self._event_lock:
                                            self.event_stream.augment_modal_open = False
                                            self.event_stream.augment_request_id = None
                                            if hasattr(self.event_stream, "_augment_request_ids"):
                                                self.event_stream._augment_request_ids.clear()
                                            if hasattr(self.event_stream, "augment_open_ts"):
                                                self.event_stream.augment_open_ts = 0.0
                                        with self._modal_lock:
                                            self._last_aug_action_ts = now_aug
                                            self._last_seen_aug_cards = []
                                            self._user_clicked_aug_idx = None
                                            self._aug_suppress_until = now_aug + 2.5
                                        self._clear_augment_state(force_emit=True)
                                        pivot_ckey = str(chosen.params.get("pivot_comp_cluster_key") or "").strip()
                                        pivot_title = str(chosen.params.get("pivot_comp_title") or "").strip()
                                        if (pivot_ckey or pivot_title) and self.flex_enabled:
                                            piv_comp = None
                                            if pivot_ckey:
                                                piv_comp = next(
                                                    (
                                                        c
                                                        for c in self.db.comps
                                                        if str(getattr(c, "cluster_key", "") or "").strip() == pivot_ckey
                                                    ),
                                                    None,
                                                )
                                            if piv_comp is None and pivot_title:
                                                piv_comp = next((c for c in self.db.comps if c.title == pivot_title), None)
                                            same_piv = (
                                                comp_snap is not None
                                                and (
                                                    (
                                                        bool(getattr(piv_comp, "cluster_key", ""))
                                                        and piv_comp.cluster_key == comp_snap.cluster_key
                                                    )
                                                    or (
                                                        not getattr(piv_comp, "cluster_key", "")
                                                        and piv_comp.title == comp_snap.title
                                                    )
                                                )
                                                if piv_comp is not None
                                                else True
                                            )
                                            if piv_comp is not None and not same_piv:
                                                did_aug_piv = False
                                                with self._targets_lock:
                                                    if self.active_comp is comp_snap and self._pivots_used < 2:
                                                        self._pivots_used += 1
                                                        did_aug_piv = True
                                                if did_aug_piv:
                                                    aug_lbl = str(chosen.params.get("name") or "").strip()
                                                    self.apply_pivoted_comp(
                                                        piv_comp,
                                                        reason=f"theo Lõi: {aug_lbl}" if aug_lbl else "theo Lõi",
                                                    )
                                                    _targets_s, comp_snap = self._get_targets_snapshot()
                                    elif at == ActionType.REROLL_AUGMENT:
                                        now_rer = time.time()
                                        with self._modal_lock:
                                            self._last_aug_reroll_ts = now_rer
                                            self._last_aug_action_ts = now_rer
                                            self._last_seen_aug_cards = []
                                            self._user_clicked_aug_idx = None
                                            self._aug_suppress_until = now_rer + 0.75
                                            self._last_aug_scan_ts = 0.0
                                        self._clear_augment_state(force_emit=True)
                                    elif at == ActionType.ROLL_SHOP:
                                        self._record_stage2_reroll_if_applicable()
                                        if chosen.params.get("free_roll"):
                                            self._sync_swap_round_memory()
                                            cur_st_roll = str(self.state.stage or "").strip()
                                            if cur_st_roll:
                                                self._free_rolls_used_this_stage_count += 1
                                                per_rnd, rem_after, _ = self._compute_free_rolls_remaining()
                                                if per_rnd <= 1 or rem_after <= 0:
                                                    self._free_roll_used_stage = cur_st_roll
                                        self._refresh_step_guide(comp_snap=comp_snap, targets_snap=_targets_s)
                                    elif at == ActionType.SCOUT_NEXT_BOARD:
                                        scouted_side = getattr(self.agent_executor, "last_scout_side", None)
                                        if scouted_side in ("left", "right", "center"):
                                            self.enemy_carry_side = scouted_side
                                            self.refresh_ghost_board()
                                    elif at == ActionType.MIRROR_BOARD:
                                        self._round_mirrors_done += 1
                                        self._clear_llm_mirror_side()
                                        self.mirror_flipped = not self.mirror_flipped
                                        self.refresh_ghost_board()
                                    elif at == ActionType.SWAP_BOARD_UNITS:
                                        self._round_swaps_done += 1
                                    if at in _item_settle_actions or at == ActionType.USE_DUPLICATOR:
                                        self._last_item_action_stage = str(self.state.stage or "").strip()
                                    if at in _item_settle_actions:
                                        if self._stop_event.wait(0.18):
                                            break
                                        self._refresh_items_after_orb_pickup(win)
                                    cached_hud_snap = None
                                    if at == ActionType.BUY_XP:
                                        self._invalidate_hud_roi_thumb("gold", "xp", "level")
                                    elif at in (
                                        ActionType.BUY_SHOP,
                                        ActionType.ROLL_SHOP,
                                        ActionType.SELL_BENCH,
                                        ActionType.SELL_BOARD,
                                    ):
                                        self._invalidate_hud_roi_thumb("gold")
                                    if at in (
                                        ActionType.BUY_SHOP,
                                        ActionType.ROLL_SHOP,
                                        ActionType.BUY_XP,
                                        ActionType.SELL_BENCH,
                                        ActionType.SELL_BOARD,
                                    ):
                                        with self.state._lock:
                                            st_gold_sync = int(self.state.gold)
                                            gold_inited = bool(getattr(self.state, "_gold_initialized", True))
                                        if self.current_gold is not None and gold_inited:
                                            self.current_gold = st_gold_sync
                                    if at == ActionType.ROLL_SHOP:
                                        last_mode_a_roll_ts = time.time()
                                        # Immediately scan post-roll shop (0ms frame reuse) & chain follow-up BUY_SHOP in ~0.10s
                                        last_agent_step_ts = time.time() - step_interval + 0.10
                                    elif at in (ActionType.BUY_SHOP, ActionType.SELL_BENCH, ActionType.LOCK_SHOP):
                                        # Swift follow-up chaining (0.12s) instead of sleeping full roll_delay_ms between buys
                                        last_agent_step_ts = time.time() - step_interval + 0.12
                                    self.emit_log(f"🤖 [Agent {res.latency_ms}ms] {chosen.label}{aug_exec_suffix} — {res.detail}")
                                    executed_any_a = True
                                    break
                                elif res.status == "aborted_changed":
                                    if buy_credit_ck:
                                        self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                    cached_hud_snap = None
                                    force_shop_rescan = True
                                    if hasattr(self.shop_scanner, "clear_shop_cache"):
                                        try:
                                            self.shop_scanner.clear_shop_cache()
                                        except Exception:
                                            pass
                                    self.emit_log(f"🔄 [Agent] {chosen.label}: {res.detail} — hủy mua an toàn & quét lại Shop!")
                                    last_agent_step_ts = time.time() - step_interval + 0.08
                                    break
                                elif res.status == "blocked_invariant":
                                    if buy_credit_ck:
                                        self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                    self.emit_log(f"⚠️ [Agent] {chosen.label}: {res.detail}")
                                    continue
                                elif res.status in ("failed_verify", "cooldown"):
                                    if buy_credit_ck:
                                        log_matched = self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                        if res.status == "failed_verify" and log_matched:
                                            self.state.record_buy(buy_credit_ck)
                                            info_fv = self.live_pool.record_midround_buy(buy_credit_ck)
                                            if info_fv.get("reached_3star") and self._is_confirmed_three_star(buy_credit_ck):
                                                self._remove_target_champ(buy_credit_ck)
                                                self.emit_log(f"⭐⭐⭐ [{info_fv['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                    if chosen.action_type == ActionType.PICKUP_ORB:
                                        xy_f = chosen.params.get("xy")
                                        if xy_f:
                                            ox_f, oy_f = int(xy_f[0]), int(xy_f[1])
                                            bkey_f = (ox_f // 48, oy_f // 48)
                                            with self._orb_lock:
                                                cnt_f = self._orb_fail_counts.get(bkey_f, 0) + 1
                                                self._orb_fail_counts[bkey_f] = cnt_f
                                                self._orb_click_counts[bkey_f] = cnt_f
                                                # Blacklist only at >=3 failures so attempts #1 & #2 try rotated walk-through angles!
                                                if cnt_f >= 3:
                                                    self._orb_blacklist.append((ox_f, oy_f))
                                                    self._orb_suppress_until[bkey_f] = time.time() + 12.0
                                        last_agent_step_ts = time.time() - step_interval + 0.10
                                    elif res.status == "failed_verify" and chosen.action_type == ActionType.MIRROR_BOARD:
                                        det_low = str(res.detail or "").lower()
                                        partial_mirror = (
                                            bool(getattr(self.controller, "last_mirrored_pairs", None))
                                            or "dở dang" in det_low
                                            or "partial" in det_low
                                            or "/" in det_low
                                        )
                                        if partial_mirror:
                                            self._round_mirrors_done += 1
                                        self._clear_llm_mirror_side()
                                        self.refresh_ghost_board()
                                    elif res.status == "failed_verify" and chosen.action_type in _item_settle_actions:
                                        if self._stop_event.wait(0.18):
                                            break
                                        self._refresh_items_after_orb_pickup(win)
                                    self.emit_log(f"⚠️ [Agent] {chosen.label}: {res.detail}")
                                    if res.status == "cooldown" and chosen.action_type in _cooldown_skip_actions:
                                        continue
                                    break
                                elif res.status == "blocked_user_busy":
                                    if buy_credit_ck:
                                        self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                    last_agent_step_ts = time.time() - 0.15
                                    break
                                else:
                                    if buy_credit_ck:
                                        self._reclaim_unused_buy_credit(buy_credit_ck, buy_credit_ts)
                                    break

                            if not executed_any_a and roll_throttle_wait > 0.0:
                                last_agent_step_ts = min(
                                    last_agent_step_ts,
                                    time.time() - step_interval + roll_throttle_wait,
                                )

                            if not executed_any_a and phase == "planning":
                                with self._orb_lock:
                                    supp_u = self._orb_vfx_suppress_until
                                now_post = time.time()
                                if 0.0 < (supp_u - now_post) <= 1.25:
                                    last_agent_step_ts = min(
                                        last_agent_step_ts,
                                        supp_u - step_interval + 0.05,
                                    )

                    # Mode B: Prioritized Orb Pickup FIRST (before Shop Buy & Roll when Xả Vàng is OFF)
                    if (
                        self.orb_pickup_enabled
                        and not (self.auto_running and self.agent_autoplay_enabled)
                        and not self.xa_running
                        and (time.time() - last_orb_ts) >= 0.32
                    ):
                        self._process_log_events()
                        phase_b = self._compute_active_phase()
                        if phase_b == "planning" and self.controller.can_act():
                            sh_vis_b = True
                            if cached_hud_snap is not None and (time.time() - cached_hud_ts) <= 0.12:
                                sh_vis_b = bool(cached_hud_snap.get("shop_hud_visible", True))
                            elif win.get("xp_btn_rect") and win.get("roll_btn_rect"):
                                xp_b2 = grab_region_bgr(win["xp_btn_rect"], reject_black=True)
                                rl_b2 = grab_region_bgr(win["roll_btn_rect"], reject_black=True)
                                sh_vis_b = ShopTemplateScanner.is_shop_hud_visible(xp_b2, rl_b2)
                            orbs_b, tac_b = self._scan_live_orbs_now(win, phase_b, shop_hud_visible=sh_vis_b)
                            if orbs_b:
                                ox, oy, _col = orbs_b[0]
                                bkey_b = (ox // 48, oy // 48)
                                with self._orb_lock:
                                    unit_bars_b = list(self._latest_unit_bars)
                                    attempt_b = int(self._orb_fail_counts.get(bkey_b, 0))
                                    tac_ref_b = tac_b or self._latest_tactician_xy
                                click_xy = self._compute_orb_walk_target_safe(
                                    (ox, oy),
                                    unit_bars=unit_bars_b,
                                    tactician_xy=tac_ref_b,
                                    scale=float(win.get("scale") or 1.0),
                                    attempt=attempt_b,
                                    win=win,
                                )
                                if self.controller.pickup_orb(click_xy):
                                    with self._orb_lock:
                                        self._last_orb_target_xy = (ox, oy)
                                        self._orb_suppress_until[bkey_b] = time.time() + 1.2
                                        new_cnt_b = attempt_b + 1
                                        self._orb_fail_counts[bkey_b] = new_cnt_b
                                        if new_cnt_b >= 3:
                                            self._orb_suppress_until[bkey_b] = time.time() + 12.0
                                            self._orb_blacklist.append((ox, oy))
                                        self._latest_orbs_xy = [
                                            pt for pt in self._latest_orbs_xy
                                            if abs(int(pt[0]) - ox) > 48 or abs(int(pt[1]) - oy) > 48
                                        ]
                                        self._orb_prev_frame = [
                                            ent for ent in self._orb_prev_frame
                                            if not (
                                                isinstance(ent, tuple)
                                                and len(ent) >= 2
                                                and abs(int(ent[0]) - ox) <= 48
                                                and abs(int(ent[1]) - oy) <= 48
                                            )
                                        ]
                                    last_orb_ts = time.time()
                                    self._refresh_items_after_orb_pickup(win)
                                    last_hud_ocr_ts = 0.0
                                    self._emit_status()
                                    if self._stop_event.wait(0.28):
                                        break
                                    continue

                    # Mode B: Classic Fast Shop Buy & Xả Vàng Roll-Down (when Xả Vàng ON or Agent Autoplay OFF)
                    if self.auto_running and not (self.agent_autoplay_enabled and not self.xa_running):
                        self._process_log_events()
                        phase_mb = self._compute_active_phase()
                        with self._modal_lock:
                            modal_vis_mb = bool(self._latest_aug_titles or self._latest_armory_items)
                        modal_open_mb = bool(
                            getattr(self.event_stream, "augment_modal_open", False)
                            or getattr(self.event_stream, "armory_modal_open", False)
                            or modal_vis_mb
                        )
                        if phase_mb != "carousel" and not modal_open_mb:
                            sh_vis_mb = True
                            mb_shop_bgr = None
                            if cached_hud_snap is not None and (time.time() - cached_hud_ts) <= 0.12:
                                sh_vis_mb = bool(cached_hud_snap.get("shop_hud_visible", True))
                                mb_shop_bgr = cached_hud_snap.get("shop_bgr")
                            else:
                                hud_mb = self._refresh_hud_fast(win, force_ocr=False)
                                cached_hud_snap = hud_mb
                                cached_hud_ts = float(hud_mb.get("capture_ts") or time.time())
                                last_hud_ocr_ts = cached_hud_ts
                                sh_vis_mb = bool(hud_mb.get("shop_hud_visible", True))
                                mb_shop_bgr = hud_mb.get("shop_bgr")
                            targets_snap, _comp_snap = self._get_targets_snapshot()
                            if sh_vis_mb and targets_snap:
                                shop_bgr, hits, sell_ban_mb = self._scan_shop_now(
                                    win,
                                    force_fresh=False,
                                    shop_bgr=mb_shop_bgr,
                                    target_keys=targets_snap,
                                )
                                if shop_bgr is not None and not sell_ban_mb:
                                    bought_any = False
                                    shop_changed_abort = False
                                    for slot_idx, match in enumerate(hits):
                                        if match is None:
                                            continue
                                        ck, score = match
                                        if not self.controller.can_act():
                                            break
                                        sr_verify = (
                                            shop_rect
                                            if (shop_rect and len(shop_rect) == 4 and int(shop_rect[2]) >= 50 and int(shop_rect[3]) >= 20)
                                            else win.get("shop_rect")
                                        )
                                        if sr_verify and len(sr_verify) == 4 and int(sr_verify[2]) >= 50 and int(sr_verify[3]) >= 20:
                                            sw_v = float(sr_verify[2]) / 5.0
                                            vx0 = int(round(int(sr_verify[0]) + slot_idx * sw_v))
                                            vx1 = int(round(int(sr_verify[0]) + (slot_idx + 1) * sw_v))
                                            verify_slot_rect = [vx0, int(sr_verify[1]), max(1, vx1 - vx0), int(sr_verify[3])]
                                        else:
                                            verify_slot_rect = shop_slots[slot_idx]
                                        before_slot = grab_region_bgr(verify_slot_rect, reject_black=True)
                                        ck_norm = normalize_champ_key(ck)
                                        target_ck = ck_norm or ck
                                        # Pre-click single-slot re-verification: zero mispicks if shop shifted mid-tick!
                                        if (
                                            before_slot is not None
                                            and before_slot.ndim >= 2
                                            and before_slot.shape[0] >= 40
                                            and before_slot.shape[1] >= 40
                                            and hasattr(self.shop_scanner, "verify_single_slot")
                                        ):
                                            try:
                                                v_res = _call_compat(
                                                    self.shop_scanner.verify_single_slot,
                                                    (before_slot, target_ck),
                                                    {"threshold": self.cfg.match_threshold},
                                                    {"use_nameplate_ocr": True},
                                                )
                                                if isinstance(v_res, tuple):
                                                    matched_v = bool(v_res[0]) if len(v_res) >= 1 else True
                                                    det_ck_v = str(v_res[1]) if (len(v_res) >= 2 and isinstance(v_res[1], str)) else ""
                                                else:
                                                    matched_v = bool(v_res)
                                                    det_ck_v = ""
                                            except Exception:
                                                matched_v = True
                                                det_ck_v = ""
                                            if not matched_v:
                                                seen_txt = f", thấy {det_ck_v}" if det_ck_v else ""
                                                self.emit_log(
                                                    f"⚠️ [Shop] Hủy mua ô #{slot_idx + 1}: ảnh vừa đổi trước khi click (kỳ vọng {target_ck}{seen_txt}) — dừng lượt để quét lại Shop!"
                                                )
                                                if hasattr(self.shop_scanner, "clear_shop_cache"):
                                                    try:
                                                        self.shop_scanner.clear_shop_cache()
                                                    except Exception:
                                                        pass
                                                cached_hud_snap = None
                                                shop_changed_abort = True
                                                break
                                        credit_ts_b = time.time()
                                        if ck_norm:
                                            with self._event_lock:
                                                self._pending_bot_buys.setdefault(ck_norm, deque()).append(credit_ts_b)
                                        if self.controller.buy_shop_slot(slot_idx, shop_slots):
                                            if self._stop_event.wait(0.09):
                                                break
                                            after_slot = grab_region_bgr(verify_slot_rect, reject_black=False)
                                            verified = True
                                            if before_slot is not None and after_slot is not None and before_slot.shape == after_slot.shape:
                                                diff = float(np.mean(np.abs(before_slot.astype(np.float32) - after_slot.astype(np.float32))))
                                                verified = ShopTemplateScanner.is_slot_empty(after_slot) or diff >= 12.0
                                            if not verified:
                                                log_matched_b = self._reclaim_unused_buy_credit(ck_norm, credit_ts_b) if ck_norm else False
                                                if log_matched_b:
                                                    bought_any = True
                                                    xa_fail_streak = 0
                                                    cached_hud_snap = None
                                                    self._invalidate_hud_roi_thumb("gold")
                                                    info = self.live_pool.record_midround_buy(ck_norm)
                                                    self.state.record_buy(ck_norm)
                                                    ch_info_lm = self.db.champions.get(ck_norm)
                                                    buy_cost_lm = int(getattr(ch_info_lm, "cost", 0) or 0) if ch_info_lm is not None else 0
                                                    if self.current_gold is not None and buy_cost_lm > 0:
                                                        self.current_gold = max(0, int(self.current_gold) - buy_cost_lm)
                                                        self.state.update_hud(gold=self.current_gold)
                                                    self.emit_log(
                                                        f"🛒 Đã mua {info['display_name']} (ô #{slot_idx + 1}, {int(score * 100)}%) "
                                                        f"• Sở hữu {info['bought']}/9 • Còn bể {info['remaining']}/{info['pool_total']}"
                                                    )
                                                    if info.get("reached_3star") and self._is_confirmed_three_star(ck_norm):
                                                        self._remove_target_champ(ck_norm)
                                                        self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                                    if self._stop_event.wait(0.18):
                                                        break
                                                    continue
                                                xa_fail_streak += 1
                                                if self.xa_running and xa_fail_streak >= 3:
                                                    self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (ô shop không thay đổi sau 3 lần bấm — hết vàng hoặc đầy ghế).")
                                                    break
                                                continue
                                            bought_any = True
                                            xa_fail_streak = 0
                                            cached_hud_snap = None
                                            self._invalidate_hud_roi_thumb("gold")
                                            info = self.live_pool.record_midround_buy(target_ck)
                                            self.state.record_buy(target_ck)
                                            ch_info_b = self.db.champions.get(target_ck)
                                            buy_cost_b = int(getattr(ch_info_b, "cost", 0) or 0) if ch_info_b is not None else 0
                                            if self.current_gold is not None and buy_cost_b > 0:
                                                self.current_gold = max(0, int(self.current_gold) - buy_cost_b)
                                                self.state.update_hud(gold=self.current_gold)
                                            self.emit_log(
                                                f"🛒 Đã mua {info['display_name']} (ô #{slot_idx + 1}, {int(score * 100)}%) "
                                                f"• Sở hữu {info['bought']}/9 • Còn bể {info['remaining']}/{info['pool_total']}"
                                            )
                                            if info.get("reached_3star") and self._is_confirmed_three_star(target_ck):
                                                self._remove_target_champ(target_ck)
                                                self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                            if self._stop_event.wait(0.18):
                                                break
                                        else:
                                            if ck_norm:
                                                self._reclaim_unused_buy_credit(ck_norm, credit_ts_b)

                                    if self._stop_event.is_set():
                                        break

                                    # Roll / Xả Vàng logic (only verify r_diff / xa_fail_streak when press_roll() actually returned True!)
                                    now = time.time()
                                    delay_s = max(0.35, self.cfg.roll_delay_ms / 1000.0)
                                    if not bought_any and not shop_changed_abort and (now - last_roll_ts) >= delay_s:
                                        if self.xa_running:
                                            if self.current_gold is not None and self.current_gold < 2:
                                                xa_fail_streak += 1
                                                if xa_fail_streak >= 3:
                                                    self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (hết vàng / bắt thất bại 3 lần).")
                                            elif self.controller.can_act():
                                                if self.controller.press_roll(win.get("roll_btn_pt")):
                                                    last_roll_ts = now
                                                    cached_hud_snap = None
                                                    self._invalidate_hud_roi_thumb("gold")
                                                    if self._stop_event.wait(0.11):
                                                        break
                                                    post_roll = grab_region_bgr(shop_rect, reject_black=True)
                                                    if post_roll is not None and post_roll.shape == shop_bgr.shape:
                                                        r_diff = float(np.mean(np.abs(post_roll.astype(np.float32) - shop_bgr.astype(np.float32))))
                                                        if r_diff < 3.5:
                                                            xa_fail_streak += 1
                                                            if xa_fail_streak >= 3:
                                                                self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (Shop không đổi sau 3 lần Roll — hết vàng hoặc bị khóa).")
                                                        else:
                                                            xa_fail_streak = 0
                                                            if self.current_gold is not None:
                                                                self.current_gold = max(0, int(self.current_gold) - 2)
                                                                self.state.update_hud(gold=self.current_gold)
                                                            self._record_stage2_reroll_if_applicable()
                                                            self._refresh_step_guide()
                                                    else:
                                                        if self.current_gold is not None:
                                                            self.current_gold = max(0, int(self.current_gold) - 2)
                                                            self.state.update_hud(gold=self.current_gold)
                                                        self._record_stage2_reroll_if_applicable()
                                                        self._refresh_step_guide()
                                        elif self.auto_roll and self.current_gold is not None:
                                            eco_min_b = max(2, max(0, min(100, int(self.cfg.eco_threshold))) + 2)
                                            if self.current_gold >= eco_min_b and self.controller.can_act():
                                                if self.controller.press_roll(win.get("roll_btn_pt")):
                                                    last_roll_ts = now
                                                    cached_hud_snap = None
                                                    self._invalidate_hud_roi_thumb("gold")
                                                    self.current_gold = max(0, int(self.current_gold) - 2)
                                                    self.state.update_hud(gold=self.current_gold)
                                                    self._record_stage2_reroll_if_applicable()
                                                    self._refresh_step_guide()

                    # Async Qwen3 Strategic Advisor (rate limited 6s)
                    if self.llm_advisor.enabled and not self.state.in_combat:
                        self.llm_advisor.request_plan_async(
                            self.state,
                            on_done=lambda p: self.emit_log(
                                f"🧠 [Qwen3 {self.llm_advisor.last_latency_ms}ms] Kế hoạch: {str(p.get('action', 'save')).upper()} "
                                f"{('• Carry: ' + str(p['carry'])) if p.get('carry') else ''} {p.get('note', '')}"
                            ),
                        )

                    self._emit_status()
                except Exception as exc:
                    self.emit_log(f"⚠️ Tự phục hồi luồng Auto sau lỗi tạm thời: {exc}")
                    if self._stop_event.wait(0.4):
                        break

                if self._stop_event.wait(loop_sleep_s):
                    break
        finally:
            close_mss()

    # ---- Worker Thread 2: Lightweight Pool, Shop Badges, Augment/Armory OCR & Item Craft Tracker ----
    def _live_tracker_loop(self) -> None:
        last_item_scan = 0.0
        last_shop_badge_scan = 0.0
        last_armory_scan = 0.0
        last_s_tier_ts = 0.0
        last_pivot_ts = 0.0
        last_plan_ts = 0.0
        last_qwen_safe_ts = 0.0

        try:
            while not self._stop_event.is_set():
                try:
                    targets_snap, comp_snap = self._get_targets_snapshot()
                    with self._modal_lock:
                        seen_aug_snap = list(self._last_seen_aug_cards)
                    if seen_aug_snap and is_left_mouse_held():
                        mx, my = get_cursor_pos()
                        for idx_card, c_aug in enumerate(seen_aug_snap):
                            if self._pt_in_rect(mx, my, c_aug.get("card_rect")) and not self._pt_in_rect(
                                mx, my, c_aug.get("reroll_rect")
                            ):
                                with self._modal_lock:
                                    self._user_clicked_aug_idx = int(c_aug.get("index", idx_card))
                                break
                    self._process_log_events()
                    if hasattr(self.live_pool, "set_current_stage"):
                        self.live_pool.set_current_stage(self.state.stage)
                    getattr(self.live_pool, "set_own_bench_copies", lambda _: None)(self._compute_own_bench_copies())
                    updated = self.live_pool.poll(targets_snap)
                    win = self.roi.find_tft_window()
                    eff_win = self._make_effective_window(win)
                    is_fg = bool(win.get("found") and self.roi.is_tft_foreground())
                    is_app_fg = bool(self.roi.is_app_foreground())
                    if is_fg:
                        self._last_tft_fg_ts = time.time()
                        self._fg_loss_streak = 0
                    elif not is_app_fg and self._last_fg_pair and self._last_fg_pair[0]:
                        # Debounce single-tick (True, _) -> (False, False) UE 5.7 focus flicker across 2 polls (400ms)
                        self._fg_loss_streak += 1
                    else:
                        self._fg_loss_streak = 0

                    if (is_fg, is_app_fg) != self._last_fg_pair:
                        if not is_fg and not is_app_fg and self._last_fg_pair and self._last_fg_pair[0] and self._fg_loss_streak < 2:
                            pass  # Wait 1 more fast 200ms poll before hiding overlays/FloatingLiquidOverlay
                        else:
                            self._last_fg_pair = (is_fg, is_app_fg)
                            self.foreground_signal.emit(is_fg, is_app_fg)

                    # Check 3-star opponent warnings & sync live local HP/Augments from TFTEoGStats.json
                    players_snap = self.live_pool.get_players_snapshot()
                    if updated and not self.live_pool.is_match_finished:
                        me_pl = next((pl for pl in players_snap if pl.is_me), None)
                        if me_pl is not None:
                            self.state.update_hud(hp=me_pl.hp)
                            for aug_name in self.live_pool.local_augments:
                                aug_obj = None
                                if hasattr(self.db, "resolve_augment"):
                                    try:
                                        aug_obj = self.db.resolve_augment(aug_name, stage=self.state.stage)
                                    except TypeError:
                                        aug_obj = self.db.resolve_augment(aug_name)
                                self.state.add_augment(
                                    aug_obj.name if aug_obj else aug_name,
                                    canonical_key=aug_obj.api_name if aug_obj else aug_name,
                                )
                        for w_msg in self.live_pool.get_three_star_warnings():
                            if w_msg not in self._warned_3star:
                                self._warned_3star.add(w_msg)
                                self.emit_log(w_msg)

                    now = time.time()
                    cur_phase_lt = self._compute_active_phase()
                    own_board_keys = self.live_pool.get_own_board_keys()
                    # Passive 5-slot shop badge & instant manual purchase detection (skip during Carousel or active Agent Autoplay!)
                    if (
                        win.get("found")
                        and is_fg
                        and cur_phase_lt != "carousel"
                        and self.cfg.show_pool_hud
                        and not (self.auto_running and self.agent_autoplay_enabled and not self.safe_mode)
                        and (now - last_shop_badge_scan) >= 0.22
                    ):
                        last_shop_badge_scan = now
                        cap_ts_shop = time.time()
                        shop_bgr, hits, sell_ban_lt = self._scan_shop_now(win, force_fresh=False)
                        if shop_bgr is not None and not sell_ban_lt:
                            curr_keys = [h[0] if h else None for h in hits]
                            cur_stage_shop = str(self.state.stage or "")
                            if not self.auto_running:
                                # Detect manual Stage 2-1..2-3 shop rerolls in Safe Co-Pilot mode (e.g. Seraphine 4-roll unlock)
                                if (
                                    cur_phase_lt == "planning"
                                    and cur_stage_shop
                                    and self._last_shop_stage == cur_stage_shop
                                    and (2, 1) <= self.state.stage_tuple() < (2, 4)
                                ):
                                    prev_k = self._last_shop_keys or [None] * 5
                                    replaced_non_empty = sum(
                                        1
                                        for old_k, new_k in zip(prev_k, curr_keys)
                                        if old_k is not None and new_k is not None and old_k != new_k
                                    )
                                    if replaced_non_empty >= 3:
                                        self._record_stage2_reroll_if_applicable()
                                manual_buys = ShopTemplateScanner.detect_midround_shop_purchase(self._last_shop_keys, curr_keys)
                                for bought_ck in manual_buys:
                                    buy_ts = time.time()
                                    should_record = False
                                    with self._event_lock:
                                        recent_log = (buy_ts - self._recent_log_buys.get(bought_ck, 0.0)) <= 2.5
                                        q_pend = self._pending_bot_buys.get(bought_ck)
                                        has_pending_bot = bool(q_pend and any((buy_ts - t_p) <= 3.0 for t_p in q_pend))
                                        recent_matched_bot = (buy_ts - self._log_matched_buys.get(bought_ck, 0.0)) <= 2.5
                                        recent_legacy_bot = (buy_ts - self._recent_bot_buys.get(bought_ck, 0.0)) <= 2.5
                                        if not recent_log and not has_pending_bot and not recent_matched_bot and not recent_legacy_bot:
                                            self._recent_vision_buys[bought_ck] = buy_ts
                                            should_record = True
                                    if should_record:
                                        self.live_pool.record_midround_buy(bought_ck)
                                        self.state.record_buy(bought_ck)
                            self._last_shop_keys = curr_keys
                            self._last_shop_stage = cur_stage_shop
                            self.state.update_hud(shop=curr_keys, capture_ts=cap_ts_shop)

                    # Scan item bench, HUD OCR, board/bench units & Armory when TFT window is foreground
                    # Skip full-window capture during Carousel; responsive 0.70s planning / 1.1s combat with ROI pixel-diff OCR skip!
                    frame_bgr_cache = None
                    frame_bgr_cap_ts = 0.0
                    full_scan_interval = 1.1 if cur_phase_lt == "combat" else 0.70
                    if (
                        win.get("found")
                        and is_fg
                        and cur_phase_lt != "carousel"
                        and (self._force_item_scan or (now - last_item_scan) >= full_scan_interval)
                    ):
                        forced_scan_req = self._force_item_scan
                        self._force_item_scan = False
                        last_item_scan = now
                        was_busy_at_grab = bool(self._action_in_flight or self.controller.is_bot_dragging)
                        cap_ts = time.time()
                        win_bgr = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                        frame_bgr_cache = win_bgr
                        frame_bgr_cap_ts = cap_ts
                        if win_bgr is not None:
                            def _crop(r):
                                cx0 = max(0, r[0] - win["left"])
                                cy0 = max(0, r[1] - win["top"])
                                return win_bgr[cy0 : cy0 + r[3], cx0 : cx0 + r[2]]

                            # Passive HUD OCR with pixel-diff ROI skip (Stage + Stage 1 Wide Top-Bar fallback, Timer, Gold, Level, XP)
                            prev_stage_lt = str(self.state.stage or "").strip()
                            st_val = None
                            stage_crop_lt = _crop(win["stage_rect"])
                            stage_pending_lt = bool(
                                getattr(self.state, "_pending_stage", None) is not None
                                or getattr(self.state, "_pending_stage_down", None) is not None
                            )
                            if self._hud_roi_changed("stage", stage_crop_lt, force=stage_pending_lt):
                                st_val = self.ocr.read_stage(stage_crop_lt)
                                if st_val is None:
                                    hs = float(win.get("hud_scale") or win.get("scale") or 1.0)
                                    wide_st_rect = [
                                        int(win["left"] + win["width"] // 2 - 220 * hs),
                                        int(win["top"] + 4 * hs),
                                        int(440 * hs),
                                        int(40 * hs),
                                    ]
                                    wide_crop = _crop(wide_st_rect)
                                    if wide_crop.size > 0:
                                        st_val = self.ocr.read_stage(wide_crop)
                                if st_val is None:
                                    self._invalidate_hud_roi_thumb("stage")
                            elif self.state.stage_tuple()[0] <= 1:
                                hs = float(win.get("hud_scale") or win.get("scale") or 1.0)
                                wide_st_rect = [
                                    int(win["left"] + win["width"] // 2 - 220 * hs),
                                    int(win["top"] + 4 * hs),
                                    int(440 * hs),
                                    int(40 * hs),
                                ]
                                wide_crop = _crop(wide_st_rect)
                                if wide_crop.size > 0 and self._hud_roi_changed("stage_wide", wide_crop, force=stage_pending_lt):
                                    st_val = self.ocr.read_stage(wide_crop)
                                    if st_val is None:
                                        self._invalidate_hud_roi_thumb("stage_wide")

                            t_val = None
                            if win.get("timer_rect"):
                                timer_crop_lt = _crop(win["timer_rect"])
                                if self._hud_roi_changed("timer", timer_crop_lt, force=False):
                                    t_val = self.ocr.read_round_timer(timer_crop_lt)
                                    if t_val is not None:
                                        self._round_timer_s = t_val
                                        self._round_timer_ts = cap_ts
                                    else:
                                        self._invalidate_hud_roi_thumb("timer")

                            cxp, mxp = (None, None)
                            xp_crop_lt = _crop(win["xp_rect"])
                            xp_pending_lt = bool(getattr(self.state, "_pending_xp_drop", None) is not None)
                            if self._hud_roi_changed("xp", xp_crop_lt, force=xp_pending_lt):
                                cxp, mxp = self.ocr.read_xp(xp_crop_lt)
                                if cxp is None or mxp is None:
                                    self._invalidate_hud_roi_thumb("xp")

                            g_val = None
                            l_val = None
                            if not (self.auto_running and self.agent_autoplay_enabled and not self.safe_mode):
                                gold_pending_lt = bool(
                                    getattr(self.state, "_pending_gold_spike", None) is not None
                                    or getattr(self.state, "_pending_gold_drop", None) is not None
                                )
                                if self.cfg.auto_roi_standalone:
                                    g_crop_lt = _crop(win["gold_wide_rect"])
                                    if g_crop_lt is not None and g_crop_lt.size > 0:
                                        if self._hud_roi_changed("gold", g_crop_lt, force=gold_pending_lt):
                                            g_val = self.ocr.read_gold_with_coin_anchor(g_crop_lt)
                                            if g_val is None:
                                                self._invalidate_hud_roi_thumb("gold")
                                        elif self.current_gold is not None and self._last_gold_ok_ts > 0.0:
                                            self._last_gold_ok_ts = cap_ts
                                else:
                                    _sr_m, _sl_m, g_rect_m = self._get_active_shop_and_gold_rects(win)
                                    g_crop_m = _crop(g_rect_m)
                                    if g_crop_m.size > 0:
                                        if self._hud_roi_changed("gold", g_crop_m, force=gold_pending_lt):
                                            g_val = self.ocr.read_gold(g_crop_m)
                                            if g_val is None:
                                                self._invalidate_hud_roi_thumb("gold")
                                        elif self.current_gold is not None and self._last_gold_ok_ts > 0.0:
                                            self._last_gold_ok_ts = cap_ts
                                    else:
                                        g_img_m = grab_region_bgr(g_rect_m, reject_black=True)
                                        if g_img_m is not None and g_img_m.size > 0:
                                            if self._hud_roi_changed("gold", g_img_m, force=gold_pending_lt):
                                                g_val = self.ocr.read_gold(g_img_m)
                                                if g_val is None:
                                                    self._invalidate_hud_roi_thumb("gold")
                                            elif self.current_gold is not None and self._last_gold_ok_ts > 0.0:
                                                self._last_gold_ok_ts = cap_ts
                                lvl_crop_lt = _crop(win["level_rect"])
                                lvl_pending_lt = bool(getattr(self.state, "_pending_level", None) is not None)
                                if self._hud_roi_changed("level", lvl_crop_lt, force=lvl_pending_lt):
                                    l_val = self.ocr.read_level(lvl_crop_lt)
                                    if l_val is None:
                                        self._invalidate_hud_roi_thumb("level")
                                if g_val is not None:
                                    self.current_gold = g_val
                                    self._last_gold_ok_ts = cap_ts
                            if mxp in MAX_XP_TO_LEVEL:
                                xp_lvl = MAX_XP_TO_LEVEL[mxp]
                                if l_val is None or (l_val == 1 and xp_lvl >= 2) or xp_lvl > l_val:
                                    l_val = xp_lvl
                            self.state.update_hud(
                                stage=st_val,
                                gold=g_val,
                                level=l_val,
                                cur_xp=cxp,
                                max_xp=mxp,
                                capture_ts=cap_ts,
                            )
                            self._promote_stage_floor_if_behind(getattr(self.event_stream, "stage_floor", ""))
                            if str(self.state.stage or "").strip() != prev_stage_lt and t_val is None:
                                self._round_timer_s = None
                                self._round_timer_ts = 0.0
                            if hasattr(self.event_stream, "set_current_stage"):
                                self.event_stream.set_current_stage(self.state.stage)
                            if hasattr(self.live_pool, "set_current_stage"):
                                self.live_pool.set_current_stage(self.state.stage)
                            if l_val is not None:
                                self.current_level = self.state.level
                            if g_val is not None or l_val is not None:
                                self._emit_status()

                            # Action-In-Flight Sync Gate: NEVER overwrite item_bench while bot is executing/dragging!
                            in_flight_now = bool(was_busy_at_grab or self._action_in_flight or self.controller.is_bot_dragging)
                            if in_flight_now:
                                if forced_scan_req:
                                    self._force_item_scan = True
                            else:
                                items = self.item_scanner.scan_slots(win_bgr, win["left"], win["top"], win["item_slots"])
                                if not (self._action_in_flight or self.controller.is_bot_dragging):
                                    self.state.update_hud(item_bench=items, capture_ts=cap_ts)
                                    eq_counts_snap = self._get_equipped_counts_snapshot()
                                    augs_snap = self._get_augments_snapshot()

                                    # Strict Pandora's Items auto-detect: require streak >= 2, identical non-consumable count,
                                    # NO bot item action in previous stage, and reset streak on any stage change without morph!
                                    directives_now = self._build_augment_directives(
                                        augs=augs_snap,
                                        equipped_counts=eq_counts_snap,
                                        item_bench=items,
                                    )
                                    non_cons_now: List[str] = []
                                    for it_b in items:
                                        ik_b = normalize_item_key(str(it_b.get("key") or ""))
                                        if (
                                            not ik_b
                                            or ik_b in CONSUMABLE_KEYS
                                            or bool(it_b.get("stacked"))
                                            or any(
                                                w in ik_b
                                                for w in ("anvil", "duplicator", "remover", "reforger", "tomeoftraits", "masterwork")
                                            )
                                        ):
                                            continue
                                        non_cons_now.append(ik_b)

                                    cur_phase_now = self._compute_active_phase()
                                    st_now = str(self.state.stage or "").strip()
                                    eq_total_now = sum(max(0, int(v)) for v in eq_counts_snap.values())
                                    if cur_phase_now == "planning" and parse_stage(st_now) is not None:
                                        if not self._pandora_prev_stage:
                                            self._pandora_prev_stage = st_now
                                            self._pandora_prev_bench_items = list(non_cons_now)
                                            self._pandora_prev_equipped_total = eq_total_now
                                        elif st_now != self._pandora_prev_stage:
                                            if not directives_now.pandora_items and not self._pandora_items_detected:
                                                prev_list = self._pandora_prev_bench_items
                                                bot_mutated_prev = bool(
                                                    self._last_item_action_stage
                                                    and self._last_item_action_stage == self._pandora_prev_stage
                                                )
                                                morphed_this_stage = False
                                                if (
                                                    not bot_mutated_prev
                                                    and len(prev_list) >= 2
                                                    and len(non_cons_now) == len(prev_list)
                                                    and eq_total_now <= self._pandora_prev_equipped_total
                                                ):
                                                    prev_cnt = Counter(prev_list)
                                                    now_cnt = Counter(non_cons_now)
                                                    disappeared = sum((prev_cnt - now_cnt).values())
                                                    appeared = sum((now_cnt - prev_cnt).values())
                                                    if disappeared >= 1 and appeared >= 1:
                                                        morphed_this_stage = True
                                                        self._pandora_morph_streak += 1
                                                        if self._pandora_morph_streak >= 2:
                                                            self._pandora_items_detected = True
                                                            self.emit_log(
                                                                "🎲 [Vision] Phát hiện trang bị tự xoay đầu vòng (Trang Bị Pandora) — bật tối ưu giữ đồ chờ BIS!"
                                                            )
                                                if not morphed_this_stage:
                                                    self._pandora_morph_streak = 0
                                            self._pandora_prev_stage = st_now
                                            self._pandora_prev_bench_items = list(non_cons_now)
                                            self._pandora_prev_equipped_total = eq_total_now
                                        elif st_val is not None:
                                            self._pandora_prev_bench_items = list(non_cons_now)
                                            self._pandora_prev_equipped_total = eq_total_now
                                    elif st_val is not None and st_now == self._pandora_prev_stage:
                                        self._pandora_prev_bench_items = list(non_cons_now)
                                        self._pandora_prev_equipped_total = eq_total_now

                                    eff_pandora = bool(directives_now.pandora_items or self._pandora_items_detected)
                                    live_board_keys_hud = self._get_board_keys_snapshot()
                                    item_plan_hud = self._get_active_item_plan_snapshot(comp_snap)
                                    step_guide_hud = self._refresh_step_guide(comp_snap=comp_snap, targets_snap=targets_snap)
                                    advice = _call_compat(
                                        self.item_planner.get_item_craft_advice,
                                        (items, comp_snap),
                                        {
                                            "owned_board_champs": live_board_keys_hud,
                                            "equipped_counts": eq_counts_snap,
                                        },
                                        {
                                            "pandora_items": eff_pandora,
                                            "hp": self.state.hp,
                                            "stage": self.state.stage,
                                            "board_units": self.state.to_dict().get("board") or {},
                                            "thief_gloves_priority": bool(getattr(directives_now, "thief_gloves_priority", False)),
                                            "slam_all_items": bool(getattr(directives_now, "slam_all_items", False)),
                                            "comp_item_plan": item_plan_hud,
                                            "step_guide": step_guide_hud,
                                            "directives": directives_now,
                                        },
                                    )
                                    self.item_hud_signal.emit(advice)

                            # Passive Armory / Anvil Modal Scan (4-slot & 5-slot, planning only, NEVER on Stage 1-1 / Carousel!)
                            cur_phase_arm = self._compute_active_phase()
                            armory_hint = self.riot.read_armory_modal_hint(max_age_s=20.0)
                            log_armory_open = bool(getattr(self.event_stream, "armory_modal_open", False))
                            with self._modal_lock:
                                anvil_until_arm = self._anvil_opened_until
                                arm_supp_until = self._armory_suppress_until
                            anvil_pending = bool(now < anvil_until_arm or armory_hint is True or log_armory_open)
                            if (
                                cur_phase_arm == "planning"
                                and self.state.stage != "1-1"
                                and now >= arm_supp_until
                                and (anvil_pending or (now - last_armory_scan) >= 1.2)
                            ):
                                last_armory_scan = now
                                armory_found = self.item_scanner.scan_armory_modal(win_bgr, eff_win, anvil_pending=anvil_pending)
                                emit_arm_payload: Optional[List[Dict[str, Any]]] = None
                                with self._modal_lock:
                                    commit_now_arm = time.time()
                                    if armory_found:
                                        if commit_now_arm >= self._armory_suppress_until and cap_ts >= self._last_armory_action_ts:
                                            self._latest_armory_items = armory_found
                                            emit_arm_payload = armory_found
                                    elif (
                                        self._latest_armory_items
                                        and cap_ts > (self._anvil_opened_ts + 0.5)
                                        and cap_ts >= self._last_armory_action_ts
                                    ):
                                        self._latest_armory_items = []
                                        emit_arm_payload = []
                                if emit_arm_payload is not None:
                                    self._emit_armory_tags(emit_arm_payload, comp_snap)

                            # Only update arena vision (red_bars, board, bench) when home board AND no bot action/drag in flight!
                            if not self.agent_executor.camera_away and not (
                                was_busy_at_grab or self._action_in_flight or self.controller.is_bot_dragging
                            ):
                                cs_rect = win["combat_scan_rect"]
                                cs_crop = _crop(cs_rect)
                                red_bars: List[Tuple[int, int, int, int]] = []
                                if cs_crop.size > 0:
                                    red_bars = BoardVisionScanner.detect_red_hp_bars(cs_crop, cs_rect[0], cs_rect[1], win["scale"])
                                    pve_planning = self._is_pve_planning_idle_monsters()
                                    # Hysteresis: >=1 red bar enters/holds combat (except idle PvE creeps in confirmed planning);
                                    # >=2 consecutive 0-bar ticks exit combat
                                    if (len(red_bars) >= 1 and not pve_planning) or self.live_pool.phase == "combat":
                                        was_in_combat_e = bool(self.state.in_combat)
                                        self._combat_zero_streak = 0
                                        self.state.update_hud(in_combat=True)
                                        if not was_in_combat_e:
                                            self._round_timer_s = None
                                            self._round_timer_ts = 0.0
                                    else:
                                        self._combat_zero_streak += 1
                                        if pve_planning or self._combat_zero_streak >= 2 or self.live_pool.phase == "planning":
                                            was_in_combat_v = bool(self.state.in_combat)
                                            self.state.update_hud(in_combat=False)
                                            if was_in_combat_v:
                                                exit_now = time.time()
                                                self._last_combat_exit_ts = exit_now
                                                self._round_timer_s = None
                                                self._round_timer_ts = 0.0
                                                orb_supp_v = self._post_combat_orb_suppress_s(self.state.stage)
                                                with self._orb_lock:
                                                    self._orb_vfx_suppress_until = max(
                                                        self._orb_vfx_suppress_until, exit_now + orb_supp_v
                                                    )
                                                    self._orb_prev_frame = []
                                                    self._latest_orbs_xy = []
                                                    self._orb_pending_confirm = False

                                sh_vis_p = True
                                if win.get("xp_btn_rect") and win.get("roll_btn_rect"):
                                    xpb_p = _crop(win["xp_btn_rect"])
                                    rlb_p = _crop(win["roll_btn_rect"])
                                    if xpb_p.size > 0 and rlb_p.size > 0:
                                        sh_vis_p = ShopTemplateScanner.is_shop_hud_visible(xpb_p, rlb_p)

                                bs_rect = win["board_scan_rect"]
                                bs_crop = _crop(bs_rect)
                                occ_hexes: List[Tuple[int, int]] = []
                                g_bars: List[Tuple[int, int, int, int]] = []
                                hex_item_counts: Dict[Tuple[int, int], int] = {}
                                if bs_crop.size > 0:
                                    active_hexes = self._get_active_board_hexes(win)
                                    g_bars = BoardVisionScanner.detect_green_hp_bars(bs_crop, bs_rect[0], bs_rect[1], win["scale"])
                                    bar_item_cnts: Dict[Tuple[int, int, int, int], int] = {
                                        bar_g: int(
                                            BoardVisionScanner.count_items_under_bar(
                                                bs_crop, bar_g[0] - bs_rect[0], bar_g[1] - bs_rect[1], win["scale"]
                                            )
                                        )
                                        for bar_g in g_bars
                                    }
                                    mapped_board = self._map_bars_to_hexes_with_bars_safe(
                                        g_bars, active_hexes, win["scale"], item_counts=bar_item_cnts
                                    )
                                    for rc_b, bar_m in mapped_board:
                                        occ_hexes.append(rc_b)
                                        cnt_it = bar_item_cnts.get(bar_m)
                                        if cnt_it is None:
                                            cnt_it = int(
                                                BoardVisionScanner.count_items_under_bar(
                                                    bs_crop, bar_m[0] - bs_rect[0], bar_m[1] - bs_rect[1], win["scale"]
                                                )
                                            )
                                        hex_item_counts[rc_b] = max(
                                            hex_item_counts.get(rc_b, 0), int(cnt_it)
                                        )
                                    if occ_hexes:
                                        self.detected_board_hexes = occ_hexes
                                        self.board_scan_signal.emit(occ_hexes)

                                    # Planning-only full-arena Loot Orb scan (for Safe Co-Pilot / Shadow Dry-Run HUD)
                                    if (
                                        not self.state.in_combat
                                        and self.live_pool.phase != "carousel"
                                        and not (self.auto_running and self.agent_autoplay_enabled and not self.safe_mode)
                                    ):
                                        orb_rect_p = win.get("orb_scan_rect") or bs_rect
                                        orb_crop_p = _crop(orb_rect_p)
                                        sh_crop_p = _crop(win["shop_rect"]) if win.get("shop_rect") else None
                                        sell_ban_p = bool(
                                            sh_crop_p is not None
                                            and sh_crop_p.size > 0
                                            and ShopTemplateScanner.is_sell_banner(sh_crop_p)
                                        )
                                        if orb_crop_p.size > 0:
                                            self._scan_live_orbs_now(
                                                win,
                                                self._compute_active_phase(),
                                                shop_hud_visible=sh_vis_p,
                                                sell_banner_active=sell_ban_p,
                                                orb_crop_bgr=orb_crop_p,
                                            )
                                    elif self.state.in_combat or self.live_pool.phase == "carousel":
                                        with self._orb_lock:
                                            self._orb_prev_frame = []
                                            self._latest_orbs_xy = []
                                            self._orb_pending_confirm = False

                                bcs_rect = win.get("bench_scan_rect")
                                occ_bench: List[int] = []
                                if bcs_rect:
                                    bcs_crop = _crop(bcs_rect)
                                    if bcs_crop.size > 0:
                                        b_bars = BoardVisionScanner.detect_green_hp_bars(bcs_crop, bcs_rect[0], bcs_rect[1], win["scale"])
                                        occ_bench = BoardVisionScanner.map_bars_to_bench(b_bars, win["bench_slots"], win["scale"])

                                # Sync live board & bench into TFTGameStateTracker (skip during action/drag, post-combat/post-carousel return, modals, zoom, or hidden Shop HUD!)
                                now_sync = time.time()
                                _car_ret_sync = getattr(self.event_stream, "is_carousel_returning", False)
                                is_car_ret_sync = bool(_car_ret_sync() if callable(_car_ret_sync) else _car_ret_sync)
                                with self._modal_lock:
                                    modal_open_sync = bool(
                                        self._latest_aug_titles
                                        or self._latest_armory_items
                                        or now_sync < self._anvil_opened_until
                                    )
                                if (
                                    not (self._action_in_flight or self.controller.is_bot_dragging)
                                    and (now_sync - self._last_combat_exit_ts) >= 2.2
                                    and (now_sync - self._last_carousel_exit_ts) >= 3.2
                                    and not is_car_ret_sync
                                    and not bool(getattr(self.event_stream, "augment_modal_open", False))
                                    and not bool(getattr(self.event_stream, "armory_modal_open", False))
                                    and not modal_open_sync
                                    and now_sync >= float(getattr(self.event_stream, "encounter_zoom_until", 0.0) or 0.0)
                                    and sh_vis_p
                                ):
                                    eog_units: List[Dict[str, Any]] = []
                                    if not self.live_pool.is_match_finished:
                                        me_pl = next((pl for pl in players_snap if pl.is_me), None)
                                        if me_pl is not None:
                                            eog_units = list(me_pl.units)
                                    champ_roles = {k: ch.role for k, ch in self.db.champions.items()}
                                    frontline_keys: set[str] = set()
                                    for k_ch, ch_info in self.db.champions.items():
                                        if is_frontline_champ is not None:
                                            if is_frontline_champ(k_ch, self.db):
                                                frontline_keys.add(k_ch)
                                        else:
                                            if ch_info.role in ("tank", "bruiser") or any(
                                                tok in strip_accents(tr).lower()
                                                for tr in (ch_info.traits or [])
                                                for tok in (
                                                    "ve si", "bodyguard", "dung si", "dau si", "bruiser",
                                                    "guardian", "sentinel", "warden", "bastion", "vanguard",
                                                    "juggernaut", "behemoth", "protector", "ho ve",
                                                    "khuay dong", "mosher", "do te", "slayer", "ngoai dao", "edgelord",
                                                )
                                            ):
                                                frontline_keys.add(k_ch)
                                    try:
                                        self.state.sync_live_board_and_bench(
                                            occ_hexes,
                                            eog_units,
                                            occ_bench,
                                            champ_roles,
                                            capture_ts=cap_ts,
                                            eog_version=self.live_pool.game_length_s if eog_units else None,
                                            hex_item_counts=hex_item_counts,
                                            frontline_keys=frontline_keys,
                                            raw_green_bar_count=len(g_bars),
                                            eog_mtime=self.live_pool._eog_mtime,
                                        )
                                    except TypeError:
                                        try:
                                            self.state.sync_live_board_and_bench(
                                                occ_hexes,
                                                eog_units,
                                                occ_bench,
                                                champ_roles,
                                                capture_ts=cap_ts,
                                                eog_version=self.live_pool.game_length_s if eog_units else None,
                                                hex_item_counts=hex_item_counts,
                                                frontline_keys=frontline_keys,
                                            )
                                        except TypeError:
                                            self.state.sync_live_board_and_bench(
                                                occ_hexes,
                                                eog_units,
                                                occ_bench,
                                                champ_roles,
                                                capture_ts=cap_ts,
                                                eog_version=self.live_pool.game_length_s if eog_units else None,
                                            )

                    # Decoupled Augment Modal Scan (Path A 0.35s TFT.log burst / Path B 2.0s visual 2-frame gate)
                    if win.get("found") and is_fg:
                        if self._should_probe_augments(now):
                            aug_bgr = frame_bgr_cache
                            aug_cap_ts = frame_bgr_cap_ts
                            if aug_bgr is None:
                                aug_cap_ts = time.time()
                                aug_bgr = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                            if aug_bgr is not None:
                                self._scan_and_emit_augments(
                                    aug_bgr, eff_win, comp_snap, now=time.time(), force=False, cap_ts=aug_cap_ts
                                )
                        else:
                            with self._modal_lock:
                                has_aug_p = self._latest_aug_payload is not None
                                has_arm_p = bool(self._latest_armory_items)
                            if has_aug_p and (
                                self._compute_active_phase() != "planning"
                                or self.agent_executor.camera_away
                                or has_arm_p
                            ):
                                self._clear_augment_state(force_emit=False)

                    # Passive Shadow Dry-Run HUD emit (including live Carousel intercept arrows in Safe Co-Pilot Mode!)
                    shadow_plan_interval = 0.20 if (cur_phase_lt == "carousel" and self.shadow_hud_enabled) else 0.85
                    if (self.shadow_hud_enabled or self.agent_autoplay_enabled) and (now - last_plan_ts) >= shadow_plan_interval:
                        if not (self.agent_autoplay_enabled and not self.safe_mode and is_fg):
                            last_plan_ts = now
                            if win.get("found") and is_fg:
                                phase = self._compute_active_phase()
                                if phase == "carousel" and self.shadow_hud_enabled:
                                    c_rect_lt = eff_win.get("carousel_arena_rect") or win.get("carousel_arena_rect")
                                    if c_rect_lt and len(c_rect_lt) == 4:
                                        c_origin_lt = (int(c_rect_lt[0]), int(c_rect_lt[1]))
                                        c_bgr_lt = grab_region_bgr(c_rect_lt, reject_black=True)
                                    else:
                                        c_origin_lt = (int(win["left"]), int(win["top"]))
                                        c_bgr_lt = frame_bgr_cache
                                        if c_bgr_lt is None:
                                            c_bgr_lt = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                                    self._latest_carousel_ctx = self._scan_carousel_context(
                                        c_bgr_lt, eff_win, comp_snap, arena_origin=c_origin_lt
                                    )
                                elif phase != "carousel":
                                    if self._carousel_active_start_ts > 0.0:
                                        self._reset_carousel_runtime()
                                    else:
                                        self._latest_carousel_ctx = None
                                planned, _ = self._plan_with_context(eff_win, phase)
                                self._latest_agent_plan = planned
                                if self.shadow_hud_enabled:
                                    self.shadow_plan_signal.emit({
                                        "window": eff_win,
                                        "actions": planned,
                                        "phase": phase,
                                        "safe_mode": self.safe_mode,
                                        "foreground": True,
                                    })
                            elif self.shadow_hud_enabled:
                                self.shadow_plan_signal.emit({
                                    "window": eff_win,
                                    "actions": [],
                                    "phase": "planning",
                                    "safe_mode": self.safe_mode,
                                    "foreground": False,
                                })

                    # Safe Co-Pilot Mode Qwen3 Strategic Advisor (throttled >= 4.0s; Auto-Buy loop sleeps in Safe Mode!)
                    if (
                        self.safe_mode
                        and self.llm_advisor.enabled
                        and bool(getattr(self.event_stream, "in_match", False))
                        and not self.state.in_combat
                        and (now - last_qwen_safe_ts) >= 4.0
                    ):
                        last_qwen_safe_ts = now
                        self.llm_advisor.request_plan_async(
                            self.state,
                            on_done=lambda p: self.emit_log(
                                f"🧠 [Qwen3 {self.llm_advisor.last_latency_ms}ms] Kế hoạch: {str(p.get('action', 'save')).upper()} "
                                f"{('• Carry: ' + str(p['carry'])) if p.get('carry') else ''} {p.get('note', '')}"
                            ),
                        )

                    # Update top 3 S-Tier 1-click comps every 4s (read bench_comps from live state snapshot!)
                    if (now - last_s_tier_ts) >= 4.0 and self.db.comps:
                        last_s_tier_ts = now
                        st_s_tier = self.state.to_dict()
                        bench_comps_live = [
                            normalize_item_key(it.get("key", ""))
                            for it in (st_s_tier.get("item_bench") or [])
                            if it.get("is_component") or normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
                        ]
                        top3 = self.comp_selector.suggest_top_s_tier(
                            bench_components=bench_comps_live,
                            owned_champs=own_board_keys,
                            equipped_counts=self._get_equipped_counts_snapshot(),
                            picked_augments=self._get_augments_snapshot(),
                            live_players=players_snap,
                        )
                        self.s_tier_signal.emit(top3)

                    # Auto-Flex Comp Pivot when contested (>=2 enemies) & uncommitted (planning only, Stage 2-1..3-5, max 2 pivots)
                    st_pair_piv = parse_stage(self.state.stage)
                    if (
                        self.flex_enabled
                        and self._compute_active_phase() == "planning"
                        and st_pair_piv is not None
                        and (2, 1) <= st_pair_piv <= (3, 5)
                        and not self.live_pool.is_match_finished
                        and comp_snap is not None
                        and self._pivots_used < 2
                        and players_snap
                        and (now - last_pivot_ts) >= 6.0
                    ):
                        last_pivot_ts = now
                        pivot = self.comp_selector.find_auto_pivot(
                            comp_snap,
                            players_snap,
                            self.state.to_dict(),
                            self.state.stage,
                            pivots_used=self._pivots_used,
                        )
                        if pivot is not None:
                            new_comp, reason = pivot
                            did_pivot = False
                            pivot_num = 0
                            with self._targets_lock:
                                if self.active_comp is comp_snap and self._pivots_used < 2:
                                    self._pivots_used += 1
                                    pivot_num = self._pivots_used
                                    did_pivot = True
                            if did_pivot:
                                self.apply_pivoted_comp(
                                    new_comp,
                                    reason=f"Auto-Flex Pivot #{pivot_num}: {reason}",
                                )
                                targets_snap, comp_snap = self._get_targets_snapshot()

                    # Emit Pool & Win-Chance HUD snapshot
                    summary = self.live_pool.get_live_summary(
                        level=self.current_level,
                        gold=self.current_gold or 0,
                        hp=self.state.hp,
                        target_comp=comp_snap,
                    )
                    self._overall_win_chance = float(summary.get("overall_win_chance", 50.0))
                    odds = self.live_pool.calc_targets_roll_odds(self.current_level, targets_snap)
                    summary["roll_odds"] = odds
                    summary["window"] = eff_win
                    summary["foreground"] = is_fg
                    summary["target_champs"] = list(targets_snap)
                    summary["shop_badges"] = [
                        self.live_pool.get_pool_info(ck) if ck else None
                        for ck in self._last_shop_keys
                    ]
                    with self.state._lock:
                        summary["opening_encounter"] = self.state.opening_encounter
                        summary["streak"] = self.state.streak
                        summary["unlocked_champs"] = list(self.state.unlocked_champs)
                    self.pool_hud_signal.emit(summary)

                except Exception as exc:
                    if (time.time() - self._last_tracker_err_ts) >= 10.0:
                        self._last_tracker_err_ts = time.time()
                        self.emit_log(f"⚠️ Luồng quan sát tự phục hồi: {exc}")

                if not self.roi.last_window.get("found"):
                    sleep_lt = 0.75
                elif (
                    self.dnd_mode
                    and not (self._last_fg_pair and self._last_fg_pair[0])
                    and self._fg_loss_streak == 0
                    and (time.time() - self._last_tft_fg_ts) >= 0.90
                ):
                    sleep_lt = 0.60
                elif self.shadow_hud_enabled and self._compute_active_phase() == "carousel":
                    sleep_lt = 0.12
                else:
                    sleep_lt = 0.20
                if self._stop_event.wait(sleep_lt):
                    break
        finally:
            close_mss()

    # ---- Worker Thread 3: Riot Client Gameflow & Auto-Accept ----
    def _riot_gameflow_loop(self) -> None:
        last_phase: Optional[str] = None
        last_accept_ts = 0.0

        try:
            while not self._stop_event.is_set():
                phase_for_sleep: Optional[str] = None
                try:
                    riot_id, client_name = self.riot.get_player_identity()
                    if hasattr(self.live_pool, "set_local_identity"):
                        self.live_pool.set_local_identity(riot_id, getattr(self.riot, "puuid", ""))
                    phase = self.riot.get_gameflow_phase()
                    # NEVER override confirmed 'Lobby' / 'WaitingForStats' from TFT.log back into 'InProgress'!
                    # Only use _eog_mtime fallback when phase is unknown (None/'None') AND event_stream.in_match is True.
                    win_gf = self.roi.last_window if self.roi.last_window.get("found") else self.roi.find_tft_window()
                    tft_running = bool(win_gf.get("found") or is_tft_standalone_running())
                    if (
                        phase in (None, "None")
                        and bool(getattr(self.event_stream, "in_match", False))
                        and not self.live_pool.is_match_finished
                        and self.live_pool.game_length_s > 0
                        and self.live_pool._eog_mtime > 0
                    ):
                        if (time.time() - self.live_pool._eog_mtime) < 95.0 and tft_running:
                            phase = "InProgress"
                    phase_for_sleep = phase

                    phase_labels = {
                        None: "⚪ Client TFT/LMHT: Chưa chạy",
                        "None": "🟢 Sảnh chờ (Riot Client)",
                        "Lobby": f"🟢 Sảnh chờ ({client_name or 'TFT'})",
                        "Matchmaking": "🔍 Đang tìm trận...",
                        "ReadyCheck": "🔔 CÓ TRẬN! Sẵn sàng chấp nhận...",
                        "ChampSelect": "⚔️ Đang chọn / Tải trận",
                        "InProgress": f"🎮 Đang trong trận ({client_name or 'TFT'})",
                        "WaitingForStats": "🏆 Hết trận / Bảng tổng kết",
                    }
                    if self.safe_mode:
                        # C11-part3: ZERO OpenProcess / PostMessageW probing of TFTClient in Safe Co-Pilot Mode!
                        uipi_mismatch, uipi_msg = False, ""
                    else:
                        tft_hwnd = int(win_gf.get("hwnd", 0) or 0)
                        riot_uipi_fn = getattr(self.riot, "check_uipi_elevation_mismatch", None)
                        if callable(riot_uipi_fn):
                            uipi_mismatch, uipi_msg = _call_compat(
                                riot_uipi_fn,
                                (),
                                {},
                                {"tft_hwnd": tft_hwnd, "safe_mode": False},
                            )
                        else:
                            uipi_mismatch, uipi_msg = _call_compat(
                                check_uipi_elevation_mismatch,
                                (),
                                {},
                                {"tft_hwnd": tft_hwnd, "safe_mode": False},
                            )
                    if self.riot.check_teamplanner_saved_event():
                        self.teamplanner_changed_signal.emit()

                    status_text = phase_labels.get(phase, f"🟢 {phase}")
                    self.riot_status_signal.emit({
                        "riot_id": riot_id or "Chưa mở",
                        "client": client_name,
                        "phase": phase,
                        "status_text": status_text,
                        "uipi_mismatch": uipi_mismatch,
                        "uipi_msg": uipi_msg,
                    })

                    # Auto Accept Ready Check (strictly disabled in Safe Co-Pilot mode; requires TFT foreground & user idle!)
                    if not self.safe_mode and self.cfg.auto_accept and phase == "ReadyCheck" and (time.time() - last_accept_ts) > 2.5:
                        if self.riot.accept_ready_check_lcu():
                            last_accept_ts = time.time()
                            self.emit_log("🎯 Tự động chấp nhận trận đấu thành công (LCU)!")
                        else:
                            win = self.roi.find_tft_window()
                            if win.get("found") and self.roi.is_tft_foreground() and not self.controller.is_user_busy():
                                img = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                                pt = BoardVisionScanner.detect_accept_button(img, win["left"], win["top"]) if img is not None else None
                                if pt is not None and self.controller.left_click(pt[0], pt[1]):
                                    last_accept_ts = time.time()
                                    self.emit_log("🎯 Phát hiện nút Chấp Nhận (TFT Standalone) — Đã bấm!")

                    # Auto Toggle Bot & Full Match Lifecycle Reset on Match Start / End (minimize & mid-match launch safe!)
                    if phase == "InProgress":
                        self._lobby_exit_streak = 0
                    if phase != last_phase:
                        if phase == "InProgress":
                            # Skip resetting if TFT.log match_start already reset within 180s OR event_stream.in_match has active state!
                            with self.state._lock:
                                state_active = bool(
                                    self.state.board
                                    or self.state.bench
                                    or self.state.stage not in ("", "1-1")
                                )
                            es_has_active = bool(
                                getattr(self.event_stream, "in_match", False)
                                and (
                                    self.event_stream.phase != "unknown"
                                    or bool(self.event_stream.purchased_counts)
                                    or bool(self.event_stream.opening_encounter)
                                    or state_active
                                )
                            )
                            now_gf = time.time()
                            if (
                                last_phase is not None
                                and (now_gf - self._last_match_reset_ts) >= 180.0
                                and not es_has_active
                            ):
                                self.reset_match_state()
                                self._last_match_reset_ts = now_gf
                            did_auto_start = False
                            with self._toggle_lock:
                                if not self.safe_mode and self.cfg.auto_match_toggle and not self.auto_running:
                                    getattr(self.controller, "clear_abort", lambda: None)()
                                    self.auto_running = True
                                    self.agent_autoplay_enabled = True
                                    self.agent_executor.shadow_only = False
                                    self.orb_pickup_enabled = bool(self.cfg.auto_orb_pickup)
                                    did_auto_start = True
                            if did_auto_start:
                                self._ensure_autoplay_targets()
                                self.emit_log("🚀 Vào trận đấu — Tự động bật Autoplay Agent (26 thao tác)!")
                                self._emit_status()
                            last_phase = phase
                        elif phase in ("WaitingForStats", "Lobby") and last_phase == "InProgress":
                            # Require explicit WaitingForStats/finished OR 3 consecutive Lobby polls (~6s) so minimize/log-burst never wipes match!
                            if phase == "WaitingForStats" or self.live_pool.is_match_finished:
                                self._lobby_exit_streak = 3
                            else:
                                self._lobby_exit_streak += 1
                            if self._lobby_exit_streak >= 3:
                                with self._toggle_lock:
                                    was_active = (
                                        self.auto_running
                                        or self.xa_running
                                        or self.agent_autoplay_enabled
                                        or self.orb_pickup_enabled
                                    )
                                    self.auto_running = False
                                    self.xa_running = False
                                    self._auto_started_by_xa = False
                                    self.orb_pickup_enabled = False
                                    self.agent_autoplay_enabled = False
                                    self.agent_executor.shadow_only = True
                                self.reset_match_state()
                                self._last_match_reset_ts = 0.0
                                if was_active:
                                    self.emit_log("🏁 Kết thúc trận — Tự động dừng Autoplay & đặt lại trạng thái cho ván mới!")
                                    self._emit_status()
                                last_phase = phase
                        else:
                            last_phase = phase
                except Exception as exc:
                    if (time.time() - self._last_riot_err_ts) >= 15.0:
                        self._last_riot_err_ts = time.time()
                        self.emit_log(f"⚠️ Luồng Riot Client tự phục hồi: {exc}")

                if self._stop_event.wait(0.5 if phase_for_sleep in ("Matchmaking", "ReadyCheck") else 2.0):
                    break
        finally:
            close_mss()
