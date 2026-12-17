"""Multi-threaded BotRunner coordinator: Hotkeys, Auto-Buy/Roll/RollDown, 30FPS Pool Tracker, Scout7, Auto-Accept."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import keyboard
import numpy as np
from PySide6.QtCore import QObject, Signal

from ..agent import PLANNING_ONLY_ACTIONS, ActionType, AgentAction, ClosedLoopExecutor, SetOfMarksGrounder, TacticalFSMPlanner
from ..config import BotConfig
from ..data.event_stream import TFTLogEventStream
from ..data.game_constants import BASE_COMPONENTS_VI, normalize_champ_key, normalize_item_key
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..data.riot_client import RiotClientBridge, check_uipi_elevation_mismatch, is_tft_standalone_running
from ..vision.auto_roi import TFTAutoROI
from ..vision.capture import close_mss, grab_region_bgr
from ..vision.live_pool import TFTLivePoolTracker
from ..vision.ocr import TFTOcrEngine
from ..vision.scanners import BoardVisionScanner, ItemBenchScanner, ShopTemplateScanner
from .controller import TFTActionController, is_any_mouse_button_held, is_left_mouse_held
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
    from ..vision.scanners import AugmentModalScanner
except ImportError:
    AugmentModalScanner = None  # type: ignore[assignment,misc]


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
        self._event_stream_bootstrapped: bool = False
        self._recent_bot_buys: Dict[str, float] = {}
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
        self.llm_advisor = QwenLLMAdvisor(log_cb=self.emit_log)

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
        )

        # Runtime state flags — NEVER arm live Autoplay on cold start (requires explicit F2 / UI toggle!)
        self._stop_event = threading.Event()
        self._targets_lock = threading.RLock()
        self.safe_mode = bool(cfg.safe_copilot_mode)
        self.shadow_hud_enabled = bool(cfg.agent_shadow_hud)
        self.agent_autoplay_enabled = False
        self.agent_executor.shadow_only = True
        self.auto_running = False
        self.xa_running = False
        self.auto_roll = False if self.safe_mode else cfg.auto_roll_eco
        self.orb_pickup_enabled = False if self.safe_mode else cfg.auto_orb_pickup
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
        self._auto_started_by_xa: bool = False
        self._lobby_exit_streak: int = 0
        self._round_timer_s: Optional[int] = None
        self._overall_win_chance: float = 50.0
        self._pivots_used: int = 0
        self._last_fg_pair: Optional[Tuple[bool, bool]] = None
        self._tft_regained_fg_ts: float = 0.0
        self._latest_orbs_xy: List[Tuple[int, int]] = []
        self._orb_prev_frame: List[Tuple[int, int]] = []
        self._orb_click_counts: Dict[Tuple[int, int], int] = {}
        self._orb_suppress_until: Dict[Tuple[int, int], float] = {}
        self._orb_blacklist: List[Tuple[int, int]] = []
        self._aug_suppress_until: float = 0.0
        self._combat_zero_streak: int = 0
        self._last_gold_ok_ts: float = 0.0
        self._last_tracker_err_ts: float = 0.0
        self._last_riot_err_ts: float = 0.0

        self.target_champs: List[str] = []
        self.active_comp: Optional[MetaComp] = None
        self.current_gold: Optional[int] = None
        self.current_level: int = 1
        self.detected_board_hexes: List[Tuple[int, int]] = []
        self._last_shop_keys: List[Optional[str]] = [None] * 5
        self._registered_hotkeys: List[Any] = []

    def emit_log(self, msg: str) -> None:
        self.log_signal.emit(msg)

    def reset_match_state(self) -> None:
        """Reset all per-match memory cleanly between games."""
        self.live_pool.reset_match()
        self.state.reset()
        self.agent_executor.reset()
        with self._event_lock:
            self.event_stream.reset_match_telemetry()
            self._recent_bot_buys.clear()
            self._event_stream_bootstrapped = False
        self._latest_agent_plan = []
        self._latest_aug_titles = []
        self._latest_aug_scan = None
        self._latest_aug_payload = None
        self._last_aug_sig = ""
        self._aug_confirm_sig = ""
        self._aug_confirm_streak = 0
        self._last_aug_scan_ts = 0.0
        self._latest_armory_items = []
        self._anvil_opened_ts = 0.0
        self._anvil_opened_until = 0.0
        self._armory_suppress_until = 0.0
        self._last_armory_sig = ""
        self._latest_carousel_ctx = None
        self._carousel_prev_tac = None
        self._carousel_barrier_until = 0.0
        self._carousel_clicked_since_tac = False
        self._lobby_exit_streak = 0
        self._round_timer_s = None
        self._overall_win_chance = 50.0
        self._pivots_used = 0
        self._latest_orbs_xy = []
        self._orb_prev_frame = []
        self._orb_click_counts.clear()
        self._orb_suppress_until.clear()
        self._orb_blacklist.clear()
        self._aug_suppress_until = 0.0
        self._combat_zero_streak = 0
        self._last_gold_ok_ts = 0.0
        self.current_gold = None
        self.current_level = 1
        self.mirror_flipped = False
        self.detected_board_hexes = []
        self._last_shop_keys = [None] * 5
        self.augment_hud_signal.emit([])
        self.armory_hud_signal.emit([])

    def reload_vision_templates(self) -> Tuple[int, int]:
        self.shop_scanner.set_champion_metadata(self.db.champions)
        n_champ = self.shop_scanner.load_templates()
        n_item = self.item_scanner.load_icons()
        return n_champ, n_item

    def _get_targets_snapshot(self) -> Tuple[List[str], Optional[MetaComp]]:
        with self._targets_lock:
            return list(self.target_champs), self.active_comp

    def _remove_target_champ(self, ck: str) -> None:
        with self._targets_lock:
            if ck in self.target_champs:
                self.target_champs = [c for c in self.target_champs if c != ck]
                with self.state._lock:
                    self.state.target_champs = list(self.target_champs)

    def set_targets(self, champs: List[str], comp: Optional[MetaComp] = None) -> None:
        clean = [normalize_champ_key(c) for c in champs if c]
        with self._targets_lock:
            self.target_champs = clean
            self.active_comp = comp
        with self.state._lock:
            self.state.target_champs = list(clean)
            self.state.target_comp_title = comp.title if comp else "Đội hình tự chọn"
        self.refresh_ghost_board()

    def refresh_ghost_board(self) -> None:
        if not self.active_comp:
            self.ghost_board_signal.emit({})
            return
        layout = build_counter_positioning(
            self.active_comp,
            self.db,
            mirror_side=self.mirror_flipped,
            enemy_side=self.enemy_carry_side,
        )
        display_map = {
            rc: (self.db.champions[ck].name if ck in self.db.champions else ck.title())
            for rc, ck in layout.items()
        }
        self.ghost_board_signal.emit(display_map)

    # ---- Safe Co-Pilot Mode Hard Lock ----
    def set_safe_copilot_mode(self, enabled: bool) -> None:
        self.safe_mode = bool(enabled)
        self.cfg.safe_copilot_mode = self.safe_mode
        self.controller.safe_mode = self.safe_mode
        if self.safe_mode:
            self.auto_running = False
            self.xa_running = False
            self.auto_roll = False
            self.orb_pickup_enabled = False
            self.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            self.emit_log("🛡️ Đã BẬT Safe Co-Pilot Mode: khóa cứng 100% chuột/phím tự động (Shadow HUD chỉ vẽ mũi tên gợi ý).")
        else:
            self.emit_log("⚠️ Đã TẮT Safe Co-Pilot Mode: mở khóa các phím Auto & Computer-Use Agent. Lưu ý rủi ro điều khoản Riot.")
        self.cfg.save()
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

    # ---- Global Hotkeys (Foreground-Scoped in DND Mode & Non-Blocking Hook Dispatch) ----
    def _guarded_hotkey(
        self,
        fn: Callable[[], None],
        global_stop_when: Optional[Callable[[], bool]] = None,
    ) -> Callable[[], None]:
        def _wrapped() -> None:
            if self.dnd_mode:
                if global_stop_when is not None and global_stop_when():
                    threading.Thread(target=fn, daemon=True).start()
                    return
                if not self.roi.is_tft_or_app_foreground():
                    return
            # Dispatch off WH_KEYBOARD_LL hook thread so cfg.save()/locks return <1ms without OS hook stall
            threading.Thread(target=fn, daemon=True).start()
        return _wrapped

    def register_hotkeys(self) -> None:
        self.unregister_hotkeys()
        mapping = [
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
                (self.cfg.hotkey_roll, self._guarded_hotkey(self.toggle_roll)),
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
        for h in self._registered_hotkeys:
            try:
                keyboard.remove_hotkey(h)
            except Exception:
                pass
        self._registered_hotkeys.clear()

    def _ensure_autoplay_targets(self) -> None:
        """Auto-pick the closest MetaTFT comp matching current board (or top S-Tier) if user hasn't picked a comp yet."""
        if self.target_champs or not self.db.comps:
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
    def toggle_auto(self) -> None:
        if self.safe_mode:
            self.auto_running = False
            self.xa_running = False
            self.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Auto mua (F2). Tắt Safe Co-Pilot nếu muốn mở khóa.")
            self._emit_status()
            return
        self.auto_running = not self.auto_running
        if not self.auto_running:
            self.xa_running = False
            self.agent_autoplay_enabled = False
            self.cfg.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            self.cfg.save()
            self.emit_log("⏹️ Autoplay đã dừng.")
        else:
            self._ensure_autoplay_targets()
            self.agent_autoplay_enabled = True
            self.agent_executor.shadow_only = False
            self.emit_log(
                f"▶️ Đã BẬT Autoplay Computer-Use (26 thao tác • {len(self.target_champs)} tướng mục tiêu). "
                "Click vào cửa sổ TFT để Agent bắt đầu!"
            )
        self._emit_status()

    def _stop_xa_cleanly(self, log_msg: str) -> None:
        self.xa_running = False
        if self._auto_started_by_xa and not self.agent_autoplay_enabled:
            self.auto_running = False
        self._auto_started_by_xa = False
        self.emit_log(log_msg)

    def toggle_xa(self) -> None:
        if self.safe_mode:
            self.xa_running = False
            self._auto_started_by_xa = False
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Xả Vàng (F3).")
            self._emit_status()
            return
        self.xa_running = not self.xa_running
        if self.xa_running:
            self._auto_started_by_xa = not self.auto_running
            self.auto_running = True
            # Warn if all target champs have 0% odds at current level
            odds = self.live_pool.calc_targets_roll_odds(self.current_level, self.target_champs)
            if self.target_champs and odds["hit_any_pct"] <= 0.0:
                self.emit_log(f"⚠️ CẢNH BÁO CẤP ĐỘ (Lv{self.current_level}): 0% tỉ lệ ra tướng mục tiêu!")
            self.emit_log("🔥 ĐÃ BẬT XẢ VÀNG (F3): bỏ qua mốc ECO, tự dừng khi bắt tướng thất bại 3 lần.")
        else:
            self._stop_xa_cleanly("🛑 ĐÃ TẮT XẢ VÀNG.")
        self._emit_status()

    def toggle_roll(self) -> None:
        if self.safe_mode:
            self.auto_roll = False
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Tự động Roll (F4).")
            self._emit_status()
            return
        self.auto_roll = not self.auto_roll
        self.cfg.auto_roll_eco = self.auto_roll
        self.cfg.save()
        self.emit_log(f"🎲 Tự động Roll ECO (>{self.cfg.eco_threshold}v): {'BẬT' if self.auto_roll else 'TẮT'}.")
        self._emit_status()

    def toggle_orb_pickup(self) -> None:
        if self.safe_mode:
            self.orb_pickup_enabled = False
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Tự nhặt bóng vật phẩm.")
            self._emit_status()
            return
        self.orb_pickup_enabled = not self.orb_pickup_enabled
        self.cfg.auto_orb_pickup = self.orb_pickup_enabled
        self.cfg.save()
        if self.orb_pickup_enabled:
            self.emit_log("✨ BẬT NHẶT ĐỒ: Tự nhặt bóng vật phẩm & xu vàng (giữ chuột trái để nhường tay).")
        else:
            self.emit_log("⏹️ TẮT NHẶT ĐỒ (vẫn giữ gợi ý Lõi & Mốc lên cấp trên Overlay).")
        self._emit_status()

    def toggle_flex(self) -> None:
        self.flex_enabled = not self.flex_enabled
        self.cfg.auto_flex_comp = self.flex_enabled
        self.cfg.save()
        self.emit_log(f"🎯 FLEX BÀI TỰ ĐỘNG: {'BẬT' if self.flex_enabled else 'TẮT'}.")
        self._emit_status()

    def toggle_qwen(self) -> None:
        if not self.llm_advisor.enabled:
            ok, detail = self.llm_advisor.initialize()
            self.llm_advisor.enabled = ok
            self.cfg.qwen_enabled = ok
            if ok:
                self.emit_log(f"🧠 Đã BẬT Qwen3 AI cục bộ ({detail}).")
            else:
                self.emit_log(f"ℹ️ {detail}")
        else:
            self.llm_advisor.enabled = False
            self.cfg.qwen_enabled = False
            self.emit_log("⏹️ Đã TẮT cố vấn chiến thuật Qwen3 (chạy thuần Rule + MetaTFT).")
        self._emit_status()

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

    def toggle_agent_autoplay(self) -> None:
        if self.safe_mode:
            self.agent_autoplay_enabled = False
            self.agent_executor.shadow_only = True
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — Agent chỉ chạy chế độ Shadow Dry-Run (0 click). Tắt Safe Mode nếu muốn chạy Auto Agent.")
            self._emit_status()
            return
        self.agent_autoplay_enabled = not self.agent_autoplay_enabled
        self.cfg.agent_autoplay_enabled = False  # Never auto-arm live clicks on cold restart!
        self.agent_executor.shadow_only = not self.agent_autoplay_enabled
        if self.agent_autoplay_enabled:
            self.auto_running = True
            self._ensure_autoplay_targets()
            self.emit_log("🤖 Đã BẬT Computer-Use Auto Agent (26 thao tác, xác minh sau hành động & Anti-Loop 5s).")
        else:
            self.auto_running = False
            self.emit_log("⏹️ Đã TẮT Computer-Use Auto Agent (chuyển về Shadow Dry-Run).")
        self.cfg.save()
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
                swaps = self.controller.mirror_board_units(occupied, board_hexes)
                self.state.mirror_board_state()
                self.mirror_flipped = not self.mirror_flipped
                self.refresh_ghost_board()
                self.emit_log(f"🔄 Đảo bài tự động (F10): Đã đảo {swaps} cặp tướng trái ⇄ phải!")
            finally:
                close_mss()

        threading.Thread(target=_worker, daemon=True).start()

    def trigger_scout_7(self) -> None:
        """Run 2-phase live lobby Scout 7 Houses report (instant from TFTEoGStats + optional board scan)."""
        def _worker() -> None:
            try:
                self.emit_log("🔭 Đang quét nhanh 7 nhà đối thủ...")
                targets_snap, comp_snap = self._get_targets_snapshot()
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
                                for bx, by, bw, bh in red_bars:
                                    mapped = BoardVisionScanner.map_bars_to_hexes([(bx, by, bw, bh)], hexes, win["scale"])
                                    if mapped:
                                        cnt = BoardVisionScanner.count_items_under_bar(
                                            frame, bx - scan_rect[0], by - scan_rect[1], win["scale"]
                                        )
                                        hex_items[mapped[0]] = max(hex_items.get(mapped[0], 0), max(1, cnt))
                                s_i, _, _ = BoardVisionScanner.compute_carry_side(hex_items)
                                if s_i in side_votes:
                                    side_votes[s_i] += 1
                    finally:
                        self.controller.return_home_board()
                        self.agent_executor.camera_away = False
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
                close_mss()

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Helpers ----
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
        if need_bootstrap:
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
            return
        now = time.time()
        for ev in events:
            k = ev.kind
            d = ev.data
            if k == "match_start":
                with self.state._lock:
                    self.state.opening_encounter = ""
                    self.state.unlocked_champs.clear()
                self._recent_bot_buys.clear()
                self.state.update_hud(streak=0, in_combat=False)
                self.live_pool.apply_log_phase("planning")
                self.emit_log("🏁 [Sự kiện TFT.log] Đã vào trận đấu mới — bắt đầu theo dõi sự kiện thời gian thực!")
            elif k == "match_end":
                self.state.update_hud(in_combat=False)
                self.live_pool.apply_log_phase("planning")
                if d.get("victory"):
                    self.emit_log("🏆 [Sự kiện TFT.log] Chiến thắng TOP 1 — kết thúc trận đấu!")
                else:
                    self.emit_log("🏁 [Sự kiện TFT.log] Kết thúc trận đấu.")
            elif k == "phase_change":
                ph = str(d.get("phase") or "")
                self.live_pool.apply_log_phase(ph)
                if ph == "combat":
                    self._combat_zero_streak = 0
                    self.state.update_hud(in_combat=True)
                elif ph == "planning":
                    st_val = d.get("streak")
                    self.state.update_hud(in_combat=False, streak=st_val if st_val is not None else None)
                elif ph == "carousel":
                    self.state.update_hud(in_combat=False)
                    self.emit_log("🎠 [Sự kiện TFT.log] Bắt đầu vòng Đi Chợ — khóa Shop & chuyển sang điều hướng vòng tròn!")
            elif k == "unit_purchase":
                ck = str(d.get("champ_key") or "")
                if ck:
                    # Deduplicate bot's own recent BUY_SHOP; sync human manual purchases immediately (0 'unknown' bench units!)
                    if (now - self._recent_bot_buys.get(ck, 0.0)) > 2.5:
                        self.state.record_buy(ck)
                        self.live_pool.record_midround_buy(ck)
            elif k == "unit_star_up":
                ck = str(d.get("champ_key") or "")
                star = int(d.get("star") or 2)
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
            elif k == "player_afk":
                self.live_pool.apply_afk_event(str(d.get("player") or ""), bool(d.get("is_afk")))
            elif k == "augment_open":
                self.agent_executor.rerolled_aug_slots.clear()
                self.agent_executor._reroll_fail_slots.clear()
                self._aug_suppress_until = 0.0
                self._last_aug_sig = ""
                self._aug_confirm_sig = ""
                self._aug_confirm_streak = 0
                self._last_aug_scan_ts = 0.0
                self.emit_log("⚡ [TFT.log] Xuất hiện bảng chọn 3 Lõi nâng cấp!")
            elif k == "augment_close":
                self._clear_augment_state(force_emit=True)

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
        aug_ctx = AugmentContext.from_state_dict(
            st_dict,
            live_players=players_snap,
            overall_win_chance=self._overall_win_chance,
            contested_count=contested_cnt,
            round_timer_s=self._round_timer_s,
            equipped_counts=dict(self.state.equipped_counts),
        )
        return {
            "ctx": aug_ctx,
            "target_comp": comp_snap,
            "target_champs": targets_snap,
            "stage": aug_ctx.stage,
            "hp": aug_ctx.hp,
            "gold": aug_ctx.gold,
            "level": aug_ctx.level,
            "picked_augments": list(aug_ctx.picked_augments),
            "latest_payload": dict(self._latest_aug_payload) if self._latest_aug_payload else None,
            "modal_open": bool(self._latest_aug_payload or getattr(self.event_stream, "augment_modal_open", False)),
            "rerolled_slots": sorted(self.agent_executor.rerolled_aug_slots),
        }

    def _clear_augment_state(self, force_emit: bool = False) -> None:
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
        if now < self._aug_suppress_until:
            return False
        if self.agent_executor.camera_away or self._latest_armory_items:
            return False
        if self._compute_active_phase() != "planning":
            return False
        st_pair = parse_stage(self.state.stage) or (2, 1)
        if st_pair[0] == 1:
            return False
        log_open = bool(getattr(self.event_stream, "augment_modal_open", False))
        if log_open:
            return (now - self._last_aug_scan_ts) >= 0.35
        if st_pair in ((2, 1), (3, 2), (4, 2)) or self._latest_aug_payload is not None:
            return (now - self._last_aug_scan_ts) >= 2.0
        return False

    def _scan_and_emit_augments(
        self,
        win_bgr,
        eff_win: Dict[str, Any],
        comp_snap: Optional[MetaComp],
        now: Optional[float] = None,
        force: bool = False,
    ) -> bool:
        """Tiered Anti-FP Augment Modal Scanner + Challenger 5-Factor Evaluator + Rich HUD Payload Emitter."""
        now_ts = time.time() if now is None else float(now)
        cur_phase = self._compute_active_phase()
        st_pair = parse_stage(self.state.stage) or (2, 1)

        # Universal exclusions: planning only, stage != 1-x, home board, no Armory modal, outside suppression
        if cur_phase != "planning" or st_pair[0] == 1 or self.agent_executor.camera_away or self._latest_armory_items:
            if self._latest_aug_payload or self._latest_aug_titles:
                self._clear_augment_state(force_emit=False)
            return False
        if now_ts < self._aug_suppress_until or win_bgr is None:
            return False

        rerolled_slots = self.agent_executor.sync_augment_round(self.state.stage, len(self.state.augments_picked))
        log_modal_open = bool(getattr(self.event_stream, "augment_modal_open", False))

        if not force:
            if log_modal_open:
                if (now_ts - self._last_aug_scan_ts) < 0.35:
                    return False
            else:
                if st_pair not in ((2, 1), (3, 2), (4, 2)) and self._latest_aug_payload is None:
                    return False
                if (now_ts - self._last_aug_scan_ts) < 2.0:
                    return False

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
            self._aug_confirm_sig = ""
            self._aug_confirm_streak = 0
            if self._last_aug_sig or self._latest_aug_payload:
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

        aug_ctx = AugmentContext.from_state_dict(
            self.state.to_dict(),
            live_players=players_snap,
            overall_win_chance=self._overall_win_chance,
            contested_count=contested_cnt,
            round_timer_s=self._round_timer_s,
            equipped_counts=dict(self.state.equipped_counts),
        )
        aug_res = self.augment_advisor.score_choices(
            titles,
            comp_snap,
            stage=self.state.stage,
            ctx=aug_ctx,
            rerolled_slots=rerolled_slots,
            comp_selector=self.comp_selector,
            card_tiers=card_tiers,
            reroll_available=reroll_avail,
        )

        choices = aug_res.get("choices") or []
        matched_cnt = sum(1 for ch in choices if float(ch.get("confidence", 0.0)) >= 0.55)
        min_matches = 1 if log_modal_open else 2
        if len(choices) < 1 or matched_cnt < min_matches:
            self._aug_confirm_sig = ""
            self._aug_confirm_streak = 0
            if self._last_aug_sig or self._latest_aug_payload:
                self._clear_augment_state(force_emit=False)
            return False

        # Path B (visual-only): require 2 consecutive matching frames to eliminate transient false positives
        confirm_sig = "|".join(
            f"{ch.get('api_name') or ch.get('name')}:{int(bool(ch.get('reroll_available', True)))}"
            for ch in choices
        )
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
            enriched["card_rect"] = [int(v) for v in c_rect]
            enriched["title_rect"] = [int(v) for v in t_rect]
            if isinstance(r_rect, (list, tuple)) and len(r_rect) >= 4:
                enriched["reroll_rect"] = [int(v) for v in r_rect]
            enriched["reroll_pt"] = (int(r_pt[0]), int(r_pt[1]))
            enriched_choices.append(enriched)

        payload: Dict[str, Any] = {
            "stage": str(aug_res.get("stage") or self.state.stage),
            "hp": int(aug_res.get("hp", self.state.hp)),
            "gold": int(aug_res.get("gold", self.state.gold)),
            "picked_augments": list(aug_res.get("picked_augments") or []),
            "comp_title": str(aug_res.get("comp_title") or ""),
            "best_idx": int(aug_res.get("best_idx", 0)),
            "reroll_indices": [int(i) for i in (aug_res.get("reroll_indices") or [])],
            "recommended_action": str(aug_res.get("recommended_action") or "pick"),
            "reroll_plan": dict(aug_res.get("reroll_plan") or {}),
            "choices": enriched_choices,
        }

        self._latest_aug_titles = list(titles)
        self._latest_aug_scan = scan_res
        self._latest_aug_payload = payload

        emit_sig = (
            f"{confirm_sig}|{payload['best_idx']}|{payload['recommended_action']}|"
            f"{payload['reroll_indices']}|{payload['comp_title']}"
        )
        if emit_sig != self._last_aug_sig:
            self._last_aug_sig = emit_sig
            self.augment_hud_signal.emit(payload)
            c_summary = " | ".join(
                f"{int(ch['index']) + 1}) [{ch['tier']} {int(round(ch['score']))}đ] {ch['name']}"
                for ch in enriched_choices
            )
            if payload["recommended_action"] == "reroll" and payload["reroll_indices"]:
                r_idx = payload["reroll_indices"][0]
                rec_str = f"↻ ĐỔI Ô #{r_idx + 1} (dự phòng #{payload['best_idx'] + 1})"
            else:
                best_ch = next((c for c in enriched_choices if c["index"] == payload["best_idx"]), enriched_choices[0])
                rec_str = f"★ CHỌN #{payload['best_idx'] + 1} ({best_ch['name']})"
            self.emit_log(f"✨ Cố vấn 3 Lõi ({payload['stage']}): {c_summary} → {rec_str}")
        return True

    def _compute_active_phase(self) -> str:
        lp_phase = self.live_pool.phase
        es_phase = self.event_stream.phase
        st_pair = parse_stage(self.state.stage)
        # Real-time UE 5.7 TFT.log Carousel event is authoritative; stale Stage 1-1 OCR must NOT override es_phase='planning'!
        if lp_phase == "carousel" or es_phase == "carousel":
            return "carousel"
        if st_pair is not None:
            if st_pair == (1, 1) and es_phase == "unknown":
                return "carousel"
            if st_pair[0] >= 2 and st_pair[1] == 4 and es_phase != "combat":
                return "carousel"
        if self.state.in_combat or lp_phase == "combat" or es_phase == "combat":
            return "combat"
        return "planning"

    def _compute_eff_max_board(self) -> int:
        st_dict = self.state.to_dict()
        directives = AugmentDirectives.from_augments(
            st_dict.get("augments") or [],
            equipped_items=dict(self.state.equipped_counts),
            db=self.db,
        )
        ovr = self.agent_executor.max_board_override
        if ovr is not None:
            return max(1, int(ovr))
        return max(1, int(st_dict.get("level") or self.current_level or 1) + directives.bonus_team_size)

    def _emit_armory_tags(self, armory_items: List[Dict[str, Any]], comp_snap: Optional[MetaComp]) -> None:
        if not armory_items:
            if self._last_armory_sig:
                self._last_armory_sig = ""
                self.armory_hud_signal.emit([])
            return
        st_snap = self.state.to_dict()
        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (st_snap.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        scored = self.item_planner.score_armory_choices(
            armory_items,
            comp_snap,
            bench_comps,
            equipped_counts=dict(self.state.equipped_counts),
        )
        sig = "|".join(f"{it.get('slot_idx', i)}:{it.get('key', '')}" for i, it in enumerate(armory_items))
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

    def _scan_carousel_context(
        self,
        win_bgr,
        eff_win: Dict[str, Any],
        comp_snap: Optional[MetaComp],
    ) -> Optional[Dict[str, Any]]:
        """Scan Carousel ring for Tactician + priority item; returns None if barrier-locked or uncertain (0 blind clicks)."""
        now = time.time()
        if now < self._carousel_barrier_until or win_bgr is None:
            return None
        stage_num = (parse_stage(self.state.stage) or (2, 1))[0]
        scan = self.item_scanner.scan_carousel_ring(win_bgr, eff_win, stage_num=stage_num)
        tac_xy = scan.get("tactician_xy")
        items = scan.get("items") or []
        center_xy = scan.get("center_xy")
        if not tac_xy or not items or not center_xy:
            return None

        sc = max(0.5, float(eff_win.get("scale") or 1.0))
        rx = max(120.0, 245.0 * sc)
        ry = max(85.0, 172.0 * sc)
        r_norm = (((tac_xy[0] - center_xy[0]) / rx) ** 2 + ((tac_xy[1] - center_xy[1]) / ry) ** 2) ** 0.5
        if self._carousel_clicked_since_tac and self._carousel_prev_tac is not None and r_norm > 1.35:
            moved = ((tac_xy[0] - self._carousel_prev_tac[0]) ** 2 + (tac_xy[1] - self._carousel_prev_tac[1]) ** 2) ** 0.5
            if moved < 8.0 * sc:
                self._carousel_barrier_until = now + 0.65
                self._carousel_prev_tac = None
                self._carousel_clicked_since_tac = False
                return None
        self._carousel_prev_tac = tac_xy

        st_snap = self.state.to_dict()
        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (st_snap.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        eq_counts = dict(self.state.equipped_counts)
        if stage_num >= 5:
            scored_c = self.item_planner.score_armory_choices(items, comp_snap, bench_comps, equipped_counts=eq_counts)
            best_item = scored_c[0] if scored_c else items[0]
        else:
            ranked = self.item_planner.rank_carousel_priorities(comp_snap, bench_comps, equipped_counts=eq_counts)
            prio_rank = {str(row["key"]): i for i, row in enumerate(ranked)}
            best_item = min(items, key=lambda it: (prio_rank.get(str(it.get("key", "")), 99), -float(it.get("score", 0.0))))
        best_xy = best_item["xy"]
        obstacles = [it["xy"] for it in items if it.get("xy") != best_xy]
        return {
            "tactician_xy": tac_xy,
            "target_xy": best_xy,
            "center_xy": center_xy,
            "obstacles_xy": obstacles,
            "target_name": best_item["key"],
        }

    def _plan_with_context(self, eff_win: Dict[str, Any], phase: str) -> Tuple[List[AgentAction], int]:
        targets_snap, comp_snap = self._get_targets_snapshot()
        eff_max_board = self._compute_eff_max_board()
        now = time.time()
        gold_known = (self.current_gold is not None) and ((now - self._last_gold_ok_ts) < 20.0)
        anvil_wait = bool(now < self._anvil_opened_until and not self._latest_armory_items)
        rerolled_slots = self.agent_executor.sync_augment_round(self.state.stage, len(self.state.augments_picked))
        aug_scan = self._latest_aug_scan or {}
        aug_cards = list(aug_scan.get("cards") or [])[:3] or None
        aug_tiers: Optional[List[str]] = None
        aug_reroll_avail: Optional[List[bool]] = None
        if aug_cards:
            m_tier = str(aug_scan.get("modal_tier") or "")
            aug_tiers = [str(c.get("tier") or m_tier or "") for c in aug_cards]
            aug_reroll_avail = [bool(c.get("reroll_available", True)) for c in aug_cards]
        planned = self.fsm_planner.plan(
            self.state,
            eff_win,
            target_comp=comp_snap,
            target_champs=targets_snap,
            phase=phase,
            augment_choices=self._latest_aug_titles or None,
            armory_items=self._latest_armory_items or None,
            loot_orbs_xy=self._latest_orbs_xy or None,
            carousel_ctx=self._latest_carousel_ctx if phase == "carousel" else None,
            llm_plan=self.llm_advisor.last_plan,
            enemy_side=self.enemy_carry_side,
            mirror_side=self.mirror_flipped,
            shop_locked=self.agent_executor.shop_locked,
            max_board_override=eff_max_board,
            camera_away=self.agent_executor.camera_away,
            rerolled_aug_slots=rerolled_slots,
            bench_full_hint=self.agent_executor.bench_full_detected,
            gold_known=gold_known,
            orb_blacklist=self._orb_blacklist,
            swap_cooldown_pairs=self.agent_executor.get_swap_cooldown_pairs(),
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
        return planned, eff_max_board
    def _get_active_shop_and_gold_rects(self, win: Dict[str, Any]) -> Tuple[List[int], List[List[int]], List[int]]:
        if self.cfg.auto_roi_standalone:
            return win["shop_rect"], win["shop_slots"], win["gold_rect"]
        sr = list(self.cfg.vung_cua_hang)
        sw = sr[2] / 5.0
        slots = [[int(sr[0] + i * sw), sr[1], max(1, int(sw)), sr[3]] for i in range(5)]
        return sr, slots, list(self.cfg.vung_vang)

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
        self.status_signal.emit({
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
            "lmb_held": is_left_mouse_held(),
        })

    # ---- Lifecycle ----
    def start(self) -> None:
        self._stop_event.clear()
        self.register_hotkeys()
        threading.Thread(target=self._auto_buy_loop, name="AutoBuyLoop", daemon=True).start()
        threading.Thread(target=self._live_tracker_loop, name="LivePoolLoop", daemon=True).start()
        threading.Thread(target=self._riot_gameflow_loop, name="RiotGameflowLoop", daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()
        self.auto_running = False
        self.xa_running = False
        self.agent_autoplay_enabled = False
        self.cfg.agent_autoplay_enabled = False
        self.agent_executor.shadow_only = True
        self.unregister_hotkeys()
        self.llm_advisor.shutdown()

    # ---- Worker Thread 1: Auto Buy / Roll / Xả Vàng / Orb Pickup ----
    def _auto_buy_loop(self) -> None:
        xa_fail_streak = 0
        last_roll_ts = 0.0
        last_orb_ts = 0.0
        last_agent_step_ts = 0.0
        last_hud_ocr_ts = 0.0
        was_tft_fg = False

        while not self._stop_event.is_set():
            # Keep user cursor/keyboard idle tracker continuously updated
            self.controller.poll_user_mouse_activity()

            if self.safe_mode or (not self.auto_running and not self.orb_pickup_enabled):
                was_tft_fg = False
                time.sleep(0.18 if self.dnd_mode else 0.12)
                continue

            if is_any_mouse_button_held() or (self.event_stream.cursor_dragging and not self.controller.is_bot_dragging):
                self._emit_status()
                time.sleep(0.08)
                continue

            try:
                win = self.roi.find_tft_window()
                is_tft_fg = bool(win.get("found") and self.roi.is_tft_foreground())
                if not is_tft_fg:
                    was_tft_fg = False
                    time.sleep(0.35 if self.dnd_mode else 0.22)
                    continue

                now_fg = time.time()
                if not was_tft_fg:
                    was_tft_fg = True
                    self._tft_regained_fg_ts = now_fg
                    time.sleep(0.15)
                    continue

                # Focus-regain grace window (1.5s in DND, 0.8s normal) so Alt-Tab back to TFT never insta-clicks
                fg_grace = 1.5 if self.dnd_mode else 0.8
                if (now_fg - self._tft_regained_fg_ts) < fg_grace:
                    time.sleep(0.10)
                    continue

                eff_win = self._make_effective_window(win)
                shop_rect, shop_slots, gold_rect = self._get_active_shop_and_gold_rects(win)

                # Throttle Gold & Level ONNX OCR (~2Hz planning, ~0.5Hz combat, 0Hz while user busy) -> 15x lower CPU!
                cap_now = time.time()
                ocr_interval = 1.8 if self.state.in_combat else 0.45
                if (cap_now - last_hud_ocr_ts) >= ocr_interval and not self.controller.is_user_busy():
                    last_hud_ocr_ts = cap_now
                    if self.cfg.auto_roi_standalone:
                        gold_wide_img = grab_region_bgr(win["gold_wide_rect"], reject_black=True)
                        gold = self.ocr.read_gold_with_coin_anchor(gold_wide_img) if gold_wide_img is not None else None
                    else:
                        gold_img = grab_region_bgr(gold_rect, reject_black=True)
                        gold = self.ocr.read_gold(gold_img) if gold_img is not None else None
                    if gold is not None:
                        self.current_gold = gold
                        self._last_gold_ok_ts = cap_now
                        self.state.update_hud(gold=gold, capture_ts=cap_now)

                    lvl_img = grab_region_bgr(win["level_rect"], reject_black=True)
                    lvl = self.ocr.read_level(lvl_img) if lvl_img is not None else None
                    if lvl is not None:
                        self.state.update_hud(level=lvl, capture_ts=cap_now)
                        self.current_level = self.state.level

                # Mode A: Unified 26-Op Computer-Use Closed-Loop Autoplay (requires BOTH auto_running & agent_autoplay_enabled!)
                if self.auto_running and self.agent_autoplay_enabled and not self.xa_running:
                    now = time.time()
                    if (now - last_agent_step_ts) >= max(0.65, self.cfg.roll_delay_ms / 1000.0):
                        # Advance tick timestamp immediately to prevent busy-spin when nothing to do!
                        last_agent_step_ts = now
                        self._process_log_events()
                        phase = self._compute_active_phase()
                        _targets_s, comp_snap = self._get_targets_snapshot()

                        # Verify Shop HUD is actually visible (hides during Carousel / Loading screens -> 0 false buys!)
                        shop_hud_visible = True
                        if phase == "carousel":
                            shop_hud_visible = False
                        elif win.get("xp_btn_rect") and win.get("roll_btn_rect"):
                            xp_b = grab_region_bgr(win["xp_btn_rect"], reject_black=True)
                            rl_b = grab_region_bgr(win["roll_btn_rect"], reject_black=True)
                            shop_hud_visible = ShopTemplateScanner.is_shop_hud_visible(xp_b, rl_b)

                        # Fresh live Shop + Sell-Banner + Shop-Lock scan before planning (only when Shop HUD visible!)
                        sell_banner_active = not shop_hud_visible
                        if shop_hud_visible:
                            shop_bgr = grab_region_bgr(shop_rect, reject_black=True)
                            sell_banner_active = bool(shop_bgr is not None and ShopTemplateScanner.is_sell_banner(shop_bgr))
                            if shop_bgr is not None and not sell_banner_active:
                                hits = self.shop_scanner.scan_shop(
                                    shop_bgr,
                                    target_keys=None,
                                    threshold=self.cfg.match_threshold,
                                    use_nameplate_ocr=True,
                                )
                                curr_keys = [h[0] if h else None for h in hits]
                                self._last_shop_keys = curr_keys
                                self.state.update_hud(shop=curr_keys)

                            lock_rect = win.get("shop_lock_rect")
                            if lock_rect:
                                lock_bgr = grab_region_bgr(lock_rect, reject_black=True)
                                if lock_bgr is not None:
                                    self.agent_executor.shop_locked = ShopTemplateScanner.is_shop_locked(lock_bgr)

                        # Fast post-Anvil Armory scan (0.45s after OPEN_ANVIL) so PICK_ARMORY fires without delay
                        if now < self._anvil_opened_until and (now - self._anvil_opened_ts) >= 0.45 and not self._latest_armory_items:
                            win_bgr_a = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                            if win_bgr_a is not None:
                                armory_found = self.item_scanner.scan_armory_modal(win_bgr_a, eff_win, anvil_pending=True)
                                if armory_found:
                                    self._latest_armory_items = armory_found
                                    self._emit_armory_tags(armory_found, comp_snap)

                        # Live Carousel Ring + Tactician Vision Tracking (0 blind clicks if uncertain!)
                        if phase == "carousel":
                            win_bgr_c = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                            self._latest_carousel_ctx = self._scan_carousel_context(win_bgr_c, eff_win, comp_snap)
                        else:
                            self._latest_carousel_ctx = None
                            self._carousel_prev_tac = None
                            self._carousel_clicked_since_tac = False

                        # Immediate synchronous Augment scan if TFT.log signaled modal open before planning (Mode A never acts behind modal!)
                        if (
                            getattr(self.event_stream, "augment_modal_open", False)
                            and not self._latest_aug_titles
                            and now >= self._aug_suppress_until
                        ):
                            win_bgr_aug = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                            if win_bgr_aug is not None:
                                self._scan_and_emit_augments(win_bgr_aug, eff_win, comp_snap, now=now, force=True)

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

                        # Iterate non-cooldown candidates; if one hits blocked_invariant, try next cleanly
                        for chosen in planned:
                            if self.agent_executor.is_in_cooldown(chosen.signature):
                                continue
                            # Block shop/XP/roll actions while UE 5.7 "Sell for Xg" banner replaces the shop!
                            if sell_banner_active and chosen.action_type in (
                                ActionType.BUY_SHOP, ActionType.ROLL_SHOP, ActionType.BUY_XP
                            ):
                                continue
                            # Fast <2ms pre-drag red-bar combat guard before any board-modifying action!
                            if (
                                chosen.action_type in PLANNING_ONLY_ACTIONS
                                and not self.agent_executor.camera_away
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

                            res = self.agent_executor.step(
                                chosen,
                                eff_win,
                                phase=phase,
                                max_board_size=eff_max_board,
                                log_trajectory=True,
                            )
                            if res.status == "executed":
                                at = chosen.action_type
                                if at == ActionType.BUY_SHOP:
                                    ck = str(chosen.params.get("champ_key") or "")
                                    if ck:
                                        self._recent_bot_buys[ck] = time.time()
                                        info = self.live_pool.record_midround_buy(ck)
                                        if info["reached_3star"]:
                                            self._remove_target_champ(ck)
                                            self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                elif at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
                                    ck = str(chosen.params.get("champ_key") or "")
                                    if ck and ck != "unknown":
                                        star_sold = int(chosen.params.get("star") or 1)
                                        self.live_pool.record_midround_sell(ck, copies=3 if star_sold >= 2 else 1)
                                elif at == ActionType.OPEN_ANVIL:
                                    self._anvil_opened_ts = time.time()
                                    self._anvil_opened_until = self._anvil_opened_ts + 3.0
                                    self._armory_suppress_until = 0.0
                                    self._latest_armory_items = []
                                elif at == ActionType.PICK_ARMORY:
                                    self._latest_armory_items = []
                                    self._anvil_opened_until = 0.0
                                    self._armory_suppress_until = time.time() + 2.0
                                    self._last_armory_sig = ""
                                    self.armory_hud_signal.emit([])
                                elif at == ActionType.CAROUSEL_MOVE:
                                    self._carousel_clicked_since_tac = True
                                elif at == ActionType.PICKUP_ORB:
                                    xy = chosen.params.get("xy")
                                    if xy:
                                        bkey = (int(xy[0]) // 55, int(xy[1]) // 55)
                                        self._orb_suppress_until[bkey] = time.time() + 4.5
                                        cnt = self._orb_click_counts.get(bkey, 0) + 1
                                        self._orb_click_counts[bkey] = cnt
                                        if cnt >= 2:
                                            self._orb_blacklist.append((int(xy[0]), int(xy[1])))
                                        self._latest_orbs_xy = [
                                            pt for pt in self._latest_orbs_xy
                                            if abs(pt[0] - xy[0]) > 55 or abs(pt[1] - xy[1]) > 55
                                        ]
                                elif at == ActionType.PICK_AUGMENT:
                                    with self._event_lock:
                                        self.event_stream.augment_modal_open = False
                                        self.event_stream.augment_request_id = None
                                    self._clear_augment_state(force_emit=True)
                                    self._aug_suppress_until = time.time() + 2.5
                                    pivot_title = str(chosen.params.get("pivot_comp_title") or "").strip()
                                    if pivot_title and self.flex_enabled:
                                        piv_comp = next((c for c in self.db.comps if c.title == pivot_title), None)
                                        if piv_comp is not None and (comp_snap is None or piv_comp.title != comp_snap.title):
                                            self._pivots_used += 1
                                            self.set_targets(list(piv_comp.champs), piv_comp)
                                            self.auto_pivot_signal.emit(piv_comp)
                                            self.emit_log(
                                                f"🔄 [Xoay bài theo Lõi] → {piv_comp.title} "
                                                f"({chosen.params.get('name', '')})"
                                            )
                                elif at == ActionType.REROLL_AUGMENT:
                                    self._clear_augment_state(force_emit=True)
                                    self._aug_suppress_until = time.time() + 0.75
                                    self._last_aug_scan_ts = 0.0
                                elif at == ActionType.MIRROR_BOARD:
                                    if isinstance(self.llm_advisor.last_plan, dict):
                                        self.llm_advisor.last_plan["mirror_side"] = False
                                    self.mirror_flipped = not self.mirror_flipped
                                    self.refresh_ghost_board()
                                self.emit_log(f"🤖 [Agent {res.latency_ms}ms] {chosen.label} — {res.detail}")
                                break
                            elif res.status == "blocked_invariant":
                                self.emit_log(f"⚠️ [Agent] {chosen.label}: {res.detail}")
                                continue
                            elif res.status in ("failed_verify", "cooldown"):
                                self.emit_log(f"⚠️ [Agent] {chosen.label}: {res.detail}")
                                break
                            elif res.status == "blocked_user_busy":
                                last_agent_step_ts = time.time() - 0.15
                                break
                            else:
                                break

                # Mode B: Classic Fast Shop Buy & Xả Vàng Roll-Down (when Xả Vàng ON or Agent Autoplay OFF)
                elif self.auto_running:
                    targets_snap, _comp_snap = self._get_targets_snapshot()
                    if targets_snap:
                        shop_bgr = grab_region_bgr(shop_rect, reject_black=True)
                        if shop_bgr is not None and not ShopTemplateScanner.is_sell_banner(shop_bgr):
                            hits = self.shop_scanner.scan_shop(
                                shop_bgr,
                                target_keys=targets_snap,
                                threshold=self.cfg.match_threshold,
                            )
                            bought_any = False
                            for slot_idx, match in enumerate(hits):
                                if match is None:
                                    continue
                                ck, score = match
                                if not self.controller.can_act():
                                    break
                                before_slot = grab_region_bgr(shop_slots[slot_idx], reject_black=False)
                                if self.controller.buy_shop_slot(slot_idx, shop_slots):
                                    time.sleep(0.09)
                                    after_slot = grab_region_bgr(shop_slots[slot_idx], reject_black=False)
                                    verified = True
                                    if before_slot is not None and after_slot is not None and before_slot.shape == after_slot.shape:
                                        diff = float(np.mean(np.abs(before_slot.astype(np.float32) - after_slot.astype(np.float32))))
                                        verified = ShopTemplateScanner.is_slot_empty(after_slot) or diff >= 12.0
                                    if not verified:
                                        xa_fail_streak += 1
                                        if self.xa_running and xa_fail_streak >= 3:
                                            self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (ô shop không thay đổi sau 3 lần bấm — hết vàng hoặc đầy ghế).")
                                            break
                                        continue
                                    bought_any = True
                                    xa_fail_streak = 0
                                    self._recent_bot_buys[ck] = time.time()
                                    info = self.live_pool.record_midround_buy(ck)
                                    self.state.record_buy(ck)
                                    self.emit_log(
                                        f"🛒 Đã mua {info['display_name']} (ô #{slot_idx + 1}, {int(score * 100)}%) "
                                        f"• Sở hữu {info['bought']}/9 • Còn bể {info['remaining']}/{info['pool_total']}"
                                    )
                                    if info["reached_3star"]:
                                        self._remove_target_champ(ck)
                                        self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                    time.sleep(0.18)

                            # Roll / Xả Vàng logic (verify shop diff on Xả Vàng so locked/empty gold always auto-stops!)
                            now = time.time()
                            delay_s = max(0.35, self.cfg.roll_delay_ms / 1000.0)
                            if not bought_any and (now - last_roll_ts) >= delay_s:
                                if self.xa_running:
                                    if self.current_gold is not None and self.current_gold < 2:
                                        xa_fail_streak += 1
                                        if xa_fail_streak >= 3:
                                            self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (hết vàng / bắt thất bại 3 lần).")
                                    elif self.controller.can_act():
                                        self.controller.press_roll(win.get("roll_btn_pt"))
                                        last_roll_ts = now
                                        time.sleep(0.11)
                                        post_roll = grab_region_bgr(shop_rect, reject_black=True)
                                        if post_roll is not None and post_roll.shape == shop_bgr.shape:
                                            r_diff = float(np.mean(np.abs(post_roll.astype(np.float32) - shop_bgr.astype(np.float32))))
                                            if r_diff < 3.5:
                                                xa_fail_streak += 1
                                                if xa_fail_streak >= 3:
                                                    self._stop_xa_cleanly("🛑 Tự dừng Xả Vàng (Shop không đổi sau 3 lần Roll — hết vàng hoặc bị khóa).")
                                            else:
                                                xa_fail_streak = 0
                                elif self.auto_roll and self.current_gold is not None:
                                    if self.current_gold > self.cfg.eco_threshold and self.controller.can_act():
                                        self.controller.press_roll(win.get("roll_btn_pt"))
                                        last_roll_ts = now

                # Optional Orb Pickup during planning (when Agent Autoplay OFF)
                if self.orb_pickup_enabled and not self.agent_autoplay_enabled and (time.time() - last_orb_ts) >= 0.45:
                    if not self.state.in_combat and self.controller.can_act():
                        board_bgr = grab_region_bgr(win["board_scan_rect"])
                        if board_bgr is not None:
                            orbs = BoardVisionScanner.detect_loot_orbs(
                                board_bgr,
                                win["board_scan_rect"][0],
                                win["board_scan_rect"][1],
                                win["scale"],
                            )
                            if orbs:
                                ox, oy, col = orbs[0]
                                self.controller.pickup_orb((ox, oy))
                                last_orb_ts = time.time()

                # Async Qwen3 Strategic Advisor (rate limited 6s)
                if self.llm_advisor.enabled and not self.state.in_combat:
                    self.llm_advisor.request_plan_async(
                        self.state,
                        on_done=lambda p: self.emit_log(
                            f"🧠 [Qwen3 {self.llm_advisor.last_latency_ms}ms] Kế hoạch: {p['action'].upper()} "
                            f"{('• Carry: ' + p['carry']) if p.get('carry') else ''} {p.get('note', '')}"
                        ),
                    )

                self._emit_status()
            except Exception as exc:
                self.emit_log(f"⚠️ Tự phục hồi luồng Auto sau lỗi tạm thời: {exc}")
                time.sleep(0.4)

            time.sleep(0.08)

    # ---- Worker Thread 2: Lightweight Pool, Shop Badges, Augment/Armory OCR & Item Craft Tracker ----
    def _live_tracker_loop(self) -> None:
        last_item_scan = 0.0
        last_shop_badge_scan = 0.0
        last_armory_scan = 0.0
        last_s_tier_ts = 0.0
        last_pivot_ts = 0.0
        last_plan_ts = 0.0
        warned_3star: set[str] = set()

        while not self._stop_event.is_set():
            try:
                targets_snap, comp_snap = self._get_targets_snapshot()
                self._process_log_events()
                updated = self.live_pool.poll(targets_snap)
                win = self.roi.find_tft_window()
                eff_win = self._make_effective_window(win)
                is_fg = bool(win.get("found") and self.roi.is_tft_foreground())
                is_app_fg = bool(self.roi.is_app_foreground())
                if (is_fg, is_app_fg) != self._last_fg_pair:
                    self._last_fg_pair = (is_fg, is_app_fg)
                    self.foreground_signal.emit(is_fg, is_app_fg)

                # Check 3-star opponent warnings & sync live local HP/Augments from TFTEoGStats.json
                players_snap = self.live_pool.get_players_snapshot()
                if updated and not self.live_pool.is_match_finished:
                    me_pl = next((pl for pl in players_snap if pl.is_me), None)
                    if me_pl is not None:
                        self.state.update_hud(hp=me_pl.hp)
                        for aug_name in self.live_pool.local_augments:
                            aug_obj = self.db.resolve_augment(aug_name) if hasattr(self.db, "resolve_augment") else None
                            self.state.add_augment(
                                aug_obj.name if aug_obj else aug_name,
                                canonical_key=aug_obj.api_name if aug_obj else aug_name,
                            )
                    for w_msg in self.live_pool.get_three_star_warnings():
                        if w_msg not in warned_3star:
                            warned_3star.add(w_msg)
                            self.emit_log(w_msg)

                now = time.time()
                own_board_keys = self.live_pool.get_own_board_keys()
                # Passive 5-slot shop badge & instant manual purchase detection (skip when Agent Autoplay already scanning!)
                if (
                    win.get("found")
                    and is_fg
                    and self.cfg.show_pool_hud
                    and not (self.auto_running and self.agent_autoplay_enabled and not self.safe_mode)
                    and (now - last_shop_badge_scan) >= 0.65
                ):
                    last_shop_badge_scan = now
                    shop_rect, _slots, _grect = self._get_active_shop_and_gold_rects(win)
                    cap_ts_shop = time.time()
                    shop_bgr = grab_region_bgr(shop_rect, reject_black=True)
                    if shop_bgr is not None and not ShopTemplateScanner.is_sell_banner(shop_bgr):
                        hits = self.shop_scanner.scan_shop(
                            shop_bgr,
                            target_keys=None,
                            threshold=self.cfg.match_threshold,
                            use_nameplate_ocr=True,
                        )
                        curr_keys = [h[0] if h else None for h in hits]
                        if not self.auto_running:
                            manual_buys = ShopTemplateScanner.detect_midround_shop_purchase(self._last_shop_keys, curr_keys)
                            for bought_ck in manual_buys:
                                self.live_pool.record_midround_buy(bought_ck)
                                self.state.record_buy(bought_ck)
                        self._last_shop_keys = curr_keys
                        self.state.update_hud(shop=curr_keys, capture_ts=cap_ts_shop)

                # Scan item bench, HUD OCR, board/bench units & Armory when TFT window is foreground
                bench_comps: List[str] = []
                frame_bgr_cache = None
                if win.get("found") and is_fg and (now - last_item_scan) >= 1.2:
                    last_item_scan = now
                    cap_ts = time.time()
                    win_bgr = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                    frame_bgr_cache = win_bgr
                    if win_bgr is not None:
                        items = self.item_scanner.scan_slots(win_bgr, win["left"], win["top"], win["item_slots"])
                        self.state.update_hud(item_bench=items, capture_ts=cap_ts)
                        bench_comps = [it["key"] for it in items if it.get("is_component")]
                        advice = self.item_planner.get_item_craft_advice(
                            items,
                            comp_snap,
                            owned_board_champs=own_board_keys,
                            equipped_counts=self.state.equipped_counts,
                        )
                        self.item_hud_signal.emit(advice)

                        def _crop(r):
                            cx0 = max(0, r[0] - win["left"])
                            cy0 = max(0, r[1] - win["top"])
                            return win_bgr[cy0 : cy0 + r[3], cx0 : cx0 + r[2]]

                        # Passive HUD OCR (Stage, Timer, Gold, Level, XP) with capture_ts freshness & 2-frame spike guard!
                        st_val = self.ocr.read_stage(_crop(win["stage_rect"]))
                        if win.get("timer_rect"):
                            t_val = self.ocr.read_round_timer(_crop(win["timer_rect"]))
                            if t_val is not None:
                                self._round_timer_s = t_val
                        cxp, mxp = self.ocr.read_xp(_crop(win["xp_rect"]))
                        g_val = None
                        l_val = None
                        if not (self.auto_running and self.agent_autoplay_enabled and not self.safe_mode):
                            g_val = self.ocr.read_gold_with_coin_anchor(_crop(win["gold_wide_rect"]))
                            l_val = self.ocr.read_level(_crop(win["level_rect"]))
                            if g_val is not None:
                                self.current_gold = g_val
                                self._last_gold_ok_ts = cap_ts
                        self.state.update_hud(
                            stage=st_val,
                            gold=g_val,
                            level=l_val,
                            cur_xp=cxp,
                            max_xp=mxp,
                            capture_ts=cap_ts,
                        )
                        if l_val is not None:
                            self.current_level = self.state.level
                        if g_val is not None or l_val is not None:
                            self._emit_status()

                        # Passive Armory / Anvil Modal Scan (4-slot & 5-slot, planning only, NEVER on Stage 1-1 / Carousel!)
                        cur_phase_arm = self._compute_active_phase()
                        armory_hint = self.riot.read_armory_modal_hint(max_age_s=20.0)
                        anvil_pending = bool(now < self._anvil_opened_until or armory_hint is True)
                        if (
                            cur_phase_arm == "planning"
                            and self.state.stage != "1-1"
                            and now >= self._armory_suppress_until
                            and (anvil_pending or (now - last_armory_scan) >= 1.2)
                        ):
                            last_armory_scan = now
                            armory_found = self.item_scanner.scan_armory_modal(win_bgr, eff_win, anvil_pending=anvil_pending)
                            if armory_found:
                                self._latest_armory_items = armory_found
                                self._emit_armory_tags(armory_found, comp_snap)
                            elif self._latest_armory_items and cap_ts > (self._anvil_opened_ts + 0.5):
                                self._latest_armory_items = []
                                self._emit_armory_tags([], comp_snap)

                        # Only update arena vision when camera is on home board (not scouting!)
                        if not self.agent_executor.camera_away:
                            cs_rect = win["combat_scan_rect"]
                            cs_crop = _crop(cs_rect)
                            red_bars: List[Tuple[int, int, int, int]] = []
                            if cs_crop.size > 0:
                                red_bars = BoardVisionScanner.detect_red_hp_bars(cs_crop, cs_rect[0], cs_rect[1], win["scale"])
                                # Hysteresis: >=1 red bar enters/holds combat; >=2 consecutive 0-bar ticks exit combat
                                if len(red_bars) >= 1 or self.live_pool.phase == "combat":
                                    self._combat_zero_streak = 0
                                    self.state.update_hud(in_combat=True)
                                else:
                                    self._combat_zero_streak += 1
                                    if self._combat_zero_streak >= 2 or self.live_pool.phase == "planning":
                                        self.state.update_hud(in_combat=False)

                            bs_rect = win["board_scan_rect"]
                            bs_crop = _crop(bs_rect)
                            occ_hexes: List[Tuple[int, int]] = []
                            g_bars: List[Tuple[int, int, int, int]] = []
                            if bs_crop.size > 0:
                                g_bars = BoardVisionScanner.detect_green_hp_bars(bs_crop, bs_rect[0], bs_rect[1], win["scale"])
                                occ_hexes = BoardVisionScanner.map_bars_to_hexes(g_bars, self._get_active_board_hexes(win), win["scale"])
                                if occ_hexes:
                                    self.detected_board_hexes = occ_hexes
                                    self.board_scan_signal.emit(occ_hexes)

                                # Planning-only Loot Orb scan with 2-frame persistence + HP-bar exclusion + blacklist
                                if not self.state.in_combat and self.live_pool.phase != "carousel":
                                    raw_orbs = BoardVisionScanner.detect_loot_orbs(
                                        bs_crop,
                                        bs_rect[0],
                                        bs_rect[1],
                                        win["scale"],
                                        exclude_bars=g_bars + red_bars,
                                    )
                                    cur_pts = [(ox, oy) for ox, oy, _c in raw_orbs]
                                    rad = max(22.0, 28.0 * win["scale"])
                                    persisted: List[Tuple[int, int]] = []
                                    for ox, oy in cur_pts:
                                        bkey = (ox // 55, oy // 55)
                                        if now < self._orb_suppress_until.get(bkey, 0.0):
                                            continue
                                        if any(abs(ox - bx) <= 65 and abs(oy - by) <= 65 for bx, by in self._orb_blacklist):
                                            continue
                                        if any(abs(ox - px) <= rad and abs(oy - py) <= rad for px, py in self._orb_prev_frame):
                                            persisted.append((ox, oy))
                                    self._orb_prev_frame = cur_pts
                                    self._latest_orbs_xy = persisted[:2]
                                else:
                                    self._orb_prev_frame = []
                                    self._latest_orbs_xy = []

                            bcs_rect = win.get("bench_scan_rect")
                            occ_bench: List[int] = []
                            if bcs_rect:
                                bcs_crop = _crop(bcs_rect)
                                if bcs_crop.size > 0:
                                    b_bars = BoardVisionScanner.detect_green_hp_bars(bcs_crop, bcs_rect[0], bcs_rect[1], win["scale"])
                                    occ_bench = BoardVisionScanner.map_bars_to_bench(b_bars, win["bench_slots"], win["scale"])

                            # Sync live board & bench into TFTGameStateTracker (skip stale completed EoG files!)
                            eog_units: List[Dict[str, Any]] = []
                            if not self.live_pool.is_match_finished:
                                me_pl = next((pl for pl in self.live_pool.players if pl.is_me), None)
                                if me_pl is not None:
                                    eog_units = list(me_pl.units)
                            champ_roles = {k: ch.role for k, ch in self.db.champions.items()}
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
                        if aug_bgr is None:
                            aug_bgr = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                        if aug_bgr is not None:
                            self._scan_and_emit_augments(aug_bgr, eff_win, comp_snap, now=now, force=False)
                    elif self._latest_aug_payload and (
                        self._compute_active_phase() != "planning"
                        or self.agent_executor.camera_away
                        or bool(self._latest_armory_items)
                    ):
                        self._clear_augment_state(force_emit=False)

                # Passive Shadow Dry-Run HUD emit (only when Agent Autoplay is NOT emitting, or TFT lost focus to hide HUD)
                if (self.shadow_hud_enabled or self.agent_autoplay_enabled) and (now - last_plan_ts) >= 0.85:
                    if not (self.agent_autoplay_enabled and not self.safe_mode and is_fg):
                        last_plan_ts = now
                        if win.get("found") and is_fg:
                            phase = self._compute_active_phase()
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

                # Update top 3 S-Tier 1-click comps every 4s (incorporating equipped items, augments & contesters)
                if (now - last_s_tier_ts) >= 4.0 and self.db.comps:
                    last_s_tier_ts = now
                    top3 = self.comp_selector.suggest_top_s_tier(
                        bench_components=bench_comps,
                        owned_champs=own_board_keys,
                        equipped_counts=self.state.equipped_counts,
                        picked_augments=self.state.augments_picked,
                        live_players=players_snap,
                    )
                    self.s_tier_signal.emit(top3)

                # Auto-Flex Comp Pivot when contested (>=2 enemies) & uncommitted (Stage <=3-5, max 2 pivots/match)
                if (
                    self.flex_enabled
                    and not self.state.in_combat
                    and not self.live_pool.is_match_finished
                    and comp_snap is not None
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
                        self._pivots_used += 1
                        self.set_targets(list(new_comp.champs), new_comp)
                        self.auto_pivot_signal.emit(new_comp)
                        self.emit_log(f"🔄 [Auto-Flex Pivot #{self._pivots_used}] → {new_comp.title} ({reason})")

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
                summary["opening_encounter"] = self.state.opening_encounter
                summary["streak"] = self.state.streak
                summary["unlocked_champs"] = list(self.state.unlocked_champs)
                self.pool_hud_signal.emit(summary)

            except Exception as exc:
                if (time.time() - self._last_tracker_err_ts) >= 10.0:
                    self._last_tracker_err_ts = time.time()
                    self.emit_log(f"⚠️ Luồng quan sát tự phục hồi: {exc}")

            if not self.roi.last_window.get("found"):
                time.sleep(0.75)
            elif self.dnd_mode and not (self._last_fg_pair and self._last_fg_pair[0]):
                time.sleep(0.60)
            else:
                time.sleep(0.20)

    # ---- Worker Thread 3: Riot Client Gameflow & Auto-Accept ----
    def _riot_gameflow_loop(self) -> None:
        last_phase: Optional[str] = None
        last_accept_ts = 0.0

        while not self._stop_event.is_set():
            try:
                riot_id, client_name = self.riot.get_player_identity()
                phase = self.riot.get_gameflow_phase()
                # TFT Standalone UE 5.7 keeps Riot Client REST at 'Lobby' even during live matches;
                # infer live 'InProgress' when TFTEoGStats.json is fresh & active (works even when TFT is minimized or on Desktop 2!)
                tft_running = bool(self.roi.last_window.get("found") or is_tft_standalone_running())
                if (
                    phase in ("Lobby", "None", None)
                    and not self.live_pool.is_match_finished
                    and self.live_pool.game_length_s > 0
                    and self.live_pool._eog_mtime > 0
                ):
                    if (time.time() - self.live_pool._eog_mtime) < 95.0 and tft_running:
                        phase = "InProgress"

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
                uipi_mismatch, uipi_msg = check_uipi_elevation_mismatch()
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
                        # Only wipe match state when transitioning from a prior Lobby/Queue phase (preserve live data on mid-match launch!)
                        if last_phase is not None:
                            self.reset_match_state()
                        if not self.safe_mode and self.cfg.auto_match_toggle and not self.auto_running:
                            self._ensure_autoplay_targets()
                            self.auto_running = True
                            self.agent_autoplay_enabled = True
                            self.agent_executor.shadow_only = False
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
                            was_active = self.auto_running or self.xa_running or self.agent_autoplay_enabled
                            self.auto_running = False
                            self.xa_running = False
                            self._auto_started_by_xa = False
                            self.agent_autoplay_enabled = False
                            self.agent_executor.shadow_only = True
                            self.reset_match_state()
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

            time.sleep(2.0)
