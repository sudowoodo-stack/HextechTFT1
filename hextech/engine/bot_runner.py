"""Multi-threaded BotRunner coordinator: Hotkeys, Auto-Buy/Roll/RollDown, 30FPS Pool Tracker, Scout7, Auto-Accept."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import keyboard
from PySide6.QtCore import QObject, Signal

from ..agent import PLANNING_ONLY_ACTIONS, ActionType, AgentAction, ClosedLoopExecutor, SetOfMarksGrounder, TacticalFSMPlanner
from ..config import BotConfig
from ..data.game_constants import normalize_champ_key
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..data.riot_client import RiotClientBridge, check_uipi_elevation_mismatch
from ..vision.auto_roi import TFTAutoROI
from ..vision.capture import close_mss, grab_region_bgr
from ..vision.live_pool import TFTLivePoolTracker
from ..vision.ocr import TFTOcrEngine
from ..vision.scanners import BoardVisionScanner, ItemBenchScanner, ShopTemplateScanner
from .controller import TFTActionController, is_left_mouse_held
from .game_state import TFTGameStateTracker
from .llm_advisor import QwenLLMAdvisor
from .planners import (
    ArtifactAdvisor,
    AugmentAdvisor,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    Scout7Analyzer,
    build_counter_positioning,
)


class BotRunner(QObject):
    """Coordinates all background loops, hotkeys, and thread-safe GUI/HUD update signals."""

    log_signal = Signal(str)
    status_signal = Signal(object)      # {gold, level, auto, xa, roll, orb, flex, qwen, lmb_held}
    riot_status_signal = Signal(object) # {riot_id, client, phase, status_text}
    pool_hud_signal = Signal(object)    # live pool overlay data (win chance, players, shop badges, board badges)
    item_hud_signal = Signal(object)    # structured item craft advice for top-left HUD
    augment_hud_signal = Signal(object) # [(rect, badge_text, color_hex), ...] for 3 augment cards
    scout_toast_signal = Signal(object) # F5 scout report toast payload
    board_scan_signal = Signal(object)  # [(r, c), ...] detected ally units on 28-hex board
    ghost_board_signal = Signal(object) # {(r, c): display_name} MetaTFT positioning ghost
    shadow_plan_signal = Signal(object) # {window, actions, phase, safe_mode} Computer-Use Shadow Dry-Run HUD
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
        self.riot = RiotClientBridge()
        self.live_pool = TFTLivePoolTracker(db)
        self.state = TFTGameStateTracker()
        self.controller = TFTActionController(self.roi, safe_mode=cfg.safe_copilot_mode)

        # Strategic planners
        self.augment_advisor = AugmentAdvisor(db)
        self.item_planner = ItemCraftPlanner(db)
        self.artifact_advisor = ArtifactAdvisor(db)
        self.scout_analyzer = Scout7Analyzer(db)
        self.comp_selector = DynamicCompSelector(db)
        self.llm_advisor = QwenLLMAdvisor(log_cb=self.emit_log)

        # Computer-Use Agent Stack (26 Symbolic Ops, SoM Grounder, FSM Planner, Closed-Loop Executor)
        self.som_grounder = SetOfMarksGrounder()
        self.fsm_planner = TacticalFSMPlanner(db, self.item_planner, self.augment_advisor, self.som_grounder)
        self.agent_executor = ClosedLoopExecutor(
            self.controller,
            self.som_grounder,
            self.state,
            shop_scanner=self.shop_scanner,
            ocr=self.ocr,
            shadow_only=True,
        )

        # Runtime state flags
        self._stop_event = threading.Event()
        self._targets_lock = threading.RLock()
        self.safe_mode = bool(cfg.safe_copilot_mode)
        self.shadow_hud_enabled = bool(cfg.agent_shadow_hud)
        self.agent_autoplay_enabled = False if self.safe_mode else bool(cfg.agent_autoplay_enabled)
        self.agent_executor.shadow_only = self.safe_mode or (not self.agent_autoplay_enabled)
        self.auto_running = False
        self.xa_running = False
        self.auto_roll = False if self.safe_mode else cfg.auto_roll_eco
        self.orb_pickup_enabled = False if self.safe_mode else cfg.auto_orb_pickup
        self.flex_enabled = cfg.auto_flex_comp
        self.mirror_flipped = False
        self.enemy_carry_side = "center"
        self._latest_agent_plan: List[AgentAction] = []
        self._latest_aug_titles: List[str] = []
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
        self._latest_agent_plan = []
        self._latest_aug_titles = []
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

    # ---- Global Hotkeys ----
    def register_hotkeys(self) -> None:
        self.unregister_hotkeys()
        mapping = [
            (self.cfg.hotkey_scout, self.trigger_scout_7),
            (self.cfg.hotkey_overlay, lambda: self.hotkey_action_signal.emit("toggle_overlay")),
            (self.cfg.hotkey_dinh_vi, lambda: self.hotkey_action_signal.emit("roi_shop")),
            (self.cfg.hotkey_dinh_vi_vang, lambda: self.hotkey_action_signal.emit("roi_gold")),
            (self.cfg.hotkey_dinh_vi_bc, lambda: self.hotkey_action_signal.emit("roi_board")),
            (self.cfg.hotkey_cat, lambda: self.hotkey_action_signal.emit("capture_tpl")),
            (self.cfg.hotkey_prev_team, lambda: self.hotkey_action_signal.emit("prev_team")),
            (self.cfg.hotkey_next_team, lambda: self.hotkey_action_signal.emit("next_team")),
        ]
        # Only bind input-automation hotkeys when Safe Co-Pilot Mode is explicitly disabled
        if not self.safe_mode:
            mapping.extend([
                (self.cfg.hotkey_auto, self.toggle_auto),
                (self.cfg.hotkey_xa, self.toggle_xa),
                (self.cfg.hotkey_roll, self.toggle_roll),
                (self.cfg.hotkey_dao, self.trigger_mirror_board),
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
        own_keys = list(self.live_pool.live_own_board_copies.keys())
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
            self.agent_executor.shadow_only = True
            self.emit_log("⏹️ Autoplay đã dừng.")
        else:
            self._ensure_autoplay_targets()
            self.agent_autoplay_enabled = True
            self.cfg.agent_autoplay_enabled = True
            self.agent_executor.shadow_only = False
            self.emit_log(
                f"▶️ Đã BẬT Autoplay Computer-Use (26 thao tác • {len(self.target_champs)} tướng mục tiêu). "
                "Click vào cửa sổ TFT để Agent bắt đầu!"
            )
        self._emit_status()

    def toggle_xa(self) -> None:
        if self.safe_mode:
            self.xa_running = False
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Xả Vàng (F3).")
            self._emit_status()
            return
        self.xa_running = not self.xa_running
        if self.xa_running:
            self.auto_running = True
            # Warn if all target champs have 0% odds at current level
            odds = self.live_pool.calc_targets_roll_odds(self.current_level, self.target_champs)
            if self.target_champs and odds["hit_any_pct"] <= 0.0:
                self.emit_log(f"⚠️ CẢNH BÁO CẤP ĐỘ (Lv{self.current_level}): 0% tỉ lệ ra tướng mục tiêu!")
            self.emit_log("🔥 ĐÃ BẬT XẢ VÀNG (F3): bỏ qua mốc ECO, tự dừng khi bắt tướng thất bại 3 lần.")
        else:
            self.emit_log("🛑 ĐÃ TẮT XẢ VÀNG.")
        self._emit_status()

    def toggle_roll(self) -> None:
        if self.safe_mode:
            self.auto_roll = False
            self.emit_log("🛡️ Safe Co-Pilot đang BẬT — đã khóa Tự động Roll (F4).")
            self._emit_status()
            return
        self.auto_roll = not self.auto_roll
        self.cfg.auto_roll_eco = self.auto_roll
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
        if self.orb_pickup_enabled:
            self.emit_log("✨ BẬT NHẶT ĐỒ: Tự nhặt bóng vật phẩm & xu vàng (giữ chuột trái để nhường tay).")
        else:
            self.emit_log("⏹️ TẮT NHẶT ĐỒ (vẫn giữ gợi ý Lõi & Mốc lên cấp trên Overlay).")
        self._emit_status()

    def toggle_flex(self) -> None:
        self.flex_enabled = not self.flex_enabled
        self.cfg.auto_flex_comp = self.flex_enabled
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
        self.cfg.agent_autoplay_enabled = self.agent_autoplay_enabled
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
                            if is_left_mouse_held():
                                break
                            self.controller.scout_next_board()
                            time.sleep(0.11)
                            frame = grab_region_bgr(scan_rect, reject_black=True)
                            if frame is not None:
                                red_bars = BoardVisionScanner.detect_red_hp_bars(frame, scan_rect[0], scan_rect[1], win["scale"])
                                hexes = self._get_active_board_hexes(win)
                                occ = BoardVisionScanner.map_bars_to_hexes(red_bars, hexes, win["scale"])
                                hex_items = {rc: 2 for rc in occ}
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

    def _compute_active_phase(self) -> str:
        lp_phase = self.live_pool.phase
        if lp_phase == "carousel":
            return "carousel"
        if self.state.in_combat or lp_phase == "combat":
            return "combat"
        return "planning"

    def _compute_eff_max_board(self) -> int:
        st_dict = self.state.to_dict()
        directives = AugmentDirectives.from_augments(
            st_dict.get("augments") or [],
            equipped_items=list(self.state.equipped_counts.keys()),
        )
        ovr = self.agent_executor.max_board_override
        if ovr is not None:
            return max(1, int(ovr))
        return max(1, int(st_dict.get("level") or self.current_level or 1) + directives.bonus_team_size)

    def _plan_with_context(self, eff_win: Dict[str, Any], phase: str) -> Tuple[List[AgentAction], int]:
        targets_snap, comp_snap = self._get_targets_snapshot()
        eff_max_board = self._compute_eff_max_board()
        gold_known = (self.current_gold is not None) and ((time.time() - self._last_gold_ok_ts) < 20.0)
        planned = self.fsm_planner.plan(
            self.state,
            eff_win,
            target_comp=comp_snap,
            target_champs=targets_snap,
            phase=phase,
            augment_choices=self._latest_aug_titles or None,
            loot_orbs_xy=self._latest_orbs_xy or None,
            llm_plan=self.llm_advisor.last_plan,
            enemy_side=self.enemy_carry_side,
            mirror_side=self.mirror_flipped,
            shop_locked=self.agent_executor.shop_locked,
            max_board_override=eff_max_board,
            camera_away=self.agent_executor.camera_away,
            rerolled_aug_slots=self.agent_executor.rerolled_aug_slots,
            bench_full_hint=self.agent_executor.bench_full_detected,
            gold_known=gold_known,
            orb_blacklist=self._orb_blacklist,
            swap_cooldown_pairs=self.agent_executor.get_swap_cooldown_pairs(),
            last_scout_ts=self.agent_executor.last_scout_ts,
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
        self.agent_executor.shadow_only = True
        self.unregister_hotkeys()
        self.llm_advisor.shutdown()

    # ---- Worker Thread 1: Auto Buy / Roll / Xả Vàng / Orb Pickup ----
    def _auto_buy_loop(self) -> None:
        xa_fail_streak = 0
        last_roll_ts = 0.0
        last_orb_ts = 0.0
        last_agent_step_ts = 0.0

        while not self._stop_event.is_set():
            # Keep user cursor velocity tracker continuously updated so stationary cursor never false-blocks
            self.controller.poll_user_mouse_activity()

            if self.safe_mode or (not self.auto_running and not self.orb_pickup_enabled and not self.agent_autoplay_enabled):
                time.sleep(0.12)
                continue

            if is_left_mouse_held():
                self._emit_status()
                time.sleep(0.08)
                continue

            try:
                win = self.roi.find_tft_window()
                if not win.get("found") or not self.roi.is_tft_foreground():
                    time.sleep(0.22)
                    continue

                eff_win = self._make_effective_window(win)
                shop_rect, shop_slots, gold_rect = self._get_active_shop_and_gold_rects(win)

                # Read Gold & Level cleanly (reject all-black frames)
                if self.cfg.auto_roi_standalone:
                    gold_wide_img = grab_region_bgr(win["gold_wide_rect"], reject_black=True)
                    gold = self.ocr.read_gold_with_coin_anchor(gold_wide_img) if gold_wide_img is not None else None
                else:
                    gold_img = grab_region_bgr(gold_rect, reject_black=True)
                    gold = self.ocr.read_gold(gold_img) if gold_img is not None else None
                if gold is not None:
                    self.current_gold = gold
                    self._last_gold_ok_ts = time.time()
                    self.state.update_hud(gold=gold)

                lvl_img = grab_region_bgr(win["level_rect"], reject_black=True)
                lvl = self.ocr.read_level(lvl_img) if lvl_img is not None else None
                if lvl is not None:
                    self.current_level = max(self.current_level, lvl)
                    self.state.update_hud(level=lvl)

                # Mode A: Unified 26-Op Computer-Use Closed-Loop Autoplay (when Agent Autoplay ON and not Xả Vàng rush)
                if self.agent_autoplay_enabled and not self.xa_running:
                    now = time.time()
                    if (now - last_agent_step_ts) >= max(0.28, self.cfg.roll_delay_ms / 1000.0):
                        # Advance tick timestamp immediately to prevent busy-spin when nothing to do!
                        last_agent_step_ts = now

                        # Fresh live Shop + Shop-Lock scan before planning
                        shop_bgr = grab_region_bgr(shop_rect, reject_black=True)
                        if shop_bgr is not None and not ShopTemplateScanner.is_sell_banner(shop_bgr):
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

                        phase = self._compute_active_phase()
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
                                        info = self.live_pool.record_midround_buy(ck)
                                        if info["reached_3star"]:
                                            self._remove_target_champ(ck)
                                            self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                elif at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
                                    ck = str(chosen.params.get("champ_key") or "")
                                    if ck and ck != "unknown":
                                        self.live_pool.record_midround_sell(ck, copies=1)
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
                                elif at in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT):
                                    self._latest_aug_titles = []
                                    self._aug_suppress_until = time.time() + (4.5 if at == ActionType.PICK_AUGMENT else 1.5)
                                    self.augment_hud_signal.emit([])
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
                                if self.controller.buy_shop_slot(slot_idx, shop_slots):
                                    bought_any = True
                                    xa_fail_streak = 0
                                    info = self.live_pool.record_midround_buy(ck)
                                    self.state.record_buy(ck)
                                    self.emit_log(
                                        f"🛒 Đã mua {info['display_name']} (ô #{slot_idx + 1}, {int(score * 100)}%) "
                                        f"• Sở hữu {info['bought']}/9 • Còn bể {info['remaining']}/{info['pool_total']}"
                                    )
                                    if info["reached_3star"]:
                                        self._remove_target_champ(ck)
                                        self.emit_log(f"⭐⭐⭐ [{info['display_name']}] đã đủ 9/9 bản sao — tự bỏ chọn!")
                                    time.sleep(0.06)

                            # Roll / Xả Vàng logic
                            now = time.time()
                            delay_s = max(0.12, self.cfg.roll_delay_ms / 1000.0)
                            if not bought_any and (now - last_roll_ts) >= delay_s:
                                if self.xa_running:
                                    if self.current_gold is not None and self.current_gold < 2:
                                        xa_fail_streak += 1
                                        if xa_fail_streak >= 3:
                                            self.xa_running = False
                                            self.emit_log("🛑 Tự dừng Xả Vàng (hết vàng / bắt thất bại 3 lần).")
                                    elif self.controller.can_act():
                                        self.controller.press_roll(win.get("roll_btn_pt"))
                                        last_roll_ts = now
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

    # ---- Worker Thread 2: Lightweight Pool, Shop Badges, Augment OCR & Item Craft Tracker ----
    def _live_tracker_loop(self) -> None:
        last_item_scan = 0.0
        last_shop_badge_scan = 0.0
        last_aug_scan = 0.0
        last_s_tier_ts = 0.0
        last_plan_ts = 0.0
        warned_3star: set[str] = set()
        last_aug_sig: str = ""

        while not self._stop_event.is_set():
            try:
                targets_snap, comp_snap = self._get_targets_snapshot()
                updated = self.live_pool.poll(targets_snap)
                win = self.roi.find_tft_window()
                eff_win = self._make_effective_window(win)
                is_fg = bool(win.get("found") and self.roi.is_tft_foreground())

                # Check 3-star opponent warnings & sync live local HP/Augments from TFTEoGStats.json
                if updated and not self.live_pool.is_match_finished:
                    me_pl = next((pl for pl in self.live_pool.players if pl.is_me), None)
                    if me_pl is not None:
                        self.state.update_hud(hp=me_pl.hp)
                        for aug_name in self.live_pool.local_augments:
                            self.state.add_augment(aug_name)
                    for w_msg in self.live_pool.get_three_star_warnings():
                        if w_msg not in warned_3star:
                            warned_3star.add(w_msg)
                            self.emit_log(w_msg)

                now = time.time()
                # Passive 5-slot shop badge & instant manual purchase detection (skip when Agent Autoplay already scanning!)
                if (
                    win.get("found")
                    and is_fg
                    and self.cfg.show_pool_hud
                    and not (self.agent_autoplay_enabled and not self.safe_mode)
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

                # Scan item bench, HUD OCR, board/bench units & 3-Augment OCR when TFT window is foreground
                bench_comps: List[str] = []
                if win.get("found") and is_fg and (now - last_item_scan) >= 1.2:
                    last_item_scan = now
                    cap_ts = time.time()
                    win_bgr = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                    if win_bgr is not None:
                        items = self.item_scanner.scan_slots(win_bgr, win["left"], win["top"], win["item_slots"])
                        self.state.update_hud(item_bench=items, capture_ts=cap_ts)
                        bench_comps = [it["key"] for it in items if it.get("is_component")]
                        advice = self.item_planner.get_item_craft_advice(
                            items,
                            comp_snap,
                            owned_board_champs=list(self.live_pool.live_own_board_copies.keys()),
                            equipped_counts=self.state.equipped_counts,
                        )
                        self.item_hud_signal.emit(advice)

                        def _crop(r):
                            cx0 = max(0, r[0] - win["left"])
                            cy0 = max(0, r[1] - win["top"])
                            return win_bgr[cy0 : cy0 + r[3], cx0 : cx0 + r[2]]

                        # Passive HUD OCR (Stage, Gold, Level, XP) with capture_ts freshness guard
                        st_val = self.ocr.read_stage(_crop(win["stage_rect"]))
                        cxp, mxp = self.ocr.read_xp(_crop(win["xp_rect"]))
                        g_val = None
                        l_val = None
                        if not (self.agent_autoplay_enabled and not self.safe_mode):
                            g_val = self.ocr.read_gold_with_coin_anchor(_crop(win["gold_wide_rect"]))
                            l_val = self.ocr.read_level(_crop(win["level_rect"]))
                            if g_val is not None:
                                self.current_gold = g_val
                                self._last_gold_ok_ts = cap_ts
                            if l_val is not None:
                                self.current_level = max(self.current_level, l_val)
                        self.state.update_hud(
                            stage=st_val,
                            gold=g_val,
                            level=l_val,
                            cur_xp=cxp,
                            max_xp=mxp,
                            capture_ts=cap_ts,
                        )
                        if g_val is not None or l_val is not None:
                            self._emit_status()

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
                                occ_hexes, eog_units, occ_bench, champ_roles, capture_ts=cap_ts
                            )

                        # Live 3-Augment OCR (planning only, requires >=2 DB matches >=0.55 to reject combat noise!)
                        if (
                            self.ocr.has_ddddocr
                            and not self.state.in_combat
                            and now >= self._aug_suppress_until
                            and (now - last_aug_scan) >= 1.4
                        ):
                            last_aug_scan = now
                            titles = self.ocr.detect_and_read_augment_cards(
                                win_bgr, win["left"], win["top"], win["augment_cards"]
                            )
                            if titles:
                                aug_res = self.augment_advisor.score_choices(titles, comp_snap, self.state.stage)
                                matched_cnt = sum(1 for ch in aug_res["choices"] if float(ch.get("confidence", 0.0)) >= 0.55)
                                if matched_cnt >= 2:
                                    self._latest_aug_titles = list(titles)
                                    sig = "|".join(titles)
                                    if sig != last_aug_sig:
                                        last_aug_sig = sig
                                        tags = []
                                        for ch in aug_res["choices"]:
                                            idx = ch["index"]
                                            col = "#34D399" if ch["tier"] == "S" else ("#38BDF8" if ch["tier"] == "A" else ("#FBBF24" if ch["tier"] == "B" else "#FB7185"))
                                            tags.append((win["augment_cards"][idx]["title_rect"], f"{ch['badge']} • {int(ch['score'])}đ", col))
                                        self.augment_hud_signal.emit(tags)
                                        self.emit_log(
                                            f"✨ Gợi ý 3 Lõi: 1) {aug_res['choices'][0]['name']} | "
                                            f"2) {aug_res['choices'][1]['name']} | 3) {aug_res['choices'][2]['name']} "
                                            f"→ Chọn #{aug_res['best_idx'] + 1} ({aug_res['best_name']})"
                                        )
                                elif last_aug_sig:
                                    self._latest_aug_titles = []
                                    last_aug_sig = ""
                                    self.augment_hud_signal.emit([])
                            elif last_aug_sig:
                                self._latest_aug_titles = []
                                last_aug_sig = ""
                                self.augment_hud_signal.emit([])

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

                # Update top 3 S-Tier 1-click comps every 4s
                if (now - last_s_tier_ts) >= 4.0 and self.db.comps:
                    last_s_tier_ts = now
                    top3 = self.comp_selector.suggest_top_s_tier(
                        bench_components=bench_comps,
                        owned_champs=list(self.live_pool.live_own_board_copies.keys()),
                    )
                    self.s_tier_signal.emit(top3)

                # Emit Pool & Win-Chance HUD snapshot
                summary = self.live_pool.get_live_summary(
                    level=self.current_level,
                    gold=self.current_gold or 0,
                    hp=self.state.hp,
                    target_comp=comp_snap,
                )
                odds = self.live_pool.calc_targets_roll_odds(self.current_level, targets_snap)
                summary["roll_odds"] = odds
                summary["window"] = eff_win
                summary["foreground"] = is_fg
                summary["target_champs"] = list(targets_snap)
                summary["shop_badges"] = [
                    self.live_pool.get_pool_info(ck) if ck else None
                    for ck in self._last_shop_keys
                ]
                self.pool_hud_signal.emit(summary)

            except Exception as exc:
                if (time.time() - self._last_tracker_err_ts) >= 10.0:
                    self._last_tracker_err_ts = time.time()
                    self.emit_log(f"⚠️ Luồng quan sát tự phục hồi: {exc}")

            time.sleep(0.20 if self.roi.last_window.get("found") else 0.75)

    # ---- Worker Thread 3: Riot Client Gameflow & Auto-Accept ----
    def _riot_gameflow_loop(self) -> None:
        last_phase: Optional[str] = None
        last_accept_ts = 0.0

        while not self._stop_event.is_set():
            try:
                riot_id, client_name = self.riot.get_player_identity()
                phase = self.riot.get_gameflow_phase()
                # TFT Standalone UE 5.7 keeps Riot Client REST at 'Lobby' even during live matches;
                # infer live 'InProgress' ONLY when TFTEoGStats.json is fresh, active (alive > 1), & TFT window open!
                if (
                    phase in ("Lobby", "None", None)
                    and not self.live_pool.is_match_finished
                    and self.live_pool.game_length_s > 0
                    and self.live_pool._eog_mtime > 0
                ):
                    if (time.time() - self.live_pool._eog_mtime) < 95.0 and self.roi.last_window.get("found"):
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

                # Auto Accept Ready Check (strictly disabled in Safe Co-Pilot mode; requires TFT foreground!)
                if not self.safe_mode and self.cfg.auto_accept and phase == "ReadyCheck" and (time.time() - last_accept_ts) > 2.5:
                    if self.riot.accept_ready_check_lcu():
                        last_accept_ts = time.time()
                        self.emit_log("🎯 Tự động chấp nhận trận đấu thành công (LCU)!")
                    else:
                        win = self.roi.find_tft_window()
                        if win.get("found") and self.roi.is_tft_foreground():
                            img = grab_region_bgr([win["left"], win["top"], win["width"], win["height"]], reject_black=True)
                            pt = BoardVisionScanner.detect_accept_button(img, win["left"], win["top"]) if img is not None else None
                            if pt is not None and self.controller.left_click(pt[0], pt[1]):
                                last_accept_ts = time.time()
                                self.emit_log("🎯 Phát hiện nút Chấp Nhận (TFT Standalone) — Đã bấm!")

                # Auto Toggle Bot & Full Match Lifecycle Reset on Match Start / End
                if phase != last_phase:
                    if phase == "InProgress":
                        self.reset_match_state()
                        if not self.safe_mode and self.cfg.auto_match_toggle and not self.auto_running:
                            self._ensure_autoplay_targets()
                            self.auto_running = True
                            self.agent_autoplay_enabled = True
                            self.agent_executor.shadow_only = False
                            self.emit_log("🚀 Vào trận đấu — Tự động bật Autoplay Agent (26 thao tác)!")
                            self._emit_status()
                    elif phase in ("WaitingForStats", "Lobby") and last_phase == "InProgress":
                        was_active = self.auto_running or self.xa_running or self.agent_autoplay_enabled
                        self.auto_running = False
                        self.xa_running = False
                        self.agent_autoplay_enabled = False
                        self.agent_executor.shadow_only = True
                        self.reset_match_state()
                        if was_active:
                            self.emit_log("🏁 Kết thúc trận — Tự động dừng Autoplay & đặt lại trạng thái cho ván mới!")
                            self._emit_status()

                last_phase = phase
            except Exception as exc:
                if (time.time() - self._last_riot_err_ts) >= 15.0:
                    self._last_riot_err_ts = time.time()
                    self.emit_log(f"⚠️ Luồng Riot Client tự phục hồi: {exc}")

            time.sleep(2.0)
