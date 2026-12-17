"""Closed-Loop Computer-Use Executor with Pre-Action Invariants, Post-Action Vision Verification & Anti-Loop Watchdog."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.game_constants import EXP_PER_LEVEL
from ..engine.controller import TFTActionController
from ..engine.game_state import TFTGameStateTracker
from ..vision.capture import grab_region_bgr
from ..vision.ocr import TFTOcrEngine
from ..vision.scanners import BoardVisionScanner, ShopTemplateScanner
from .actions import ActionInvariantValidator, ActionResult, ActionType, AgentAction
from .som_grounder import SetOfMarksGrounder

try:
    from ..vision.scanners import AugmentModalScanner
except ImportError:
    AugmentModalScanner = None  # type: ignore[assignment,misc]


class ClosedLoopExecutor:
    """Executes grounded symbolic TFT actions with:
      1) Anti-Loop Watchdog (3 consecutive failures -> 5s signature cooldown)
      2) Hard Gameplay Invariant Gate (ActionInvariantValidator)
      3) Safe Co-Pilot / Shadow Dry-Run Lock (0 Win32 inputs when safe_mode or shadow_only)
      4) Human Cursor Hand-Yield (LMB + 350ms idle grace)
      5) Post-Action Vision Verification (re-capture shop slot / board HP count / shop diff)
    """

    def __init__(
        self,
        controller: TFTActionController,
        grounder: SetOfMarksGrounder,
        state: TFTGameStateTracker,
        grab_fn: Optional[Callable[[Sequence[int]], Optional[np.ndarray]]] = None,
        enable_vision_verify: bool = True,
        shop_scanner: Optional[ShopTemplateScanner] = None,
        board_scanner: Optional[BoardVisionScanner] = None,
        ocr: Optional[TFTOcrEngine] = None,
        shadow_only: bool = True,
        cooldown_seconds: float = 5.0,
        max_failures_before_cooldown: int = 3,
    ) -> None:
        self.controller = controller
        self.grounder = grounder
        self.state = state
        self._grab_fn = grab_fn if grab_fn is not None else (grab_region_bgr if enable_vision_verify else None)
        self.shop_scanner = shop_scanner
        self.board_scanner = board_scanner or BoardVisionScanner()
        self.ocr = ocr
        self.shadow_only = bool(shadow_only)
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_failures_before_cooldown = int(max_failures_before_cooldown)

        self._max_board_override: Optional[int] = None
        self._max_board_override_lvl: int = 0
        self._max_board_override_exp: float = 0.0
        self.bench_full_detected: bool = False
        self.camera_away: bool = False
        self.shop_locked: bool = False
        self.last_scout_ts: float = 0.0
        self.rerolled_aug_slots: set[int] = set()
        self._reroll_fail_slots: Dict[int, int] = {}
        self._aug_round_key: Tuple[str, int] = ("", 0)
        self._swap_cooldowns: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
        self._remover_cooldowns: Dict[Tuple[str, Any], float] = {}
        self.history: List[ActionResult] = []
        self._fail_counts: Dict[str, int] = {}
        self._cooldowns: Dict[str, float] = {}

    @property
    def max_board_override(self) -> Optional[int]:
        """Temporary (8s TTL) & level-scoped board cap override — auto-clears on level-up or expiry."""
        if self._max_board_override is None:
            return None
        now = time.time()
        cur_lvl = int(getattr(self.state, "level", 1) or 1)
        if now >= self._max_board_override_exp or cur_lvl > self._max_board_override_lvl:
            self._max_board_override = None
            self._max_board_override_lvl = 0
            self._max_board_override_exp = 0.0
            return None
        return self._max_board_override

    @max_board_override.setter
    def max_board_override(self, value: Optional[int]) -> None:
        if value is None:
            self._max_board_override = None
            self._max_board_override_lvl = 0
            self._max_board_override_exp = 0.0
        else:
            self._max_board_override = max(1, int(value))
            self._max_board_override_lvl = int(getattr(self.state, "level", 1) or 1)
            self._max_board_override_exp = time.time() + 8.0

    def get_swap_cooldown_pairs(self, now: Optional[float] = None) -> set[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Return currently active recently-swapped hex pairs to suppress ping-pong swaps."""
        t = time.time() if now is None else now
        expired = [k for k, exp in self._swap_cooldowns.items() if t >= exp]
        for k in expired:
            del self._swap_cooldowns[k]
        return set(self._swap_cooldowns.keys())

    def reset(self) -> None:
        """Reset all match-scoped executor overrides, flags, Watchdog counters, cooldowns & history."""
        self._max_board_override = None
        self._max_board_override_lvl = 0
        self._max_board_override_exp = 0.0
        self.bench_full_detected = False
        self.camera_away = False
        self.shop_locked = False
        self.last_scout_ts = 0.0
        self.rerolled_aug_slots.clear()
        self._reroll_fail_slots.clear()
        self._aug_round_key = ("", 0)
        self._swap_cooldowns.clear()
        self._remover_cooldowns.clear()
        self._fail_counts.clear()
        self._cooldowns.clear()
        self.history.clear()

    def is_in_cooldown(self, signature: str, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        exp = self._cooldowns.get(signature, 0.0)
        if t < exp:
            return True
        if signature in self._cooldowns:
            del self._cooldowns[signature]
        return False

    def record_failure(self, signature: str, now: Optional[float] = None) -> bool:
        """Increment consecutive failure counter; returns True if cooldown was just triggered."""
        t = time.time() if now is None else now
        cnt = self._fail_counts.get(signature, 0) + 1
        if cnt >= self.max_failures_before_cooldown:
            self._cooldowns[signature] = t + self.cooldown_seconds
            self._fail_counts[signature] = 0
            return True
        self._fail_counts[signature] = cnt
        return False

    def record_success(self, signature: str) -> None:
        self._fail_counts.pop(signature, None)
        self._cooldowns.pop(signature, None)

    def get_remover_cooldown_locs(self, now: Optional[float] = None) -> set[Tuple[str, Any]]:
        t = time.time() if now is None else now
        expired = [k for k, exp in self._remover_cooldowns.items() if t >= exp]
        for k in expired:
            del self._remover_cooldowns[k]
        return set(self._remover_cooldowns.keys())

    def sync_augment_round(self, stage: str, picked_count: int) -> set[int]:
        """Reset per-round rerolled augment slots whenever stage bucket (2-1/3-2/4-2) or picked_count changes."""
        m = re.match(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$", str(stage or ""))
        s_num = int(m.group(1)) if m else 2
        bucket = "2-1" if s_num <= 2 else ("3-2" if s_num == 3 else "4-2")
        key = (bucket, max(0, int(picked_count or 0)))
        if key != self._aug_round_key:
            self._aug_round_key = key
            self.rerolled_aug_slots.clear()
            self._reroll_fail_slots.clear()
        return self.rerolled_aug_slots

    @staticmethod
    def _resolve_augment_rects(
        action: AgentAction,
        win: Dict[str, Any],
    ) -> Tuple[Optional[List[int]], Optional[List[int]], Optional[List[int]]]:
        p = action.params
        idx = int(p.get("index", -1))
        cards = win.get("augment_cards") or []
        card_fallback = cards[idx] if (0 <= idx < len(cards) and isinstance(cards[idx], dict)) else {}
        card_rect = p.get("card_rect") or card_fallback.get("card_rect")
        title_rect = p.get("title_rect") or card_fallback.get("title_rect")
        reroll_rect = p.get("reroll_rect") or card_fallback.get("reroll_rect")
        if reroll_rect is None and card_fallback.get("reroll_pt"):
            hs = float(win.get("hud_scale") or win.get("scale") or 1.0)
            rw, rh = max(36, int(round(92 * hs))), max(22, int(round(38 * hs)))
            rx, ry = int(card_fallback["reroll_pt"][0]), int(card_fallback["reroll_pt"][1])
            reroll_rect = [rx - rw // 2, ry - rh // 2, rw, rh]
        return (
            [int(v) for v in card_rect] if (card_rect and len(card_rect) == 4) else None,
            [int(v) for v in title_rect] if (title_rect and len(title_rect) == 4) else None,
            [int(v) for v in reroll_rect] if (reroll_rect and len(reroll_rect) == 4) else None,
        )

    def _record_history(self, result: ActionResult) -> ActionResult:
        self.history.append(result)
        if len(self.history) > 50:
            self.history = self.history[-50:]
        return result

    def _grab_rect(self, rect: Optional[List[int]]) -> Optional[np.ndarray]:
        if self._grab_fn is None or not rect or len(rect) != 4:
            return None
        try:
            return self._grab_fn([int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])])
        except Exception:
            return None

    def _is_item_slot_stacked(self, slot_idx: int) -> bool:
        """Return True if the item_bench entry at physical `slot_idx` is a stacked consumable (do not shift slots!)."""
        with self.state._lock:
            for i, it in enumerate(self.state.item_bench):
                if int(it.get("slot", i)) == slot_idx:
                    return it.get("stacked") is True
        return False

    @staticmethod
    def _img_diff_exceeds(pre: Optional[np.ndarray], post: Optional[np.ndarray], thresh: float) -> bool:
        if pre is None or post is None or pre.shape != post.shape:
            return False
        return float(np.abs(post.astype(np.float32) - pre.astype(np.float32)).mean()) >= thresh

    @staticmethod
    def _roi_digit_changed(pre: Optional[np.ndarray], post: Optional[np.ndarray]) -> bool:
        """Detect subtle digit-glyph changes on dark HUD ROIs via mean diff OR bright-pixel fraction."""
        if pre is None or post is None or pre.shape != post.shape or pre.size == 0:
            return False
        abs_diff = np.abs(post.astype(np.float32) - pre.astype(np.float32))
        if float(abs_diff.mean()) >= 1.4:
            return True
        max_ch_diff = abs_diff.max(axis=-1) if abs_diff.ndim == 3 else abs_diff
        return float(np.mean(max_ch_diff >= 40.0)) >= 0.006

    def step(
        self,
        action: AgentAction,
        win: Dict[str, Any],
        phase: str = "planning",
        max_board_size: Optional[int] = None,
        require_foreground: bool = True,
        log_trajectory: bool = False,
    ) -> ActionResult:
        t0 = time.perf_counter()
        self.grounder.attach_coordinates(win, action)
        if action.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) and action.params.get("xy"):
            action.dst_xy = (int(action.params["xy"][0]), int(action.params["xy"][1]))
        sig = action.signature

        # 1) Anti-Loop Watchdog gate
        if self.is_in_cooldown(sig):
            return self._record_history(
                ActionResult(
                    action=action,
                    status="cooldown",
                    verified=False,
                    detail=f"Tạm khóa {self.cooldown_seconds:.0f}s (Anti-Loop Watchdog)",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 2) Pre-execution invariant check
        state_dict = self.state.to_dict()
        eff_max_board = (
            max_board_size
            if max_board_size is not None
            else (self.max_board_override or max(1, int(state_dict.get("level") or 1)))
        )
        ok_inv, inv_reason = ActionInvariantValidator.validate(action, phase, state_dict, eff_max_board)
        if not ok_inv:
            triggered = self.record_failure(sig)
            return self._record_history(
                ActionResult(
                    action=action,
                    status="cooldown" if triggered else "blocked_invariant",
                    verified=False,
                    detail=inv_reason,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 3) Safe Co-Pilot / Shadow Dry-Run gate (ZERO Win32 inputs)
        if self.controller.safe_mode or self.shadow_only:
            return self._record_history(
                ActionResult(
                    action=action,
                    status="dry_run",
                    verified=True,
                    detail="Shadow Dry-Run (Safe Co-Pilot ON — 0 click Win32)",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 4) User hand-yield & TFT foreground gate
        if self.controller.is_user_busy():
            grace_ms = int(
                round(
                    (
                        getattr(self.controller, "dnd_idle_grace_s", 1.5)
                        if getattr(self.controller, "dnd_mode", False)
                        else getattr(self.controller, "user_idle_grace_s", 0.35)
                    )
                    * 1000
                )
            )
            return self._record_history(
                ActionResult(
                    action=action,
                    status="blocked_user_busy",
                    verified=False,
                    detail=f"Nhường người chơi (DND {grace_ms}ms / đang thao tác chuột-phím)",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )
        if require_foreground and not self.controller.roi.is_tft_foreground():
            return self._record_history(
                ActionResult(
                    action=action,
                    status="blocked_safe",
                    verified=False,
                    detail="Cửa sổ TFT chưa được focus",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 5) Capture pre-action baseline for post-action verification
        pre_shop = self._grab_rect(win.get("shop_rect")) if action.action_type == ActionType.ROLL_SHOP else None
        pre_slot_bgr: Optional[np.ndarray] = None
        if action.action_type == ActionType.BUY_SHOP and self._grab_fn is not None:
            slots = win.get("shop_slots") or []
            s_idx = int(action.params.get("slot", -1))
            if 0 <= s_idx < len(slots):
                pre_slot_bgr = self._grab_rect(slots[s_idx])
        pre_board_count: Optional[int] = None
        if action.action_type == ActionType.DEPLOY_BENCH_TO_BOARD and self._grab_fn is not None:
            b_img = self._grab_rect(win.get("board_scan_rect"))
            if b_img is not None:
                bars = self.board_scanner.detect_green_hp_bars(b_img, scale=float(win.get("scale") or 1.0))
                pre_board_count = len(bars)
        pre_bench_count: Optional[int] = None
        if action.action_type == ActionType.SELL_BENCH and self._grab_fn is not None:
            bc_img = self._grab_rect(win.get("bench_scan_rect"))
            if bc_img is not None:
                b_bars = self.board_scanner.detect_green_hp_bars(bc_img, scale=float(win.get("scale") or 1.0))
                pre_bench_count = len(b_bars)
        pre_xp_img: Optional[np.ndarray] = None
        pre_gold_img: Optional[np.ndarray] = None
        pre_lvl_img: Optional[np.ndarray] = None
        if action.action_type == ActionType.BUY_XP and self._grab_fn is not None:
            pre_xp_img = self._grab_rect(win.get("xp_rect"))
            pre_gold_img = self._grab_rect(win.get("gold_wide_rect") or win.get("gold_rect"))
            pre_lvl_img = self._grab_rect(win.get("level_rect"))
        pre_item_slot_img: Optional[np.ndarray] = None
        item_verify_rect: Optional[List[int]] = None
        if action.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR) and self._grab_fn is not None:
            i_slots = win.get("item_slots") or []
            chk_slot = (
                int(action.params.get("slot_idx", -1))
                if action.action_type == ActionType.EQUIP_ITEM
                else max(int(action.params.get("slot_a", -1)), int(action.params.get("slot_b", -1)))
            )
            # When multiple identical components sit on item_bench (e.g. Sword Overflow 4x BF Swords),
            # dragging a lower slot causes an identical icon to slide left into chk_slot!
            # Watching the rightmost occupied slot guarantees a real visual disappearance when ANY item leaves.
            occ_item_slots = [
                int(it.get("slot", i))
                for i, it in enumerate(state_dict.get("item_bench") or [])
                if 0 <= int(it.get("slot", i)) < len(i_slots)
            ]
            if occ_item_slots:
                chk_slot = max(chk_slot, max(occ_item_slots))
            if 0 <= chk_slot < len(i_slots):
                item_verify_rect = list(i_slots[chk_slot])
                pre_item_slot_img = self._grab_rect(item_verify_rect)
        armory_crop_rect: Optional[List[int]] = None
        pre_armory_img: Optional[np.ndarray] = None
        if action.action_type == ActionType.PICK_ARMORY and self._grab_fn is not None:
            if action.params.get("rect") and len(action.params["rect"]) == 4:
                armory_crop_rect = [int(v) for v in action.params["rect"]]
            elif action.dst_xy:
                sc = float(win.get("scale") or 1.0)
                rad = max(36, int(round(60 * sc)))
                armory_crop_rect = [int(action.dst_xy[0]) - rad, int(action.dst_xy[1]) - rad, rad * 2, rad * 2]
            else:
                a_slots = win.get("armory_slots") or []
                a_idx = int(action.params.get("index", -1))
                if 0 <= a_idx < len(a_slots) and a_slots[a_idx].get("rect"):
                    armory_crop_rect = list(a_slots[a_idx]["rect"])
            if armory_crop_rect is not None:
                pre_armory_img = self._grab_rect(armory_crop_rect)
        aug_card_rect: Optional[List[int]] = None
        aug_title_rect: Optional[List[int]] = None
        aug_reroll_rect: Optional[List[int]] = None
        pre_aug_card_img: Optional[np.ndarray] = None
        pre_aug_title_img: Optional[np.ndarray] = None
        pre_aug_reroll_img: Optional[np.ndarray] = None
        pre_reroll_avail: Optional[bool] = None
        if action.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) and self._grab_fn is not None:
            aug_card_rect, aug_title_rect, aug_reroll_rect = self._resolve_augment_rects(action, win)
            if action.action_type == ActionType.PICK_AUGMENT and aug_card_rect is not None:
                pre_aug_card_img = self._grab_rect(aug_card_rect)
            elif action.action_type == ActionType.REROLL_AUGMENT:
                if aug_title_rect is not None:
                    pre_aug_title_img = self._grab_rect(aug_title_rect)
                if aug_reroll_rect is not None:
                    pre_aug_reroll_img = self._grab_rect(aug_reroll_rect)
                    if (
                        pre_aug_reroll_img is not None
                        and AugmentModalScanner is not None
                        and callable(getattr(AugmentModalScanner, "detect_reroll_button_state", None))
                    ):
                        try:
                            hs_pre = float(win.get("hud_scale") or win.get("scale") or 1.0)
                            pre_reroll_avail, _conf = AugmentModalScanner.detect_reroll_button_state(pre_aug_reroll_img, hs_pre)
                        except Exception:
                            pre_reroll_avail = None

        # 6) Dispatch symbolic action to TFTActionController
        dispatched, dispatch_detail = self._dispatch(action, win)
        if not dispatched:
            # M6: Reconcile partial CRAFT_BIS_PAIR if drag #1 succeeded before drag #2 aborted
            if action.action_type == ActionType.CRAFT_BIS_PAIR:
                partial_slots = list(getattr(self.controller, "last_craft_consumed_slots", []) or [])
                if partial_slots:
                    first_slot = int(partial_slots[0])
                    comp_key = ""
                    with self.state._lock:
                        for i, it in enumerate(self.state.item_bench):
                            if int(it.get("slot", i)) == first_slot:
                                comp_key = str(it.get("key") or "")
                                break
                    self.state.consume_item_slots(partial_slots)
                    if comp_key:
                        self.state.add_unit_item(
                            str(action.params.get("zone", "board")),
                            action.params.get("loc"),
                            comp_key,
                        )
                    try:
                        self.controller.last_craft_consumed_slots = []
                    except Exception:
                        pass
            triggered = self.record_failure(sig)
            return self._record_history(
                ActionResult(
                    action=action,
                    status="cooldown" if triggered else "failed_verify",
                    verified=False,
                    detail=dispatch_detail or "Không thể gửi thao tác tới TFT",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 7) Post-action vision verification & state reconciliation
        verified, verify_detail = self._verify_and_update_state(
            action,
            win,
            pre_shop,
            pre_board_count,
            pre_slot_bgr=pre_slot_bgr,
            pre_xp_img=pre_xp_img,
            pre_gold_img=pre_gold_img,
            pre_lvl_img=pre_lvl_img,
            pre_armory_img=pre_armory_img,
            armory_crop_rect=armory_crop_rect,
            pre_bench_count=pre_bench_count,
            pre_item_slot_img=pre_item_slot_img,
            item_verify_rect=item_verify_rect,
            pre_aug_card_img=pre_aug_card_img,
            aug_card_rect=aug_card_rect,
            pre_aug_title_img=pre_aug_title_img,
            aug_title_rect=aug_title_rect,
            pre_aug_reroll_img=pre_aug_reroll_img,
            aug_reroll_rect=aug_reroll_rect,
            pre_reroll_avail=pre_reroll_avail,
        )
        if verified:
            self.record_success(sig)
        else:
            self.record_failure(sig)

        result = ActionResult(
            action=action,
            status="executed" if verified else "failed_verify",
            verified=verified,
            detail=verify_detail,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        if log_trajectory:
            try:
                self.state.append_jsonl_record({
                    "type": action.action_type.value,
                    "params": action.params,
                    "label": action.label,
                    "status": result.status,
                    "verified": result.verified,
                    "detail": result.detail,
                    "latency_ms": result.latency_ms,
                })
            except Exception:
                pass
        return self._record_history(result)

    def _dispatch(self, action: AgentAction, win: Dict[str, Any]) -> Tuple[bool, str]:
        at = action.action_type
        p = action.params
        c = self.controller

        if at == ActionType.BUY_SHOP:
            return c.buy_shop_slot(int(p.get("slot", 0)), win.get("shop_slots") or [], restore_cursor=False), "Mua tướng trong Shop"
        if at == ActionType.ROLL_SHOP:
            return c.press_roll(), "Nhấn phím D đổi Shop"
        if at == ActionType.BUY_XP:
            ok = c.press_buy_xp()
            if not ok and win.get("xp_btn_pt"):
                xpt = win["xp_btn_pt"]
                ok = c.press_buy_xp_or_click((int(xpt[0]), int(xpt[1])))
            return ok, "Nhấn phím F / Click nút mua XP"
        if at == ActionType.LOCK_SHOP:
            return (c.toggle_shop_lock(action.dst_xy) if action.dst_xy else False), "Khóa/Mở khóa Shop"
        if at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
            return (c.sell_at_point(action.dst_xy) if action.dst_xy else False), "Bán tướng bằng phím E"
        if at == ActionType.DEPLOY_BENCH_TO_BOARD:
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ Bench/Hex"
            return c.deploy_bench_to_board(action.src_xy, action.dst_xy), "Kéo tướng từ Bench lên sân"
        if at == ActionType.BENCH_FROM_BOARD:
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ Hex/Bench"
            return c.bench_from_board(action.src_xy, action.dst_xy), "Kéo tướng từ sân về Bench"
        if at == ActionType.SWAP_BOARD_UNITS:
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ 2 ô Hex"
            return c.swap_board_units(action.src_xy, action.dst_xy), "Đổi vị trí 2 ô trên sân"
        if at == ActionType.MIRROR_BOARD:
            occ = [tuple(x) for x in (p.get("occupied_hexes") or [])]
            swaps = c.mirror_board_units(occ, win.get("board_hexes") or {})
            return swaps > 0, f"Lật cánh {swaps} cặp tướng"
        if at == ActionType.INSPECT_UNIT:
            # Note: controller.inspect_unit_at applies -24*sc torso offset, so pass foot point (torso=False)!
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc", (0, 0)), torso=False)
            target_xy = foot_xy or action.dst_xy
            return (c.inspect_unit_at(target_xy) if target_xy else False), "Chuột phải soi thông tin tướng"
        if at == ActionType.CLOSE_INSPECT:
            return (c.close_inspect_panel(action.dst_xy) if action.dst_xy else False), "Đóng bảng Inspect"
        if at in (
            ActionType.EQUIP_ITEM,
            ActionType.USE_MAGNETIC_REMOVER,
            ActionType.USE_REFORGER,
            ActionType.USE_DUPLICATOR,
        ):
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ đồ/tướng"
            # Note: controller.equip_item_to_unit adds -24*sc torso offset, so pass foot point!
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc", (0, 0)), torso=False)
            return c.equip_item_to_unit(action.src_xy, foot_xy or action.dst_xy), f"Thao tác trang bị ({at.value})"
        if at == ActionType.CRAFT_BIS_PAIR:
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc", (0, 0)), torso=False)
            if not foot_xy:
                return False, "Thiếu tọa độ tướng nhận đồ"
            centers = self.grounder.item_centers(win)
            return (
                c.craft_item_pair_on_unit(int(p.get("slot_a", 0)), int(p.get("slot_b", 1)), centers, foot_xy),
                "Ghép 2 mảnh đồ BIS (thứ tự giảm dần)",
            )
        if at == ActionType.OPEN_ANVIL:
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ gói trang bị"
            return c.open_anvil_slot(action.src_xy, action.dst_xy), "Kéo gói trang bị ra giữa sân"
        if at == ActionType.PICK_ARMORY:
            return (c.pick_armory_slot(action.dst_xy) if action.dst_xy else False), "Chọn món trong Lò Rèn"
        if at == ActionType.PICK_AUGMENT:
            return (c.pick_augment(action.dst_xy) if action.dst_xy else False), "Chọn Lõi Công Nghệ"
        if at == ActionType.REROLL_AUGMENT:
            return (c.reroll_augment(action.dst_xy) if action.dst_xy else False), "Đổi Lõi Công Nghệ"
        if at == ActionType.CAROUSEL_MOVE:
            return (c.carousel_move_to(action.dst_xy) if action.dst_xy else False), "Điều hướng Đi Chợ"
        if at == ActionType.PICKUP_ORB:
            return (c.pickup_orb(action.dst_xy) if action.dst_xy else False), "Nhặt Hộp Báu Vật"
        if at == ActionType.SCOUT_NEXT_BOARD:
            return c.scout_next_board(), "Chuyển camera soi nhà đối thủ"
        if at == ActionType.RETURN_HOME_BOARD:
            return c.return_home_board(), "Quay về sân nhà [Space]"
        if at == ActionType.SOM_CLICK:
            return (c.left_click(action.dst_xy[0], action.dst_xy[1]) if action.dst_xy else False), "Click Set-of-Marks"
        return False, f"Thao tác chưa hỗ trợ: {at.value}"

    def _verify_and_update_state(
        self,
        action: AgentAction,
        win: Dict[str, Any],
        pre_shop: Optional[np.ndarray],
        pre_board_count: Optional[int],
        pre_slot_bgr: Optional[np.ndarray] = None,
        pre_xp_img: Optional[np.ndarray] = None,
        pre_gold_img: Optional[np.ndarray] = None,
        pre_lvl_img: Optional[np.ndarray] = None,
        pre_armory_img: Optional[np.ndarray] = None,
        armory_crop_rect: Optional[List[int]] = None,
        pre_bench_count: Optional[int] = None,
        pre_item_slot_img: Optional[np.ndarray] = None,
        item_verify_rect: Optional[List[int]] = None,
        pre_aug_card_img: Optional[np.ndarray] = None,
        aug_card_rect: Optional[List[int]] = None,
        pre_aug_title_img: Optional[np.ndarray] = None,
        aug_title_rect: Optional[List[int]] = None,
        pre_aug_reroll_img: Optional[np.ndarray] = None,
        aug_reroll_rect: Optional[List[int]] = None,
        pre_reroll_avail: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        at = action.action_type
        p = action.params

        # Verify BUY_SHOP via multi-step polling (empty slot OR disappearance delta)
        if at == ActionType.BUY_SHOP:
            ck = str(p.get("champ_key", ""))
            slot_idx = int(p.get("slot", 0))
            slots = win.get("shop_slots") or []
            if self._grab_fn is not None and 0 <= slot_idx < len(slots) and win.get("found"):
                bought_ok = False
                pre_f = pre_slot_bgr.astype(np.float32) if pre_slot_bgr is not None else None
                pre_mean = float(pre_f.mean()) if pre_f is not None else 0.0
                pre_std = float(pre_f.std()) if pre_f is not None else 0.0
                for _ in range(3):
                    time.sleep(0.080)
                    slot_bgr = self._grab_rect(slots[slot_idx])
                    if slot_bgr is None:
                        bought_ok = True
                        break
                    if ShopTemplateScanner.is_slot_empty(slot_bgr):
                        bought_ok = True
                        break
                    if pre_f is not None and slot_bgr.shape == pre_slot_bgr.shape:
                        post_f = slot_bgr.astype(np.float32)
                        mean_abs_diff = float(np.abs(post_f - pre_f).mean())
                        post_mean = float(post_f.mean())
                        post_std = float(post_f.std())
                        if mean_abs_diff >= 18.0 and (post_std < pre_std * 0.60 or post_mean < pre_mean - 16.0):
                            bought_ok = True
                            break
                if not bought_ok:
                    # C5: Only trigger bench_full_detected when tracked bench is genuinely near capacity (>=7)
                    if len(self.state.bench) >= 7:
                        self.bench_full_detected = True
                    return False, "Ô shop vẫn còn tướng sau khi click (có thể đầy hàng chờ hoặc thiếu vàng)"
            self.bench_full_detected = False
            self.state.clear_shop_slot(slot_idx)
            cost = int(p.get("cost") or 0)
            if cost > 0:
                self.state.update_hud(gold=max(0, self.state.gold - cost))
            if ck:
                self.state.record_buy(ck)
            return True, f"Đã xác minh mua {ck or f'ô {slot_idx + 1}'}"

        # Verify DEPLOY_BENCH_TO_BOARD via green HP bar count increase (3 x 90ms poll + TTL-scoped override)
        if at == ActionType.DEPLOY_BENCH_TO_BOARD:
            b_idx = int(p.get("bench_idx", 0))
            rc = (int(p.get("row", 0)), int(p.get("col", 0)))
            is_swap = f"{rc[0]},{rc[1]}" in (self.state.to_dict().get("board") or {})
            if self._grab_fn is not None and pre_board_count is not None and not is_swap and win.get("found"):
                increased = False
                last_count = pre_board_count
                for _ in range(3):
                    time.sleep(0.090)
                    b_img = self._grab_rect(win.get("board_scan_rect"))
                    if b_img is not None:
                        last_count = len(self.board_scanner.detect_green_hp_bars(b_img, scale=float(win.get("scale") or 1.0)))
                        if last_count > pre_board_count:
                            increased = True
                            break
                if not increased:
                    self.max_board_override = max(1, last_count)
                    return False, f"Số tướng trên sân không tăng ({last_count}) — tạm giới hạn max_board={self.max_board_override} (8s)"
            self.state.move_unit(("bench", b_idx), ("board", rc))
            self.bench_full_detected = False
            return True, f"Đã đưa tướng từ Bench #{b_idx + 1} lên ({rc[0]},{rc[1]})"

        # Verify ROLL_SHOP via 3 x 85ms polling + single calibrated Roll button click fallback on UE5 focus drop
        if at == ActionType.ROLL_SHOP:
            if self._grab_fn is not None and pre_shop is not None and win.get("found"):
                pre_f = pre_shop.astype(np.float32)
                changed = False
                for _ in range(3):
                    time.sleep(0.085)
                    post_shop = self._grab_rect(win.get("shop_rect"))
                    if post_shop is not None and post_shop.shape == pre_shop.shape:
                        diff = float(np.abs(post_shop.astype(np.float32) - pre_f).mean())
                        if diff >= 3.5:
                            changed = True
                            break
                if not changed and win.get("roll_btn_pt") and self.controller.can_act():
                    rpt = win["roll_btn_pt"]
                    if self.controller.press_roll_or_click((int(rpt[0]), int(rpt[1]))):
                        time.sleep(0.180)
                        post_shop = self._grab_rect(win.get("shop_rect"))
                        if post_shop is not None and post_shop.shape == pre_shop.shape:
                            diff = float(np.abs(post_shop.astype(np.float32) - pre_f).mean())
                            if diff >= 3.5:
                                changed = True
                if not changed:
                    return False, "Shop không đổi sau khi nhấn D & click nút Roll (hết vàng hoặc đang bị khóa)"
            self.state.update_hud(gold=max(0, self.state.gold - 2), shop=[None] * 5)
            return True, "Đã xác minh đổi Shop"

        # Verify BUY_XP via 2 x 90ms XP/Gold/Level digit diff + single calibrated XP button click fallback [H3 / P0-7]
        if at == ActionType.BUY_XP:
            if (
                self._grab_fn is not None
                and (pre_xp_img is not None or pre_gold_img is not None or pre_lvl_img is not None)
                and win.get("found")
            ):
                changed = False
                gold_rect = win.get("gold_wide_rect") or win.get("gold_rect")
                for _ in range(2):
                    time.sleep(0.090)
                    post_xp = self._grab_rect(win.get("xp_rect"))
                    post_gold = self._grab_rect(gold_rect)
                    post_lvl = self._grab_rect(win.get("level_rect"))
                    if (
                        self._roi_digit_changed(pre_xp_img, post_xp)
                        or self._roi_digit_changed(pre_gold_img, post_gold)
                        or self._roi_digit_changed(pre_lvl_img, post_lvl)
                    ):
                        changed = True
                        break
                if not changed and win.get("xp_btn_pt") and self.controller.can_act():
                    xpt = win["xp_btn_pt"]
                    if self.controller.press_buy_xp_or_click((int(xpt[0]), int(xpt[1]))):
                        time.sleep(0.120)
                        post_xp = self._grab_rect(win.get("xp_rect"))
                        post_gold = self._grab_rect(gold_rect)
                        post_lvl = self._grab_rect(win.get("level_rect"))
                        if (
                            self._roi_digit_changed(pre_xp_img, post_xp)
                            or self._roi_digit_changed(pre_gold_img, post_gold)
                            or self._roi_digit_changed(pre_lvl_img, post_lvl)
                        ):
                            changed = True
                if not changed:
                    return False, "XP/Vàng không đổi sau khi nhấn F & click nút Mua XP (có thể tối đa cấp hoặc thiếu vàng)"
            with self.state._lock:
                xp_cost = max(1, int(p.get("xp_cost") or 4))
                xp_gain = 4 + max(0, int(p.get("xp_bonus") or 0))
                new_gold = max(0, self.state.gold - xp_cost)
                if self.state.max_xp > 0:
                    new_xp = self.state.cur_xp + xp_gain
                    new_lvl = self.state.level
                    new_max_xp = self.state.max_xp
                    if new_xp >= new_max_xp and new_lvl < 10:
                        new_xp = max(0, new_xp - new_max_xp)
                        new_lvl += 1
                        new_max_xp = EXP_PER_LEVEL.get(new_lvl, new_max_xp)
                    self.state.update_hud(gold=new_gold, level=new_lvl, cur_xp=new_xp, max_xp=new_max_xp)
                else:
                    self.state.update_hud(gold=new_gold)
            return True, f"Đã xác minh mua XP (còn ~{self.state.gold}g)"

        # Verify PICK_ARMORY via 2 x 100ms polling for modal close (mean_abs_diff >= 10.0) [Track 1]
        if at == ActionType.PICK_ARMORY:
            if self._grab_fn is not None and pre_armory_img is not None and armory_crop_rect is not None and win.get("found"):
                closed = False
                for _ in range(2):
                    time.sleep(0.100)
                    post_arm = self._grab_rect(armory_crop_rect)
                    if self._img_diff_exceeds(pre_armory_img, post_arm, 10.0):
                        closed = True
                        break
                if not closed:
                    return False, "Bảng Lò Rèn/Gói Đồ chưa đóng sau khi click chọn"
            return True, f"Đã xác minh {action.label or 'chọn Armory'}"

        # Local state updates for all remaining deterministic moves
        if at == ActionType.SELL_BENCH:
            b_idx = int(p.get("bench_idx", -1))
            if self._grab_fn is not None and pre_bench_count is not None and pre_bench_count > 0 and win.get("found"):
                sold_ok = False
                sc = float(win.get("scale") or 1.0)
                for _ in range(2):
                    time.sleep(0.085)
                    bc_img = self._grab_rect(win.get("bench_scan_rect"))
                    if bc_img is not None:
                        cur_cnt = len(self.board_scanner.detect_green_hp_bars(bc_img, scale=sc))
                        if cur_cnt < pre_bench_count:
                            sold_ok = True
                            break
                if not sold_ok and action.dst_xy and win.get("shop_rect") and self.controller.can_act():
                    s_rect = win["shop_rect"]
                    sell_zone_xy = (int(s_rect[0] + s_rect[2] // 2), int(s_rect[1] + s_rect[3] // 2))
                    drag_start_xy = (int(action.dst_xy[0]), int(action.dst_xy[1]) - int(20 * sc))
                    if self.controller.drag_ue5(drag_start_xy, sell_zone_xy):
                        time.sleep(0.120)
                        bc_img = self._grab_rect(win.get("bench_scan_rect"))
                        if bc_img is not None:
                            cur_cnt = len(self.board_scanner.detect_green_hp_bars(bc_img, scale=sc))
                            if cur_cnt < pre_bench_count:
                                sold_ok = True
                if not sold_ok:
                    return False, f"Hàng chờ chưa giảm tướng sau phím E & kéo bán ({pre_bench_count} tướng)"
            removed = self.state.remove_bench_unit(b_idx)
            self.bench_full_detected = False
            if removed is not None:
                if removed.items:
                    self.state.return_items_to_bench(list(removed.items))
                unit_cost = max(1, int(p.get("cost") or 1))
                refund = unit_cost if removed.star <= 1 else (unit_cost * 3 if unit_cost == 1 else max(1, unit_cost * 3 - 1))
                self.state.update_hud(gold=self.state.gold + refund)
        elif at == ActionType.SELL_BOARD:
            rc = (int(p.get("row", -1)), int(p.get("col", -1)))
            removed = self.state.remove_board_unit(rc)
            self.bench_full_detected = False
            if removed is not None:
                if removed.items:
                    self.state.return_items_to_bench(list(removed.items))
                unit_cost = max(1, int(p.get("cost") or 1))
                refund = unit_cost if removed.star <= 1 else (unit_cost * 3 if unit_cost == 1 else max(1, unit_cost * 3 - 1))
                self.state.update_hud(gold=self.state.gold + refund)
        elif at == ActionType.BENCH_FROM_BOARD:
            rc = (int(p.get("row", 0)), int(p.get("col", 0)))
            self.state.move_unit(("board", rc), ("bench", int(p.get("bench_idx", 0))))
        elif at == ActionType.SWAP_BOARD_UNITS:
            src_rc = (int(p.get("src_row", 0)), int(p.get("src_col", 0)))
            dst_rc = (int(p.get("dst_row", 0)), int(p.get("dst_col", 0)))
            self.state.move_unit(("board", src_rc), ("board", dst_rc))
            self._swap_cooldowns[(src_rc, dst_rc)] = time.time() + 6.0
        elif at == ActionType.MIRROR_BOARD:
            self.state.mirror_board_state()
        elif at == ActionType.EQUIP_ITEM:
            # Verify item actually left its bench slot before mutating state (prevents repeated drag loops!)
            if self._grab_fn is not None and pre_item_slot_img is not None and item_verify_rect is not None and win.get("found"):
                moved_ok = False
                for _ in range(2):
                    time.sleep(0.085)
                    post_it = self._grab_rect(item_verify_rect)
                    if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0):
                        moved_ok = True
                        break
                if not moved_ok:
                    return False, "Món đồ vẫn còn nguyên trên khay sau khi kéo (có thể lệch ô tướng hoặc tướng đã đủ đồ)"
            slot_idx = int(p.get("slot_idx", -1))
            if slot_idx >= 0:
                self.state.consume_item_slots([slot_idx])
            item_key = str(p.get("item_key") or "")
            if item_key:
                self.state.add_unit_item(str(p.get("zone", "board")), p.get("loc"), item_key)
        elif at == ActionType.CRAFT_BIS_PAIR:
            if self._grab_fn is not None and pre_item_slot_img is not None and item_verify_rect is not None and win.get("found"):
                moved_ok = False
                for _ in range(2):
                    time.sleep(0.085)
                    post_it = self._grab_rect(item_verify_rect)
                    if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0):
                        moved_ok = True
                        break
                if not moved_ok:
                    return False, "Mảnh ghép vẫn còn nguyên trên khay sau khi kéo ghép BIS"
            sa = int(p.get("slot_a", -1))
            sb = int(p.get("slot_b", -1))
            consumed = [s for s in (sa, sb) if s >= 0]
            if consumed:
                self.state.consume_item_slots(consumed)
            try:
                self.controller.last_craft_consumed_slots = []
            except Exception:
                pass
            item_key = str(p.get("item_key") or "")
            if item_key:
                self.state.add_unit_item(str(p.get("zone", "board")), p.get("loc"), item_key)
        elif at == ActionType.USE_DUPLICATOR:
            slot_idx = int(p.get("slot_idx", -1))
            # H1: Do NOT delete/shift stacked consumable slot!
            if slot_idx >= 0 and not self._is_item_slot_stacked(slot_idx):
                self.state.consume_item_slots([slot_idx])
            ck = str(p.get("champ_key") or "")
            if ck:
                self.state.record_buy(ck)
        elif at == ActionType.USE_MAGNETIC_REMOVER:
            slot_idx = int(p.get("slot_idx", -1))
            # H1: Do NOT delete/shift stacked consumable slot!
            if slot_idx >= 0 and not self._is_item_slot_stacked(slot_idx):
                self.state.consume_item_slots([slot_idx])
            r_zone = str(p.get("zone", "board"))
            r_loc = p.get("loc")
            r_loc_norm = (int(r_loc[0]), int(r_loc[1])) if (r_zone == "board" and isinstance(r_loc, (list, tuple)) and len(r_loc) == 2) else r_loc
            self._remover_cooldowns[(r_zone, r_loc_norm)] = time.time() + 35.0
            removed_items = self.state.clear_unit_items(r_zone, r_loc)
            # In headless sim (_grab_fn is None), return items immediately; in live vision, let ItemBenchScanner sync true slots!
            if removed_items and self._grab_fn is None:
                self.state.return_items_to_bench(removed_items)
        elif at == ActionType.USE_REFORGER:
            slot_idx = int(p.get("slot_idx", -1))
            # H1: Do NOT delete/shift stacked consumable slot!
            if slot_idx >= 0 and not self._is_item_slot_stacked(slot_idx):
                self.state.consume_item_slots([slot_idx])
            r_zone = str(p.get("zone", "board"))
            r_loc = p.get("loc")
            r_loc_norm = (int(r_loc[0]), int(r_loc[1])) if (r_zone == "board" and isinstance(r_loc, (list, tuple)) and len(r_loc) == 2) else r_loc
            self._remover_cooldowns[(r_zone, r_loc_norm)] = time.time() + 35.0
            self.state.clear_unit_items(r_zone, r_loc)
        elif at == ActionType.OPEN_ANVIL:
            slot_idx = int(p.get("slot_idx", -1))
            if slot_idx >= 0:
                self.state.consume_item_slots([slot_idx])
        elif at == ActionType.SCOUT_NEXT_BOARD:
            self.camera_away = True
            self.last_scout_ts = time.time()
        elif at == ActionType.RETURN_HOME_BOARD:
            self.camera_away = False
        elif at == ActionType.LOCK_SHOP:
            self.shop_locked = not self.shop_locked
        elif at == ActionType.REROLL_AUGMENT:
            idx = int(p.get("index", -1))
            if (
                self._grab_fn is not None
                and (pre_aug_title_img is not None or pre_aug_reroll_img is not None)
                and win.get("found")
            ):
                rerolled_ok = False
                hs_post = float(win.get("hud_scale") or win.get("scale") or 1.0)
                has_btn_fn = bool(
                    AugmentModalScanner is not None
                    and callable(getattr(AugmentModalScanner, "detect_reroll_button_state", None))
                )
                for _ in range(3):
                    time.sleep(0.120)
                    title_changed = False
                    if pre_aug_title_img is not None and aug_title_rect is not None:
                        post_title = self._grab_rect(aug_title_rect)
                        if self._img_diff_exceeds(pre_aug_title_img, post_title, 7.5):
                            title_changed = True
                    btn_flipped = False
                    if pre_reroll_avail is True and aug_reroll_rect is not None and has_btn_fn:
                        post_rr = self._grab_rect(aug_reroll_rect)
                        if post_rr is not None:
                            try:
                                post_avail, _c = AugmentModalScanner.detect_reroll_button_state(post_rr, hs_post)
                                if post_avail is False:
                                    btn_flipped = True
                            except Exception:
                                pass
                    if title_changed or btn_flipped:
                        rerolled_ok = True
                        break
                if not rerolled_ok:
                    fails = self._reroll_fail_slots.get(idx, 0) + 1
                    self._reroll_fail_slots[idx] = fails
                    if fails >= 2 and 0 <= idx <= 2:
                        self.rerolled_aug_slots.add(idx)
                    return False, f"Ô Lõi #{idx + 1} không thay đổi sau khi bấm Đổi (lần {fails}/2)"
            if 0 <= idx <= 2:
                self.rerolled_aug_slots.add(idx)
                self._reroll_fail_slots.pop(idx, None)
            return True, f"Đã xác minh đổi Lõi #{idx + 1}"
        elif at == ActionType.PICK_AUGMENT:
            if (
                self._grab_fn is not None
                and pre_aug_card_img is not None
                and aug_card_rect is not None
                and win.get("found")
            ):
                closed = False
                for _ in range(3):
                    time.sleep(0.110)
                    post_card = self._grab_rect(aug_card_rect)
                    if self._img_diff_exceeds(pre_aug_card_img, post_card, 12.0):
                        closed = True
                        break
                if not closed:
                    return False, "Bảng chọn 3 Lõi chưa đóng sau khi click chọn"
            aug_name = str(p.get("name") or p.get("api_name") or "").strip()
            aug_api = str(p.get("api_name") or "").strip()
            if aug_name or aug_api:
                self.state.add_augment(aug_name or aug_api, canonical_key=aug_api)
            self.rerolled_aug_slots.clear()
            self._reroll_fail_slots.clear()
            return True, f"Đã xác minh chọn Lõi {aug_name or aug_api}"

        return True, f"Đã thực thi {action.label or at.value}"
