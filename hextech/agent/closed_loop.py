"""Closed-Loop Computer-Use Executor with Pre-Action Invariants, Post-Action Vision Verification & Anti-Loop Watchdog."""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..data.game_constants import EXP_PER_LEVEL, normalize_champ_key, normalize_item_key

try:
    from ..data.game_constants import MAX_XP_TO_LEVEL
except ImportError:
    MAX_XP_TO_LEVEL = {2: 2, 4: 3, 8: 4, 18: 5, 34: 6, 58: 7, 72: 8, 84: 9, 100: 10}
from ..engine.controller import TFTActionController
from ..engine.game_state import TFTGameStateTracker
from ..vision.capture import grab_region_bgr
from ..vision.ocr import TFTOcrEngine
from ..vision.scanners import BoardVisionScanner, ShopTemplateScanner
from .actions import PLANNING_ONLY_ACTIONS, ActionInvariantValidator, ActionResult, ActionType, AgentAction
from .som_grounder import BENCH_TORSO_OFFSET_REF, BOARD_ROW_TORSO_OFFSETS_REF, SetOfMarksGrounder

_CAMERA_AWAY_ALLOWED_ACTIONS = (
    ActionType.RETURN_HOME_BOARD,
    ActionType.SCOUT_NEXT_BOARD,
    ActionType.CAROUSEL_MOVE,
    ActionType.BUY_SHOP,
    ActionType.ROLL_SHOP,
    ActionType.BUY_XP,
    ActionType.LOCK_SHOP,
    ActionType.PICK_AUGMENT,
    ActionType.REROLL_AUGMENT,
    ActionType.PICK_ARMORY,
)

# Actions that leave the cursor hovering on a unit/item/shop card (dismiss UE 5.7 tooltips via safe park before verify)
_PARK_AFTER_DISPATCH_ACTIONS = frozenset({
    ActionType.DEPLOY_BENCH_TO_BOARD,
    ActionType.BENCH_FROM_BOARD,
    ActionType.SWAP_BOARD_UNITS,
    ActionType.EQUIP_ITEM,
    ActionType.CRAFT_BIS_PAIR,
    ActionType.USE_REFORGER,
    ActionType.USE_MAGNETIC_REMOVER,
    ActionType.USE_DUPLICATOR,
    ActionType.BUY_SHOP,
    ActionType.SELL_BENCH,
    ActionType.SELL_BOARD,
})

try:
    from ..vision.scanners import AugmentModalScanner
except ImportError:
    AugmentModalScanner = None  # type: ignore[assignment,misc]

try:
    from ..engine.planners import AugmentDirectives
except ImportError:
    AugmentDirectives = None  # type: ignore[assignment,misc]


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
        event_stream: Any = None,
        event_poll_fn: Optional[Callable[[], Any]] = None,
        match_threshold: float = 0.72,
    ) -> None:
        self.controller = controller
        self.grounder = grounder
        self.state = state
        self.enable_vision_verify: bool = bool(enable_vision_verify)
        self._grab_fn = grab_fn if grab_fn is not None else (grab_region_bgr if enable_vision_verify else None)
        self.shop_scanner = shop_scanner
        self.board_scanner = board_scanner or BoardVisionScanner()
        self.ocr = ocr
        self.shadow_only = bool(shadow_only)
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_failures_before_cooldown = int(max_failures_before_cooldown)
        self.event_stream = event_stream
        self._event_poll_fn = event_poll_fn
        self.match_threshold: float = float(match_threshold)

        self._post_roll_lock = threading.Lock()
        self.last_post_roll_shop_bgr: Optional[np.ndarray] = None
        self.last_post_roll_ts: float = 0.0

        self._max_board_override: Optional[int] = None
        self._max_board_override_lvl: int = 0
        self._max_board_override_exp: float = 0.0
        self._bench_full_until: float = 0.0
        self._bench_full_miss_streak: int = 0
        self.camera_away: bool = False
        self.shop_locked: bool = False
        self.last_scout_ts: float = 0.0
        self.last_scout_side: str = "center"
        self.rerolled_aug_slots: set[int] = set()
        self._reroll_fail_slots: Dict[int, int] = {}
        self._aug_round_key: Tuple[str, int] = ("", 0)
        self._swap_cooldowns: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
        self._swap_champ_cooldowns: Dict[str, float] = {}
        self._remover_cooldowns: Dict[Tuple[str, Any], float] = {}
        self._item_loc_fails: Dict[Tuple[str, Any], int] = {}
        self._item_loc_cooldowns: Dict[Tuple[str, Any], float] = {}
        self._item_loc_stage_key: str = ""
        self._shop_slot_fail_counts: Dict[Tuple[int, str], int] = {}
        self._shop_slot_cooldowns: Dict[Tuple[int, str], float] = {}
        self._shop_cd_stage: str = ""
        self._bench_inspect_fails: Dict[int, int] = {}
        self._bench_inspect_cd: Dict[int, float] = {}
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

    @property
    def bench_full_detected(self) -> bool:
        """Temporary (6s TTL) full-bench hint — auto-clears after expiry."""
        if self._bench_full_until <= 0.0:
            return False
        if time.time() >= self._bench_full_until:
            self._bench_full_until = 0.0
            return False
        return True

    @bench_full_detected.setter
    def bench_full_detected(self, value: bool) -> None:
        if value:
            self._bench_full_until = time.time() + 6.0
        else:
            self._bench_full_until = 0.0
            self._bench_full_miss_streak = 0

    def get_swap_cooldown_pairs(self, now: Optional[float] = None) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Return currently active recently-swapped hex pairs to suppress ping-pong swaps."""
        t = time.time() if now is None else now
        expired = [k for k, exp in self._swap_cooldowns.items() if t >= exp]
        for k in expired:
            del self._swap_cooldowns[k]
        return set(self._swap_cooldowns.keys())

    def get_active_swap_cooldowns(self, now: Optional[float] = None) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Alias returning active swap cooldown pairs for PositioningEngine.plan_next_swap()."""
        return self.get_swap_cooldown_pairs(now=now)

    def _poll_event_stream(self) -> None:
        if self._event_poll_fn is not None:
            try:
                self._event_poll_fn()
                return
            except Exception:
                pass
        if self.event_stream is not None and callable(getattr(self.event_stream, "poll", None)):
            try:
                self.event_stream.poll()
            except Exception:
                pass

    def get_swap_cooldown_champs(self, now: Optional[float] = None) -> Set[str]:
        """Return currently active recently-swapped champion keys to suppress per-round board shuffling."""
        t = time.time() if now is None else now
        expired = [k for k, exp in self._swap_champ_cooldowns.items() if t >= exp]
        for k in expired:
            del self._swap_champ_cooldowns[k]
        return set(self._swap_champ_cooldowns.keys())

    def set_post_roll_shop_bgr(self, bgr: Optional[np.ndarray], ts: Optional[float] = None) -> None:
        """Atomically store a settled post-roll shop capture and timestamp."""
        with self._post_roll_lock:
            self.last_post_roll_shop_bgr = bgr
            if bgr is None and ts is None:
                self.last_post_roll_ts = 0.0
            else:
                self.last_post_roll_ts = time.monotonic() if ts is None else float(ts)

    def clear_post_roll_shop_bgr(self) -> None:
        """Atomically clear any cached post-roll shop frame."""
        with self._post_roll_lock:
            self.last_post_roll_shop_bgr = None
            self.last_post_roll_ts = 0.0

    def consume_post_roll_shop_bgr(self, max_age_s: float = 0.25) -> Optional[np.ndarray]:
        """Atomically take and clear the cached post-roll shop frame if fresher than max_age_s."""
        with self._post_roll_lock:
            bgr = self.last_post_roll_shop_bgr
            ts = float(self.last_post_roll_ts or 0.0)
            self.last_post_roll_shop_bgr = None
            self.last_post_roll_ts = 0.0
        if bgr is None or ts <= 0.0:
            return None
        now_ref = time.time() if ts > 1_000_000_000.0 else time.monotonic()
        age = now_ref - ts
        if -0.05 <= age <= float(max_age_s):
            return bgr
        return None

    @staticmethod
    def _shop_slot_capture_rect(win: Dict[str, Any], s_idx: int) -> Optional[Sequence[int]]:
        """Exact unpadded 1/5th shop_rect slice matching ShopTemplateScanner.scan_shop(shop_bgr)."""
        if not (0 <= s_idx <= 4):
            return None
        s_rect = win.get("shop_rect")
        if (
            isinstance(s_rect, (list, tuple))
            and len(s_rect) == 4
            and int(s_rect[2]) >= 200
            and int(s_rect[3]) >= 40
        ):
            rx, ry, rw, rh = int(s_rect[0]), int(s_rect[1]), int(s_rect[2]), int(s_rect[3])
            sx = rx + int(s_idx * rw // 5)
            ex = rx + int((s_idx + 1) * rw // 5)
            return [sx, ry, max(1, ex - sx), rh]
        slots = win.get("shop_slots") or []
        if 0 <= s_idx < len(slots):
            return slots[s_idx]
        return None

    def reset(self) -> None:
        """Reset all match-scoped executor overrides, flags, Watchdog counters, cooldowns & history."""
        self._max_board_override = None
        self._max_board_override_lvl = 0
        self._max_board_override_exp = 0.0
        self.clear_post_roll_shop_bgr()
        self._bench_full_until = 0.0
        self._bench_full_miss_streak = 0
        self.camera_away = False
        self.shop_locked = False
        self.last_scout_ts = 0.0
        self.last_scout_side = "center"
        self.rerolled_aug_slots.clear()
        self._reroll_fail_slots.clear()
        self._aug_round_key = ("", 0)
        self._swap_cooldowns.clear()
        self._swap_champ_cooldowns.clear()
        self._remover_cooldowns.clear()
        self._item_loc_fails.clear()
        self._item_loc_cooldowns.clear()
        self._item_loc_stage_key = ""
        self._shop_slot_fail_counts.clear()
        self._shop_slot_cooldowns.clear()
        self._shop_cd_stage = ""
        self._bench_inspect_fails.clear()
        self._bench_inspect_cd.clear()
        self._fail_counts.clear()
        self._cooldowns.clear()
        self.history.clear()

    @staticmethod
    def _is_carousel_signature(signature: str) -> bool:
        return str(signature or "").startswith(ActionType.CAROUSEL_MOVE.value)

    def _effective_cooldown_s(self, signature: str) -> float:
        if self._is_carousel_signature(signature):
            return min(0.25, self.cooldown_seconds)
        return self.cooldown_seconds

    def is_in_cooldown(self, signature: str, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        exp = self._cooldowns.get(signature, 0.0)
        if exp > 0.0 and self._is_carousel_signature(signature):
            max_exp = t + min(0.25, self.cooldown_seconds)
            if exp > max_exp:
                exp = max_exp
                self._cooldowns[signature] = exp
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
            self._cooldowns[signature] = t + self._effective_cooldown_s(signature)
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

    @staticmethod
    def _normalize_item_loc_key(zone: Any, loc: Any) -> Optional[Tuple[str, Any]]:
        z = str(zone or "board")
        if z == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
            try:
                return ("board", (int(loc[0]), int(loc[1])))
            except (TypeError, ValueError):
                return None
        if z == "bench" and loc is not None:
            try:
                return ("bench", int(loc))
            except (TypeError, ValueError):
                return ("bench", loc)
        if loc is not None:
            return (z, loc)
        return None

    @staticmethod
    def _base_torso_offset_ref(zone: Any, loc: Any) -> float:
        z = str(zone or "board")
        if z == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
            try:
                r_idx = int(loc[0])
                if 0 <= r_idx < len(BOARD_ROW_TORSO_OFFSETS_REF):
                    return float(BOARD_ROW_TORSO_OFFSETS_REF[r_idx])
            except (TypeError, ValueError):
                pass
        elif z == "bench":
            return float(BENCH_TORSO_OFFSET_REF)
        return 14.0

    def _sync_item_cooldown_stage(self) -> None:
        st_cur = str(getattr(self.state, "stage", "") or "").strip()
        if st_cur and st_cur != self._item_loc_stage_key:
            if self._item_loc_stage_key:
                self._item_loc_fails.clear()
                self._item_loc_cooldowns.clear()
            self._item_loc_stage_key = st_cur

    def get_item_cooldown_locs(self, now: Optional[float] = None) -> Set[Tuple[str, Any]]:
        """Return active non-expired (zone, loc_norm) item-equip cooldown targets (clears on stage change)."""
        self._sync_item_cooldown_stage()
        t = time.time() if now is None else now
        expired = [k for k, exp in self._item_loc_cooldowns.items() if t >= exp]
        for k in expired:
            del self._item_loc_cooldowns[k]
        return set(self._item_loc_cooldowns.keys())

    def _record_item_loc_failure(self, loc_key: Optional[Tuple[str, Any]], now: Optional[float] = None) -> bool:
        if loc_key is None:
            return False
        self._sync_item_cooldown_stage()
        t = time.time() if now is None else now
        cnt = self._item_loc_fails.get(loc_key, 0) + 1
        if cnt >= 2:
            self._item_loc_cooldowns[loc_key] = t + 18.0
            self._item_loc_fails[loc_key] = 0
            return True
        self._item_loc_fails[loc_key] = cnt
        return False

    def _record_item_loc_success(self, loc_key: Optional[Tuple[str, Any]]) -> None:
        if loc_key is None:
            return
        self._item_loc_fails.pop(loc_key, None)
        self._item_loc_cooldowns.pop(loc_key, None)

    @staticmethod
    def _normalize_shop_cd_key(slot: Any, champ_key: Any) -> Optional[Tuple[int, str]]:
        try:
            s_idx = int(slot)
        except (TypeError, ValueError):
            return None
        if not (0 <= s_idx <= 4):
            return None
        ck = normalize_champ_key(str(champ_key or ""))
        return (s_idx, ck)

    def _sync_shop_cooldown_stage(self) -> None:
        st_cur = str(getattr(self.state, "stage", "") or "").strip()
        if st_cur and st_cur != self._shop_cd_stage:
            if self._shop_cd_stage:
                self._shop_slot_fail_counts.clear()
                self._shop_slot_cooldowns.clear()
            self._shop_cd_stage = st_cur

    def get_shop_cooldown_slots(self, now: Optional[float] = None) -> Set[Tuple[int, str]]:
        """Return active non-expired (slot, champ_key) shop cooldown entries (pruning expired & clearing on stage change)."""
        self._sync_shop_cooldown_stage()
        t = time.time() if now is None else now
        expired = [k for k, exp in self._shop_slot_cooldowns.items() if t >= exp]
        for k in expired:
            del self._shop_slot_cooldowns[k]
        return set(self._shop_slot_cooldowns.keys())

    def _record_shop_slot_failure(
        self,
        shop_key: Optional[Tuple[int, str]],
        now: Optional[float] = None,
    ) -> float:
        """Escalating per-(slot, champ_key) cooldown on failed BUY_SHOP verify: 1st fail -> 3.0s, 2nd+ -> 15.0s."""
        if shop_key is None:
            return 0.0
        self._sync_shop_cooldown_stage()
        t = time.time() if now is None else now
        cnt = self._shop_slot_fail_counts.get(shop_key, 0) + 1
        self._shop_slot_fail_counts[shop_key] = cnt
        cd_s = 3.0 if cnt == 1 else 15.0
        self._shop_slot_cooldowns[shop_key] = t + cd_s
        return cd_s

    def _clear_shop_slot_cooldown(self, slot_idx: int) -> None:
        """Clear fail counts & cooldowns for a specific shop slot after a verified purchase."""
        for store in (self._shop_slot_fail_counts, self._shop_slot_cooldowns):
            for k in [k for k in store if k[0] == slot_idx]:
                del store[k]

    def _clear_all_shop_slot_cooldowns(self) -> None:
        """Clear all per-slot shop fail counts & cooldowns (e.g. after verified ROLL_SHOP or freeing bench space)."""
        self._shop_slot_fail_counts.clear()
        self._shop_slot_cooldowns.clear()
        for store in (self._fail_counts, self._cooldowns):
            for sig_k in [k for k in store if str(k).startswith("buy_shop:")]:
                del store[sig_k]

    def get_uninspectable_bench_slots(self, now_mono: Optional[float] = None) -> Set[int]:
        """Return active bench slot indices cooling down after failed INSPECT_UNIT OCR."""
        t = time.monotonic() if now_mono is None else float(now_mono)
        expired = [idx for idx, exp in self._bench_inspect_cd.items() if t >= exp]
        for idx in expired:
            del self._bench_inspect_cd[idx]
        return set(self._bench_inspect_cd.keys())

    @staticmethod
    def _validate_with_unlock_guard(
        action: AgentAction,
        phase: str,
        state_dict: Dict[str, Any],
        max_board: int,
    ) -> Tuple[bool, str]:
        ok_inv, inv_reason = ActionInvariantValidator.validate(action, phase, state_dict, max_board)
        if (
            not ok_inv
            and action.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR)
            and bool(action.params.get("unlock_mission"))
            and str(action.params.get("zone", "board")) == "board"
        ):
            loc = action.params.get("loc")
            board_d = state_dict.get("board") or {}
            if isinstance(loc, (list, tuple)) and len(loc) == 2 and isinstance(board_d, dict):
                try:
                    rc_key = f"{int(loc[0])},{int(loc[1])}"
                except (TypeError, ValueError):
                    rc_key = ""
                u_t = board_d.get(rc_key)
                if isinstance(u_t, dict) and u_t.get("identity_verified", True) is False:
                    uk_t = normalize_champ_key(str(u_t.get("key") or ""))
                    st_t = int(u_t.get("star", 1))
                    if uk_t and uk_t != "unknown" and st_t >= 2:
                        same_star_cnt = sum(
                            1
                            for bu in board_d.values()
                            if normalize_champ_key(str(bu.get("key") or "")) == uk_t
                            and int(bu.get("star", 1)) >= 2
                        )
                        if same_star_cnt == 1:
                            patched_board = dict(board_d)
                            patched_board[rc_key] = {**u_t, "identity_verified": True}
                            patched_state = {**state_dict, "board": patched_board}
                            return ActionInvariantValidator.validate(action, phase, patched_state, max_board)
        return ok_inv, inv_reason

    def sync_augment_round(self, stage: str, picked_count: int, modal_open: bool = False) -> set[int]:
        """Reset per-round rerolled augment slots whenever stage bucket (2-1/3-2/4-2) or picked_count changes."""
        if modal_open:
            return self.rerolled_aug_slots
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

    def _get_item_slot_key(self, slot_idx: int) -> str:
        """Return normalized item_key at physical `slot_idx` in state.item_bench."""
        with self.state._lock:
            for i, it in enumerate(self.state.item_bench):
                if int(it.get("slot", i)) == slot_idx:
                    return normalize_item_key(str(it.get("key") or ""))
        return ""

    def _is_golden_remover_slot(self, action: AgentAction, slot_idx: int) -> bool:
        """Return True if USE_MAGNETIC_REMOVER is invoking an infinite/non-consumed Golden Item Remover."""
        if action.action_type != ActionType.USE_MAGNETIC_REMOVER:
            return False
        for raw_k in (action.params.get("item_key"), action.params.get("remover_key")):
            if raw_k and normalize_item_key(str(raw_k)) == "goldenitemremover":
                return True
        return slot_idx >= 0 and self._get_item_slot_key(slot_idx) == "goldenitemremover"

    @staticmethod
    def _is_item_slot_visually_empty(crop: Optional[np.ndarray]) -> bool:
        """Match ItemBenchScanner's dark low-contrast empty slot check (mean < 18 and std < 20)."""
        if crop is None or crop.size == 0:
            return True
        ch, cw = crop.shape[:2]
        pad = max(2, int(min(cw, ch) * 0.20))
        inn = crop[pad:-pad, pad:-pad] if (ch > pad * 2 and cw > pad * 2) else crop
        if inn.size == 0:
            return True
        return float(inn.mean()) < 18.0 and float(inn.std()) < 20.0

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

        # 1) Anti-Loop Watchdog, Per-(slot, champ_key) Shop Cooldown & Target-Scoped Item Cooldown gate
        shop_cd_key: Optional[Tuple[int, str]] = None
        if action.action_type == ActionType.BUY_SHOP:
            self._sync_shop_cooldown_stage()
            raw_s_cd = action.params.get("slot", -1)
            raw_ck_cd = action.params.get("champ_key")
            if not raw_ck_cd:
                try:
                    si_tmp = int(raw_s_cd)
                    with self.state._lock:
                        sh_tmp = list(self.state.shop or [])
                    if 0 <= si_tmp < len(sh_tmp) and sh_tmp[si_tmp]:
                        raw_ck_cd = sh_tmp[si_tmp]
                except (TypeError, ValueError):
                    pass
            shop_cd_key = self._normalize_shop_cd_key(raw_s_cd, raw_ck_cd)
            if shop_cd_key is not None and shop_cd_key in self.get_shop_cooldown_slots():
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="cooldown",
                        verified=False,
                        detail=f"Tạm khóa mua ô shop #{shop_cd_key[0] + 1} ({shop_cd_key[1] or '?'}) sau khi mua trượt",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
        item_loc_key: Optional[Tuple[str, Any]] = None
        if action.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR):
            self._sync_item_cooldown_stage()
            item_loc_key = self._normalize_item_loc_key(
                action.params.get("zone", "board"),
                action.params.get("loc"),
            )
            if item_loc_key is not None and item_loc_key in self.get_item_cooldown_locs():
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="cooldown",
                        verified=False,
                        detail=f"Tạm khóa 18s lắp đồ lên mục tiêu {item_loc_key} (sau 2 lần kéo trượt)",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
        if action.action_type == ActionType.INSPECT_UNIT and str(action.params.get("zone", "board")) == "bench":
            try:
                b_loc_cd = int(action.params.get("loc", -1))
            except (TypeError, ValueError):
                b_loc_cd = -1
            now_mono_cd = time.monotonic()
            exp_b_cd = self._bench_inspect_cd.get(b_loc_cd, 0.0)
            if exp_b_cd > now_mono_cd:
                rem_b_cd = exp_b_cd - now_mono_cd
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="cooldown",
                        verified=False,
                        detail=f"Tạm khóa {rem_b_cd:.1f}s soi Bench #{b_loc_cd + 1} sau khi OCR chưa đọc được",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
            if b_loc_cd in self._bench_inspect_cd:
                del self._bench_inspect_cd[b_loc_cd]
        if self.is_in_cooldown(sig):
            eff_cd = self._effective_cooldown_s(sig)
            cd_txt = f"{eff_cd:.2f}s" if eff_cd < 1.0 else f"{eff_cd:.0f}s"
            return self._record_history(
                ActionResult(
                    action=action,
                    status="cooldown",
                    verified=False,
                    detail=f"Tạm khóa {cd_txt} (Anti-Loop Watchdog)",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 2) Pre-execution invariant check (sync combat/planning phase into tracker first)
        if not self.shadow_only and hasattr(self.state, "update_phase"):
            try:
                self.state.update_phase(phase)
            except Exception:
                pass
        state_dict = self.state.to_dict()
        if max_board_size is not None:
            eff_max_board = max(1, int(max_board_size))
        elif self.max_board_override is not None:
            eff_max_board = self.max_board_override
        else:
            bonus_team = 0
            if AugmentDirectives is not None:
                try:
                    equipped = dict(getattr(self.state, "equipped_counts", None) or {})
                    try:
                        bonus_team = int(
                            AugmentDirectives.from_augments(
                                state_dict.get("augments") or [],
                                equipped_items=equipped,
                                item_bench=state_dict.get("item_bench") or [],
                            ).bonus_team_size
                        )
                    except TypeError:
                        bonus_team = int(
                            AugmentDirectives.from_augments(
                                state_dict.get("augments") or [],
                                equipped_items=equipped,
                            ).bonus_team_size
                        )
                except Exception:
                    bonus_team = 0
            eff_max_board = max(1, int(state_dict.get("level") or 1) + bonus_team)
        ok_inv, inv_reason = self._validate_with_unlock_guard(action, phase, state_dict, eff_max_board)
        if not ok_inv:
            is_temp_combat_block = phase == "combat" and (
                action.action_type in PLANNING_ONLY_ACTIONS
                or (
                    action.action_type
                    in (
                        ActionType.EQUIP_ITEM,
                        ActionType.CRAFT_BIS_PAIR,
                        ActionType.USE_DUPLICATOR,
                        ActionType.INSPECT_UNIT,
                    )
                    and str(action.params.get("zone", "board")) == "board"
                )
            )
            if is_temp_combat_block:
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="blocked_invariant",
                        verified=False,
                        detail=inv_reason,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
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

        # 4b) Camera-Away Gate: block home-board actions while camera is scouting an enemy board (no Watchdog penalty)
        if self.camera_away and action.action_type not in _CAMERA_AWAY_ALLOWED_ACTIONS:
            return self._record_history(
                ActionResult(
                    action=action,
                    status="blocked_safe",
                    verified=False,
                    detail="Camera đang ở sân địch — chặn thao tác sân nhà",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 5) Capture pre-action baseline for post-action verification
        if action.action_type in (ActionType.BUY_SHOP, ActionType.LOCK_SHOP):
            self.clear_post_roll_shop_bgr()
        pre_shop = self._grab_rect(win.get("shop_rect")) if action.action_type == ActionType.ROLL_SHOP else None
        pre_slot_bgr: Optional[np.ndarray] = None
        if action.action_type == ActionType.BUY_SHOP and self._grab_fn is not None:
            s_idx = int(action.params.get("slot", -1))
            pre_rect = self._shop_slot_capture_rect(win, s_idx)
            if pre_rect is not None:
                pre_slot_bgr = self._grab_rect(pre_rect)
                if pre_slot_bgr is not None and ShopTemplateScanner.is_slot_empty(pre_slot_bgr):
                    self.clear_post_roll_shop_bgr()
                    self.state.clear_shop_slot(s_idx)
                    return self._record_history(
                        ActionResult(
                            action=action,
                            status="failed_verify",
                            verified=False,
                            detail=f"Ô shop #{s_idx + 1} đã trống trước khi click — hủy thao tác mua",
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                        )
                    )
                expected_ck = normalize_champ_key(str(action.params.get("champ_key") or ""))
                if not expected_ck:
                    with self.state._lock:
                        sh_pre = list(self.state.shop or [])
                    if 0 <= s_idx < len(sh_pre) and sh_pre[s_idx]:
                        expected_ck = normalize_champ_key(str(sh_pre[s_idx]))
                if (
                    expected_ck
                    and self.enable_vision_verify
                    and self.shop_scanner is not None
                    and pre_slot_bgr is not None
                    and pre_slot_bgr.ndim >= 2
                    and pre_slot_bgr.shape[0] >= 40
                    and pre_slot_bgr.shape[1] >= 40
                    and hasattr(self.shop_scanner, "verify_single_slot")
                    and callable(getattr(self.shop_scanner, "verify_single_slot", None))
                    and bool(
                        getattr(self.shop_scanner, "_templates", None)
                        or getattr(self.shop_scanner, "templates", None)
                        or getattr(self.shop_scanner, "_name_index", None)
                    )
                ):
                    try:
                        matched, det_k, _det_s = self.shop_scanner.verify_single_slot(
                            pre_slot_bgr,
                            expected_ck,
                            threshold=float(getattr(self, "match_threshold", 0.72)),
                            use_nameplate_ocr=True,
                        )
                    except Exception:
                        matched, det_k = True, expected_ck
                    if not matched:
                        det_norm = normalize_champ_key(str(det_k)) if det_k else None
                        if not det_norm:
                            det_norm = None
                        with self.state._lock:
                            if 0 <= s_idx < len(self.state.shop):
                                self.state.shop[s_idx] = det_norm
                                if hasattr(self.state, "_touch_domain"):
                                    self.state._touch_domain("shop")
                        self.clear_post_roll_shop_bgr()
                        self.record_failure(sig)
                        return self._record_history(
                            ActionResult(
                                action=action,
                                status="aborted_changed",
                                verified=False,
                                detail=f"Ô shop #{s_idx + 1} đã đổi thành {det_norm or 'trống'} trước khi click — hủy mua để tránh chọn nhầm!",
                                latency_ms=int((time.perf_counter() - t0) * 1000),
                            )
                        )
        pre_board_count: Optional[int] = None
        pre_deploy_src_img: Optional[np.ndarray] = None
        deploy_src_rect: Optional[List[int]] = None
        pre_deploy_dst_img: Optional[np.ndarray] = None
        deploy_dst_rect: Optional[List[int]] = None
        if (
            action.action_type in (ActionType.DEPLOY_BENCH_TO_BOARD, ActionType.SELL_BOARD, ActionType.BENCH_FROM_BOARD)
            and self._grab_fn is not None
        ):
            b_img = self._grab_rect(win.get("board_scan_rect"))
            if b_img is not None:
                bars = self.board_scanner.detect_green_hp_bars(b_img, scale=float(win.get("scale") or 1.0))
                pre_board_count = len(bars)
            is_deploy_swap_pre = (
                action.action_type == ActionType.DEPLOY_BENCH_TO_BOARD
                and f"{int(action.params.get('row', -1))},{int(action.params.get('col', -1))}" in (state_dict.get("board") or {})
            )
            is_bench_swap_pre = (
                action.action_type == ActionType.BENCH_FROM_BOARD
                and str(int(action.params.get("bench_idx", -1))) in (state_dict.get("bench") or {})
            )
            if (is_deploy_swap_pre or is_bench_swap_pre) and win.get("found"):
                wl_d, wt_d = int(win.get("left", 0)), int(win.get("top", 0))
                wr_d = wl_d + int(win.get("width", 1920))
                wb_d = wt_d + int(win.get("height", 1080))
                half_d = 32
                if action.src_xy:
                    sx, sy = int(action.src_xy[0]), int(action.src_xy[1])
                    rx0, ry0 = max(wl_d, sx - half_d), max(wt_d, sy - half_d)
                    rx1, ry1 = min(wr_d, sx + half_d), min(wb_d, sy + half_d)
                    if (rx1 - rx0) >= 16 and (ry1 - ry0) >= 16:
                        deploy_src_rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
                        pre_deploy_src_img = self._grab_rect(deploy_src_rect)
                if action.dst_xy:
                    dx, dy = int(action.dst_xy[0]), int(action.dst_xy[1])
                    rx0, ry0 = max(wl_d, dx - half_d), max(wt_d, dy - half_d)
                    rx1, ry1 = min(wr_d, dx + half_d), min(wb_d, dy + half_d)
                    if (rx1 - rx0) >= 16 and (ry1 - ry0) >= 16:
                        deploy_dst_rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
                        pre_deploy_dst_img = self._grab_rect(deploy_dst_rect)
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
        pre_lock_state: Optional[bool] = None
        if action.action_type == ActionType.LOCK_SHOP and self._grab_fn is not None and win.get("found"):
            lock_bgr_pre = self._grab_rect(win.get("shop_lock_rect"))
            if lock_bgr_pre is not None:
                pre_lock_state = ShopTemplateScanner.is_shop_locked(lock_bgr_pre)
        pre_item_slot_img: Optional[np.ndarray] = None
        item_verify_rect: Optional[List[int]] = None
        pre_item_slot_2_img: Optional[np.ndarray] = None
        item_verify_rect_2: Optional[List[int]] = None
        if action.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR) and self._grab_fn is not None:
            i_slots = win.get("item_slots") or []
            if action.action_type == ActionType.EQUIP_ITEM:
                chk_slot = int(action.params.get("slot_idx", -1))
                action_slots = {chk_slot} if 0 <= chk_slot < len(i_slots) else set()
                need_n = 1
            else:
                sa_c = int(action.params.get("slot_a", -1))
                sb_c = int(action.params.get("slot_b", -1))
                chk_slot = max(sa_c, sb_c)
                action_slots = {s for s in (sa_c, sb_c) if 0 <= s < len(i_slots)}
                need_n = 2
            # When multiple identical components sit on item_bench (e.g. Sword Overflow 4x BF Swords),
            # dragging a lower slot causes an identical icon to slide left into chk_slot!
            # Watching the actual visually non-empty rightmost occupied slot(s) avoids phantom trailing empty slots
            # trapping EQUIP_ITEM / CRAFT_BIS_PAIR in diff == 0.0 loops!
            occ_sorted = sorted({
                int(it.get("slot", i))
                for i, it in enumerate(state_dict.get("item_bench") or [])
                if 0 <= int(it.get("slot", i)) < len(i_slots)
            })
            cand_desc = sorted(set(occ_sorted) | action_slots, reverse=True)
            grabbed_cache: Dict[int, Optional[np.ndarray]] = {}
            non_empty: List[Tuple[int, np.ndarray]] = []
            for s_cand in cand_desc:
                img_c = self._grab_rect(list(i_slots[s_cand]))
                grabbed_cache[s_cand] = img_c
                if img_c is not None and not self._is_item_slot_visually_empty(img_c):
                    non_empty.append((s_cand, img_c))
                    if len(non_empty) >= need_n:
                        break
            if non_empty:
                s1, img1 = non_empty[0]
                item_verify_rect = list(i_slots[s1])
                pre_item_slot_img = img1
                if need_n >= 2 and len(non_empty) >= 2:
                    s2, img2 = non_empty[1]
                    item_verify_rect_2 = list(i_slots[s2])
                    pre_item_slot_2_img = img2
            else:
                # Fallback to chk_slot (and second slot for CRAFT_BIS_PAIR) if all slots look dark/empty (e.g. synthetic dark mock)
                if 0 <= chk_slot < len(i_slots):
                    item_verify_rect = list(i_slots[chk_slot])
                    pre_item_slot_img = (
                        grabbed_cache[chk_slot] if chk_slot in grabbed_cache else self._grab_rect(item_verify_rect)
                    )
                if need_n >= 2 and len(cand_desc) >= 2:
                    prev_slot = next((s for s in cand_desc if s != chk_slot), -1)
                    if 0 <= prev_slot < len(i_slots):
                        item_verify_rect_2 = list(i_slots[prev_slot])
                        pre_item_slot_2_img = (
                            grabbed_cache[prev_slot]
                            if prev_slot in grabbed_cache
                            else self._grab_rect(item_verify_rect_2)
                        )
        elif action.action_type in (ActionType.USE_DUPLICATOR, ActionType.OPEN_ANVIL) and self._grab_fn is not None and win.get("found"):
            i_slots = win.get("item_slots") or []
            c_slot = int(action.params.get("slot_idx", -1))
            c_stacked = self._is_item_slot_stacked(c_slot) if c_slot >= 0 else False
            if 0 <= c_slot < len(i_slots):
                item_verify_rect = list(i_slots[c_slot])
                pre_item_slot_img = self._grab_rect(item_verify_rect)
            if not c_stacked:
                occ_sorted = sorted({
                    int(it.get("slot", i))
                    for i, it in enumerate(state_dict.get("item_bench") or [])
                    if 0 <= int(it.get("slot", i)) < len(i_slots)
                })
                if occ_sorted and occ_sorted[-1] != c_slot:
                    rm_rect = list(i_slots[occ_sorted[-1]])
                    rm_img = self._grab_rect(rm_rect)
                    if rm_img is not None and not self._is_item_slot_visually_empty(rm_img):
                        item_verify_rect_2 = rm_rect
                        pre_item_slot_2_img = rm_img
        pre_unit_strip_img: Optional[np.ndarray] = None
        unit_strip_rect: Optional[List[int]] = None
        if (
            action.action_type in (ActionType.USE_MAGNETIC_REMOVER, ActionType.USE_REFORGER)
            and self._grab_fn is not None
            and win.get("found")
        ):
            i_slots = win.get("item_slots") or []
            r_slot = int(action.params.get("slot_idx", -1))
            r_stacked = self._is_item_slot_stacked(r_slot) if r_slot >= 0 else False
            r_golden = self._is_golden_remover_slot(action, r_slot)
            if not r_stacked and not r_golden:
                if 0 <= r_slot < len(i_slots):
                    item_verify_rect = list(i_slots[r_slot])
                    pre_item_slot_img = self._grab_rect(item_verify_rect)
            elif action.dst_xy:
                sc_u = max(0.35, float(win.get("scale") or 1.0))
                ux, uy = int(action.dst_xy[0]), int(action.dst_xy[1])
                wl_u, wt_u = int(win.get("left", 0)), int(win.get("top", 0))
                wr_u = wl_u + int(win.get("width", 1920))
                wb_u = wt_u + int(win.get("height", 1080))
                rx0_u = int(round(ux - 36.0 * sc_u))
                ry0_u = int(round(uy - 58.0 * sc_u))
                rw_u = max(16, int(round(72.0 * sc_u)))
                rh_u = max(12, int(round(42.0 * sc_u)))
                x0_u, y0_u = max(wl_u, rx0_u), max(wt_u, ry0_u)
                x1_u, y1_u = min(wr_u, rx0_u + rw_u), min(wb_u, ry0_u + rh_u)
                if (x1_u - x0_u) >= 12 and (y1_u - y0_u) >= 10:
                    unit_strip_rect = [x0_u, y0_u, x1_u - x0_u, y1_u - y0_u]
                    pre_unit_strip_img = self._grab_rect(unit_strip_rect)
        pre_swap_occ: Optional[Set[Tuple[int, int]]] = None
        pre_swap_src_img: Optional[np.ndarray] = None
        swap_src_rect: Optional[List[int]] = None
        pre_swap_dst_img: Optional[np.ndarray] = None
        swap_dst_rect: Optional[List[int]] = None
        if action.action_type == ActionType.SWAP_BOARD_UNITS and self._grab_fn is not None and win.get("found"):
            sc_sw = max(0.35, float(win.get("scale") or 1.0))
            b_rect = win.get("board_scan_rect")
            b_img_sw = self._grab_rect(b_rect)
            if b_img_sw is not None and b_rect and len(b_rect) == 4:
                pre_bars = self.board_scanner.detect_green_hp_bars(
                    b_img_sw,
                    origin_x=int(b_rect[0]),
                    origin_y=int(b_rect[1]),
                    scale=sc_sw,
                )
                pre_swap_occ = set(
                    self.board_scanner.map_bars_to_hexes(
                        pre_bars,
                        win.get("board_hexes") or {},
                        sc_sw,
                    )
                )
                src_rc_sw = (int(action.params.get("src_row", 0)), int(action.params.get("src_col", 0)))
                dst_rc_sw = (int(action.params.get("dst_row", 0)), int(action.params.get("dst_col", 0)))
                if pre_swap_occ and src_rc_sw not in pre_swap_occ:
                    self._swap_cooldowns[(src_rc_sw, dst_rc_sw)] = time.time() + 20.0
                    triggered = self.record_failure(sig)
                    return self._record_history(
                        ActionResult(
                            action=action,
                            status="cooldown" if triggered else "failed_verify",
                            verified=False,
                            detail=f"Ô nguồn {src_rc_sw} không thấy tướng trên sân — hủy kéo đổi ô",
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                        )
                    )
            wl_s, wt_s = int(win.get("left", 0)), int(win.get("top", 0))
            wr_s = wl_s + int(win.get("width", 1920))
            wb_s = wt_s + int(win.get("height", 1080))
            half_sw = max(12, int(round(32.0 * sc_sw)))
            if action.src_xy:
                sx, sy = int(action.src_xy[0]), int(action.src_xy[1])
                rx0, ry0 = max(wl_s, sx - half_sw), max(wt_s, sy - half_sw)
                rx1, ry1 = min(wr_s, sx + half_sw), min(wb_s, sy + half_sw)
                if (rx1 - rx0) >= 16 and (ry1 - ry0) >= 16:
                    swap_src_rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
                    pre_swap_src_img = self._grab_rect(swap_src_rect)
            if action.dst_xy:
                dx, dy = int(action.dst_xy[0]), int(action.dst_xy[1])
                rx0, ry0 = max(wl_s, dx - half_sw), max(wt_s, dy - half_sw)
                rx1, ry1 = min(wr_s, dx + half_sw), min(wb_s, dy + half_sw)
                if (rx1 - rx0) >= 16 and (ry1 - ry0) >= 16:
                    swap_dst_rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
                    pre_swap_dst_img = self._grab_rect(swap_dst_rect)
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
        elif action.action_type == ActionType.OPEN_ANVIL and self._grab_fn is not None and win.get("found"):
            a_slots = win.get("armory_slots") or []
            if a_slots and isinstance(a_slots[0], dict) and a_slots[0].get("rect"):
                armory_crop_rect = list(a_slots[0]["rect"])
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
        orb_verify_rect: Optional[List[int]] = None
        pre_orb_img: Optional[np.ndarray] = None
        if action.action_type == ActionType.PICKUP_ORB and self._grab_fn is not None and win.get("found"):
            orb_anchor = (
                (int(action.params["xy"][0]), int(action.params["xy"][1]))
                if action.params.get("xy")
                else action.dst_xy
            )
            if orb_anchor is not None:
                sc_orb = max(0.35, float(win.get("scale") or 1.0))
                rad_orb = max(44, int(round(62.0 * sc_orb)))
                top_orb = max(72, int(round(105.0 * sc_orb)))
                ox_c, oy_c = int(orb_anchor[0]), int(orb_anchor[1])
                wl_o, wt_o = int(win.get("left", 0)), int(win.get("top", 0))
                wr_o = wl_o + int(win.get("width", 1920))
                wb_o = wt_o + int(win.get("height", 1080))
                rx0, ry0 = max(wl_o, ox_c - rad_orb), max(wt_o, oy_c - top_orb)
                rx1, ry1 = min(wr_o, ox_c + rad_orb), min(wb_o, oy_c + rad_orb)
                if (rx1 - rx0) >= 28 and (ry1 - ry0) >= 28:
                    orb_verify_rect = [rx0, ry0, rx1 - rx0, ry1 - ry0]
                    pre_orb_img = self._grab_rect(orb_verify_rect)

        # Capture pre-action TFT.log cursor drag timestamp for zero-overhead drag verification
        pre_drag_ts: float = 0.0
        if self.event_stream is not None and action.action_type in (
            ActionType.SWAP_BOARD_UNITS,
            ActionType.DEPLOY_BENCH_TO_BOARD,
        ):
            pre_drag_ts = float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0)

        # Row-aware torso offset + retry downward nudge (-10 ref px) + mid-craft Drag #1 fast-fail callback
        item_torso_offset_ref: Optional[float] = None
        verify_first_drag_fn: Optional[Callable[[], bool]] = None
        drag1_aborted: List[bool] = [False]
        if action.action_type in (ActionType.EQUIP_ITEM, ActionType.CRAFT_BIS_PAIR):
            base_torso = self._base_torso_offset_ref(
                action.params.get("zone", "board"),
                action.params.get("loc"),
            )
            if item_loc_key is not None and self._item_loc_fails.get(item_loc_key, 0) >= 1:
                item_torso_offset_ref = max(-4.0, base_torso - 10.0)
                action.params["retry_y_nudge"] = round(item_torso_offset_ref - base_torso, 2)
            else:
                item_torso_offset_ref = base_torso
            if (
                action.action_type == ActionType.CRAFT_BIS_PAIR
                and self._grab_fn is not None
                and pre_item_slot_img is not None
                and item_verify_rect is not None
                and win.get("found")
            ):
                _pre_img_ref = pre_item_slot_img
                _rect_ref = list(item_verify_rect)

                def _verify_drag1() -> bool:
                    post_1 = self._grab_rect(_rect_ref)
                    if post_1 is None:
                        return True
                    ok_1 = self._img_diff_exceeds(_pre_img_ref, post_1, 8.0)
                    if not ok_1:
                        drag1_aborted[0] = True
                    return ok_1

                verify_first_drag_fn = _verify_drag1

        # 6) Dispatch symbolic action to TFTActionController
        dispatched, dispatch_detail = self._dispatch(
            action,
            win,
            torso_offset_ref=item_torso_offset_ref,
            verify_first_drag_fn=verify_first_drag_fn,
        )
        if not dispatched:
            # M6: Reconcile partial CRAFT_BIS_PAIR if drag #1 succeeded before drag #2 aborted
            if action.action_type == ActionType.CRAFT_BIS_PAIR:
                partial_slots = list(getattr(self.controller, "last_craft_consumed_slots", []) or [])
                if partial_slots:
                    should_reconcile = True
                    if self._grab_fn is not None and pre_item_slot_img is not None and item_verify_rect is not None:
                        should_reconcile = self._img_diff_exceeds(
                            pre_item_slot_img,
                            self._grab_rect(item_verify_rect),
                            8.0,
                        )
                    if should_reconcile:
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
            if self.controller.is_user_busy():
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="blocked_user_busy",
                        verified=False,
                        detail=dispatch_detail or "Nhường người chơi trong lúc gửi thao tác",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
            if require_foreground and not self.controller.roi.is_tft_foreground():
                return self._record_history(
                    ActionResult(
                        action=action,
                        status="blocked_safe",
                        verified=False,
                        detail=dispatch_detail or "Cửa sổ TFT mất focus trong lúc gửi thao tác",
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
            if action.action_type == ActionType.BUY_SHOP:
                self._record_shop_slot_failure(shop_cd_key)
            loc_cd_trig = self._record_item_loc_failure(item_loc_key)
            triggered = self.record_failure(sig) or loc_cd_trig
            fail_detail = (
                "Mảnh ghép #1 không trúng tướng (hủy sớm trước khi kéo mảnh #2)"
                if drag1_aborted[0]
                else (dispatch_detail or "Không thể gửi thao tác tới TFT")
            )
            return self._record_history(
                ActionResult(
                    action=action,
                    status="cooldown" if triggered else "failed_verify",
                    verified=False,
                    detail=fail_detail,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            )

        # 6b) Humanized safe cursor parking right after dispatch (before verify) to dismiss UE 5.7 unit/item/shop hover tooltips
        if (
            not self.shadow_only
            and action.action_type in _PARK_AFTER_DISPATCH_ACTIONS
            and hasattr(self.controller, "park_cursor_safe")
        ):
            try:
                self.controller.park_cursor_safe(win)
            except Exception:
                pass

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
            pre_item_slot_2_img=pre_item_slot_2_img,
            item_verify_rect_2=item_verify_rect_2,
            pre_aug_card_img=pre_aug_card_img,
            aug_card_rect=aug_card_rect,
            pre_aug_title_img=pre_aug_title_img,
            aug_title_rect=aug_title_rect,
            pre_aug_reroll_img=pre_aug_reroll_img,
            aug_reroll_rect=aug_reroll_rect,
            pre_reroll_avail=pre_reroll_avail,
            pre_orb_img=pre_orb_img,
            orb_verify_rect=orb_verify_rect,
            pre_unit_strip_img=pre_unit_strip_img,
            unit_strip_rect=unit_strip_rect,
            pre_swap_occ=pre_swap_occ,
            pre_swap_src_img=pre_swap_src_img,
            swap_src_rect=swap_src_rect,
            pre_swap_dst_img=pre_swap_dst_img,
            swap_dst_rect=swap_dst_rect,
            pre_deploy_src_img=pre_deploy_src_img,
            deploy_src_rect=deploy_src_rect,
            pre_deploy_dst_img=pre_deploy_dst_img,
            deploy_dst_rect=deploy_dst_rect,
            pre_lock_state=pre_lock_state,
            pre_drag_ts=pre_drag_ts,
        )
        triggered = False
        if verified:
            self.record_success(sig)
            self._record_item_loc_success(item_loc_key)
            if action.action_type == ActionType.ROLL_SHOP:
                self._clear_all_shop_slot_cooldowns()
            elif action.action_type == ActionType.BUY_SHOP and shop_cd_key is not None:
                self._clear_shop_slot_cooldown(shop_cd_key[0])
        else:
            if action.action_type == ActionType.BUY_SHOP:
                self._record_shop_slot_failure(shop_cd_key)
            loc_cd_trig = self._record_item_loc_failure(item_loc_key)
            triggered = self.record_failure(sig) or loc_cd_trig

        result = ActionResult(
            action=action,
            status="executed" if verified else ("cooldown" if triggered else "failed_verify"),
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

    def _dispatch(
        self,
        action: AgentAction,
        win: Dict[str, Any],
        torso_offset_ref: Optional[float] = None,
        verify_first_drag_fn: Optional[Callable[[], bool]] = None,
    ) -> Tuple[bool, str]:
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
            occ = [
                (int(x[0]), int(x[1]))
                for x in (p.get("occupied_hexes") or [])
                if isinstance(x, (list, tuple)) and len(x) == 2
            ]
            b_hexes = win.get("board_hexes") or {}
            expected_pair_keys: Set[Tuple[int, int]] = set()
            for r, col in occ:
                if 0 <= r <= 3 and 0 <= col <= 6 and col != 3:
                    if b_hexes and ((r, col) not in b_hexes or (r, 6 - col) not in b_hexes):
                        continue
                    expected_pair_keys.add((r, min(col, 6 - col)))
            expected_pairs = len(expected_pair_keys)
            swaps = c.mirror_board_units(occ, b_hexes)
            mirrored_pairs = list(getattr(c, "last_mirrored_pairs", []) or [])
            try:
                c.last_mirrored_pairs = []
            except Exception:
                pass
            if swaps > 0:
                if mirrored_pairs:
                    try:
                        self.state.mirror_board_state(pairs=mirrored_pairs)
                    except TypeError:
                        for src_rc, dst_rc in mirrored_pairs:
                            self.state.move_unit(
                                ("board", (int(src_rc[0]), int(src_rc[1]))),
                                ("board", (int(dst_rc[0]), int(dst_rc[1]))),
                            )
                    if expected_pairs > 0 and len(mirrored_pairs) < expected_pairs:
                        return False, f"Lật cánh dở dang ({len(mirrored_pairs)}/{expected_pairs} cặp)"
                    return True, f"Lật cánh {len(mirrored_pairs)} cặp tướng"
                self.state.mirror_board_state()
                return True, f"Lật cánh {swaps} cặp tướng"
            return False, "Không thể lật cánh đội hình"
        if at == ActionType.INSPECT_UNIT:
            # Note: controller.inspect_unit_at applies row-aware torso offset, so pass foot point (torso=False)!
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=False)
            if foot_xy is None:
                return False, "Thiếu tọa độ tướng"
            eff_ins_off = (
                torso_offset_ref
                if torso_offset_ref is not None
                else self._base_torso_offset_ref(p.get("zone", "board"), p.get("loc"))
            )
            try:
                ok_ins = c.inspect_unit_at(foot_xy, torso_offset_ref=eff_ins_off)
            except TypeError:
                ok_ins = c.inspect_unit_at(foot_xy)
            return ok_ins, "Chuột phải soi thông tin tướng"
        if at == ActionType.CLOSE_INSPECT:
            return (c.close_inspect_panel(action.dst_xy) if action.dst_xy else False), "Đóng bảng Inspect"
        if at in (
            ActionType.EQUIP_ITEM,
            ActionType.USE_MAGNETIC_REMOVER,
            ActionType.USE_REFORGER,
            ActionType.USE_DUPLICATOR,
        ):
            if not action.src_xy:
                return False, "Thiếu tọa độ đồ"
            # Note: controller.equip_item_to_unit applies row-aware torso offset, so pass foot point!
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=False)
            if foot_xy is None:
                return False, "Thiếu tọa độ tướng"
            eff_eq_off = (
                torso_offset_ref
                if torso_offset_ref is not None
                else self._base_torso_offset_ref(p.get("zone", "board"), p.get("loc"))
            )
            try:
                ok_eq = c.equip_item_to_unit(action.src_xy, foot_xy, torso_offset_ref=eff_eq_off)
            except TypeError:
                ok_eq = c.equip_item_to_unit(action.src_xy, foot_xy)
            return ok_eq, f"Thao tác trang bị ({at.value})"
        if at == ActionType.CRAFT_BIS_PAIR:
            foot_xy = self.grounder.resolve_unit_point(win, str(p.get("zone", "board")), p.get("loc"), torso=False)
            if foot_xy is None:
                return False, "Thiếu tọa độ tướng"
            centers = self.grounder.item_centers(win)
            eff_cr_off = (
                torso_offset_ref
                if torso_offset_ref is not None
                else self._base_torso_offset_ref(p.get("zone", "board"), p.get("loc"))
            )
            try:
                ok_cr = c.craft_item_pair_on_unit(
                    int(p.get("slot_a", 0)),
                    int(p.get("slot_b", 1)),
                    centers,
                    foot_xy,
                    verify_first_drag_fn=verify_first_drag_fn,
                    torso_offset_ref=eff_cr_off,
                )
            except TypeError:
                ok_cr = c.craft_item_pair_on_unit(
                    int(p.get("slot_a", 0)),
                    int(p.get("slot_b", 1)),
                    centers,
                    foot_xy,
                )
            return ok_cr, "Ghép 2 mảnh đồ BIS (thứ tự giảm dần)"
        if at == ActionType.OPEN_ANVIL:
            if not (action.src_xy and action.dst_xy):
                return False, "Thiếu tọa độ gói trang bị"
            msg = (
                "Kéo vật phẩm mở Lò Rèn / Nâng cấp lên tướng mục tiêu"
                if p.get("loc") is not None
                else "Kéo gói trang bị ra giữa sân"
            )
            return c.open_anvil_slot(action.src_xy, action.dst_xy), msg
        if at == ActionType.PICK_ARMORY:
            return (c.pick_armory_slot(action.dst_xy) if action.dst_xy else False), "Chọn món trong Lò Rèn"
        if at == ActionType.PICK_AUGMENT:
            return (c.pick_augment(action.dst_xy) if action.dst_xy else False), "Chọn Lõi Công Nghệ"
        if at == ActionType.REROLL_AUGMENT:
            return (c.reroll_augment(action.dst_xy) if action.dst_xy else False), "Đổi Lõi Công Nghệ"
        if at == ActionType.CAROUSEL_MOVE:
            return (c.carousel_move_to(action.dst_xy) if action.dst_xy else False), "Điều hướng Đi Chợ"
        if at == ActionType.PICKUP_ORB:
            click_xy = (
                (int(p["click_xy"][0]), int(p["click_xy"][1]))
                if p.get("click_xy")
                else action.dst_xy
            )
            return (c.pickup_orb(click_xy) if click_xy else False), "Nhặt Hộp Báu Vật"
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
        pre_item_slot_2_img: Optional[np.ndarray] = None,
        item_verify_rect_2: Optional[List[int]] = None,
        pre_orb_img: Optional[np.ndarray] = None,
        orb_verify_rect: Optional[List[int]] = None,
        pre_unit_strip_img: Optional[np.ndarray] = None,
        unit_strip_rect: Optional[List[int]] = None,
        pre_swap_occ: Optional[Set[Tuple[int, int]]] = None,
        pre_swap_src_img: Optional[np.ndarray] = None,
        swap_src_rect: Optional[List[int]] = None,
        pre_swap_dst_img: Optional[np.ndarray] = None,
        swap_dst_rect: Optional[List[int]] = None,
        pre_deploy_src_img: Optional[np.ndarray] = None,
        deploy_src_rect: Optional[List[int]] = None,
        pre_deploy_dst_img: Optional[np.ndarray] = None,
        deploy_dst_rect: Optional[List[int]] = None,
        pre_lock_state: Optional[bool] = None,
        pre_drag_ts: float = 0.0,
    ) -> Tuple[bool, str]:
        at = action.action_type
        p = action.params

        # Verify BUY_SHOP via multi-step polling (empty slot OR disappearance delta + single-slot card-gone check)
        if at == ActionType.BUY_SHOP:
            self.clear_post_roll_shop_bgr()
            ck = str(p.get("champ_key", ""))
            slot_idx = int(p.get("slot", 0))
            expected_ck = normalize_champ_key(ck)
            if not expected_ck:
                with self.state._lock:
                    sh_cur = list(self.state.shop or [])
                if 0 <= slot_idx < len(sh_cur) and sh_cur[slot_idx]:
                    expected_ck = normalize_champ_key(str(sh_cur[slot_idx]))
            post_rect = self._shop_slot_capture_rect(win, slot_idx)
            if self._grab_fn is not None and post_rect is not None and win.get("found"):
                bought_ok = False
                valid_grabs = 0
                pre_f = pre_slot_bgr.astype(np.float32) if pre_slot_bgr is not None else None
                pre_mean = float(pre_f.mean()) if pre_f is not None else 0.0
                pre_std = float(pre_f.std()) if pre_f is not None else 0.0
                for poll_wait in (0.040, 0.065, 0.090):
                    if poll_wait > 0.0:
                        time.sleep(poll_wait)
                    slot_bgr = self._grab_rect(post_rect)
                    if slot_bgr is None:
                        continue
                    valid_grabs += 1
                    if ShopTemplateScanner.is_slot_empty(slot_bgr):
                        bought_ok = True
                        break
                    if pre_f is not None and slot_bgr.shape == pre_slot_bgr.shape:
                        post_f = slot_bgr.astype(np.float32)
                        mean_abs_diff = float(np.abs(post_f - pre_f).mean())
                        post_mean = float(post_f.mean())
                        post_std = float(post_f.std())
                        if mean_abs_diff >= 18.0 and (post_std < pre_std * 0.60 or post_mean < pre_mean - 16.0):
                            still_same = False
                            if (
                                expected_ck
                                and self.shop_scanner is not None
                                and hasattr(self.shop_scanner, "verify_single_slot")
                                and callable(getattr(self.shop_scanner, "verify_single_slot", None))
                            ):
                                try:
                                    v_chk = self.shop_scanner.verify_single_slot(
                                        slot_bgr, expected_ck, use_nameplate_ocr=False
                                    )
                                    still_same = bool(v_chk[0]) if isinstance(v_chk, (tuple, list)) else bool(v_chk)
                                except Exception:
                                    still_same = False
                            if not still_same:
                                bought_ok = True
                                break
                if valid_grabs == 0:
                    return False, "Không chụp được ảnh ô shop sau khi click (valid_grabs=0)"
                if not bought_ok:
                    # Trigger bench_full_detected (6s TTL) when gold >= cost AND (len >= 8 or >= 2 misses at ANY bench len)
                    cost_chk = int(p.get("cost") or 0)
                    with self.state._lock:
                        cur_gold = int(self.state.gold)
                        cur_bench_len = len(self.state.bench)
                    if cur_gold >= cost_chk:
                        self._bench_full_miss_streak += 1
                        if cur_bench_len >= 8 or self._bench_full_miss_streak >= 2:
                            self.bench_full_detected = True
                    else:
                        self._bench_full_miss_streak = 0
                    return False, "Ô shop vẫn còn tướng sau khi click (có thể đầy hàng chờ hoặc thiếu vàng)"
            self.bench_full_detected = False
            self.state.clear_shop_slot(slot_idx)
            cost = int(p.get("cost") or 0)
            if cost > 0:
                with self.state._lock:
                    self.state.update_hud(gold=max(0, self.state.gold - cost))
            if ck:
                self.state.record_buy(ck)
            return True, f"Đã xác minh mua {ck or f'ô {slot_idx + 1}'}"

        # Verify DEPLOY_BENCH_TO_BOARD via green HP bar count increase + ETFTCursorStyle::Drag corroboration or 64x64 swap patch diff
        if at == ActionType.DEPLOY_BENCH_TO_BOARD:
            b_idx = int(p.get("bench_idx", 0))
            rc = (int(p.get("row", 0)), int(p.get("col", 0)))
            is_swap = f"{rc[0]},{rc[1]}" in (self.state.to_dict().get("board") or {})
            drag_track_active = bool(
                self.event_stream is not None
                and bool(getattr(self.event_stream, "in_match", False))
                and pre_drag_ts > 0.0
            )
            if is_swap and drag_track_active:
                drag_seen = float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts
                if not drag_seen:
                    for _ in range(2):
                        time.sleep(0.045)
                        self._poll_event_stream()
                        if float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts:
                            drag_seen = True
                            break
                if not drag_seen:
                    return False, "TFT.log không ghi nhận sự kiện kéo chuột khi thay tướng (drag trượt) — giữ nguyên vị trí"
            if self._grab_fn is not None and win.get("found"):
                if not is_swap and pre_board_count is not None:
                    increased = False
                    last_count = pre_board_count
                    valid_polls = 0
                    drag_seen = bool(
                        drag_track_active
                        and float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts
                    )
                    for _ in range(3):
                        time.sleep(0.090)
                        b_img = self._grab_rect(win.get("board_scan_rect"))
                        if b_img is not None:
                            valid_polls += 1
                            last_count = len(self.board_scanner.detect_green_hp_bars(b_img, scale=float(win.get("scale") or 1.0)))
                            if last_count > pre_board_count:
                                increased = True
                                break
                        if drag_track_active and not drag_seen:
                            self._poll_event_stream()
                            if float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts:
                                drag_seen = True
                    if not increased:
                        if valid_polls == 0:
                            return False, "Không chụp được ảnh sân đấu sau khi kéo tướng (valid_polls=0)"
                        if pre_board_count == 0:
                            # Never clamp max_board_override=1 for 8s on transiently empty post-combat frames!
                            return False, f"Chưa thấy thanh máu tướng trên sân ({last_count}) sau giao tranh — không khóa max_board"
                        if drag_track_active and not drag_seen:
                            return False, "TFT.log không ghi nhận sự kiện kéo tướng từ Bench (drag trượt)"
                        if last_count >= max(1, pre_board_count):
                            with self.state._lock:
                                tracked_board_n = len(self.state.board)
                            self.max_board_override = min(last_count, max(1, tracked_board_n))
                            return False, f"Số tướng trên sân không tăng ({last_count}) — tạm giới hạn max_board={self.max_board_override} (8s)"
                        return False, f"Số tướng trên sân không tăng (trước={pre_board_count}, sau={last_count} — bỏ qua giới hạn do nhiễu/chuyển pha)"
                elif is_swap and (pre_deploy_src_img is not None or pre_deploy_dst_img is not None):
                    swapped_ok = False
                    for _ in range(2):
                        time.sleep(0.095)
                        post_src = self._grab_rect(deploy_src_rect) if deploy_src_rect is not None else None
                        post_dst = self._grab_rect(deploy_dst_rect) if deploy_dst_rect is not None else None
                        if (
                            self._img_diff_exceeds(pre_deploy_src_img, post_src, 7.5)
                            or self._img_diff_exceeds(pre_deploy_dst_img, post_dst, 7.5)
                        ):
                            swapped_ok = True
                            break
                    if not swapped_ok:
                        return False, f"Hoán đổi tướng từ Bench #{b_idx + 1} vào ({rc[0]},{rc[1]}) không tạo thay đổi trên sân"
            self.state.move_unit(("bench", b_idx), ("board", rc))
            self._bench_inspect_fails.pop(b_idx, None)
            self._bench_inspect_cd.pop(b_idx, None)
            self.bench_full_detected = False
            self._clear_all_shop_slot_cooldowns()
            return True, f"Đã đưa tướng từ Bench #{b_idx + 1} lên ({rc[0]},{rc[1]})"

        # Verify ROLL_SHOP via progressive polling + single calibrated Roll button click fallback on UE5 focus drop
        if at == ActionType.ROLL_SHOP:
            verified_post_shop: Optional[np.ndarray] = None
            if self._grab_fn is not None and pre_shop is not None and win.get("found"):
                pre_f = pre_shop.astype(np.float32)
                changed = False
                valid_polls = 0
                for poll_idx, poll_wait in enumerate((0.035, 0.050, 0.075, 0.095)):
                    time.sleep(poll_wait)
                    post_shop = self._grab_rect(win.get("shop_rect"))
                    if post_shop is not None and post_shop.shape == pre_shop.shape:
                        valid_polls += 1
                        diff = float(np.abs(post_shop.astype(np.float32) - pre_f).mean())
                        if diff >= 3.5:
                            changed = True
                            if poll_idx == 0:
                                # Poll #1 (~35ms) hit early: settle 35ms (~70ms total) and re-capture to avoid mid-fade UE 5.7 frame
                                time.sleep(0.035)
                                settled_shop = self._grab_rect(win.get("shop_rect"))
                                if settled_shop is not None and settled_shop.shape == pre_shop.shape:
                                    verified_post_shop = settled_shop
                                else:
                                    verified_post_shop = post_shop
                            else:
                                verified_post_shop = post_shop
                            break
                if not changed and valid_polls > 0 and win.get("roll_btn_pt") and self.controller.can_act():
                    rpt = win["roll_btn_pt"]
                    if self.controller.press_roll_or_click((int(rpt[0]), int(rpt[1]))):
                        time.sleep(0.180)
                        post_shop = self._grab_rect(win.get("shop_rect"))
                        if post_shop is not None and post_shop.shape == pre_shop.shape:
                            diff = float(np.abs(post_shop.astype(np.float32) - pre_f).mean())
                            if diff >= 3.5:
                                changed = True
                                verified_post_shop = post_shop
                if not changed:
                    self.clear_post_roll_shop_bgr()
                    if valid_polls == 0:
                        return False, "Không chụp được ảnh Shop sau khi nhấn D (valid_polls=0)"
                    return False, "Shop không đổi sau khi nhấn D & click nút Roll (hết vàng hoặc đang bị khóa)"
            if verified_post_shop is not None:
                self.set_post_roll_shop_bgr(verified_post_shop)
            else:
                self.clear_post_roll_shop_bgr()
            with self.state._lock:
                raw_roll_cost = p.get("roll_cost")
                try:
                    parsed_roll_cost = int(raw_roll_cost) if raw_roll_cost is not None else 2
                except (TypeError, ValueError):
                    parsed_roll_cost = 2
                is_free_roll = bool(p.get("free_roll")) or (raw_roll_cost is not None and parsed_roll_cost <= 0)
                is_prismatic_ticket = bool(p.get("prismatic_ticket"))
                if is_free_roll or is_prismatic_ticket:
                    # M11: Skip optimistic -2g deduction on free rolls and Prismatic Ticket (45% free proc)
                    # so free procs never falsely drain tracked gold below 50g; immediate HUD OCR reconciles exact gold.
                    self.state.update_hud(shop=[None] * 5)
                else:
                    roll_cost = max(0, parsed_roll_cost)
                    self.state.update_hud(gold=max(0, self.state.gold - roll_cost), shop=[None] * 5)
            return True, (
                "Đã xác minh đổi Shop miễn phí"
                if is_free_roll
                else ("Đã xác minh đổi Shop (Vé Kim Cương)" if is_prismatic_ticket else "Đã xác minh đổi Shop")
            )

        # Verify BUY_XP via 2 x 90ms XP/Gold/Level digit diff + single calibrated XP button click fallback [H3 / P0-7]
        if at == ActionType.BUY_XP:
            if (
                self._grab_fn is not None
                and (pre_xp_img is not None or pre_gold_img is not None or pre_lvl_img is not None)
                and win.get("found")
            ):
                changed = False
                valid_polls = 0
                gold_rect = win.get("gold_wide_rect") or win.get("gold_rect")
                for poll_wait in (0.045, 0.075, 0.090):
                    time.sleep(poll_wait)
                    post_xp = self._grab_rect(win.get("xp_rect"))
                    post_gold = self._grab_rect(gold_rect)
                    post_lvl = self._grab_rect(win.get("level_rect"))
                    if post_xp is not None or post_gold is not None or post_lvl is not None:
                        valid_polls += 1
                    if (
                        self._roi_digit_changed(pre_xp_img, post_xp)
                        or self._roi_digit_changed(pre_gold_img, post_gold)
                        or self._roi_digit_changed(pre_lvl_img, post_lvl)
                    ):
                        changed = True
                        break
                if not changed and valid_polls > 0 and win.get("xp_btn_pt") and self.controller.can_act():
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
                    if valid_polls == 0:
                        return False, "Không chụp được HUD XP/Vàng sau khi nhấn F (valid_polls=0)"
                    return False, "XP/Vàng không đổi sau khi nhấn F & click nút Mua XP (có thể tối đa cấp hoặc thiếu vàng)"
            with self.state._lock:
                xp_cost = max(1, int(p.get("xp_cost") or 4))
                xp_gain = 4 + max(0, int(p.get("xp_bonus") or 0))
                new_gold = max(0, self.state.gold - xp_cost)
                if self.state.max_xp > 0:
                    xp_to_lvl = {**MAX_XP_TO_LEVEL, **{v: k for k, v in EXP_PER_LEVEL.items()}}
                    new_xp = self.state.cur_xp + xp_gain
                    new_lvl = self.state.level
                    new_max_xp = self.state.max_xp
                    inferred_lvl = xp_to_lvl.get(new_max_xp)
                    if inferred_lvl is not None and (new_lvl <= 1 or abs(new_lvl - inferred_lvl) >= 2):
                        new_lvl = inferred_lvl
                    while new_max_xp > 0 and new_xp >= new_max_xp and new_lvl < 10:
                        new_xp = max(0, new_xp - new_max_xp)
                        new_lvl += 1
                        next_max = EXP_PER_LEVEL.get(new_lvl, new_max_xp)
                        if next_max <= 0:
                            break
                        new_max_xp = next_max
                    self.state.update_hud(gold=new_gold, level=new_lvl, cur_xp=new_xp, max_xp=new_max_xp)
                else:
                    self.state.update_hud(gold=new_gold)
                gold_after_xp = self.state.gold
            return True, f"Đã xác minh mua XP (còn ~{gold_after_xp}g)"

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
                valid_polls = 0
                sc = float(win.get("scale") or 1.0)
                for poll_wait in (0.0, 0.045, 0.080):
                    if poll_wait > 0.0:
                        time.sleep(poll_wait)
                    bc_img = self._grab_rect(win.get("bench_scan_rect"))
                    if bc_img is not None:
                        valid_polls += 1
                        cur_cnt = len(self.board_scanner.detect_green_hp_bars(bc_img, scale=sc))
                        if cur_cnt < pre_bench_count:
                            sold_ok = True
                            break
                if not sold_ok and valid_polls > 0 and action.dst_xy and win.get("shop_rect") and self.controller.can_act():
                    s_rect = win["shop_rect"]
                    sell_zone_xy = (int(s_rect[0] + s_rect[2] // 2), int(s_rect[1] + s_rect[3] // 2))
                    drag_start_xy = (int(action.dst_xy[0]), int(round(action.dst_xy[1] - BENCH_TORSO_OFFSET_REF * sc)))
                    if self.controller.drag_ue5(drag_start_xy, sell_zone_xy):
                        time.sleep(0.120)
                        bc_img = self._grab_rect(win.get("bench_scan_rect"))
                        if bc_img is not None:
                            cur_cnt = len(self.board_scanner.detect_green_hp_bars(bc_img, scale=sc))
                            if cur_cnt < pre_bench_count:
                                sold_ok = True
                if not sold_ok:
                    if valid_polls == 0:
                        return False, "Không chụp được ảnh hàng chờ sau khi bán tướng (valid_polls=0)"
                    return False, f"Hàng chờ chưa giảm tướng sau phím E & kéo bán ({pre_bench_count} tướng)"
            removed = self.state.remove_bench_unit(b_idx)
            self._bench_inspect_fails.pop(b_idx, None)
            self._bench_inspect_cd.pop(b_idx, None)
            self.bench_full_detected = False
            self._clear_all_shop_slot_cooldowns()
            if removed is not None:
                if removed.items:
                    self.state.return_items_to_bench(list(removed.items))
                unit_cost = max(1, int(p.get("cost") or 1))
                refund = unit_cost if removed.star <= 1 else (unit_cost * 3 if unit_cost == 1 else max(1, unit_cost * 3 - 1))
                with self.state._lock:
                    self.state.update_hud(gold=self.state.gold + refund)
        elif at == ActionType.SELL_BOARD:
            rc = (int(p.get("row", -1)), int(p.get("col", -1)))
            if self._grab_fn is not None and pre_board_count is not None and pre_board_count > 0 and win.get("found"):
                sold_ok = False
                valid_polls = 0
                sc = float(win.get("scale") or 1.0)
                for _ in range(2):
                    time.sleep(0.085)
                    b_img = self._grab_rect(win.get("board_scan_rect"))
                    if b_img is not None:
                        valid_polls += 1
                        cur_cnt = len(self.board_scanner.detect_green_hp_bars(b_img, scale=sc))
                        if cur_cnt < pre_board_count:
                            sold_ok = True
                            break
                if not sold_ok and valid_polls > 0 and action.dst_xy and win.get("shop_rect") and self.controller.can_act():
                    s_rect = win["shop_rect"]
                    sell_zone_xy = (int(s_rect[0] + s_rect[2] // 2), int(s_rect[1] + s_rect[3] // 2))
                    grab_row_ref = (16.0, 13.0, 10.0, 6.0)[rc[0]] if 0 <= rc[0] <= 3 else 14.0
                    drag_start_xy = (int(action.dst_xy[0]), int(round(action.dst_xy[1] - grab_row_ref * sc)))
                    if self.controller.drag_ue5(drag_start_xy, sell_zone_xy):
                        time.sleep(0.120)
                        b_img = self._grab_rect(win.get("board_scan_rect"))
                        if b_img is not None:
                            cur_cnt = len(self.board_scanner.detect_green_hp_bars(b_img, scale=sc))
                            if cur_cnt < pre_board_count:
                                sold_ok = True
                if not sold_ok:
                    if valid_polls == 0:
                        return False, "Không chụp được ảnh sân đấu sau khi bán tướng (valid_polls=0)"
                    return False, f"Sân đấu chưa giảm tướng sau phím E & kéo bán ({pre_board_count} tướng)"
            removed = self.state.remove_board_unit(rc)
            self.bench_full_detected = False
            if removed is not None:
                if removed.items:
                    self.state.return_items_to_bench(list(removed.items))
                unit_cost = max(1, int(p.get("cost") or 1))
                refund = unit_cost if removed.star <= 1 else (unit_cost * 3 if unit_cost == 1 else max(1, unit_cost * 3 - 1))
                with self.state._lock:
                    self.state.update_hud(gold=self.state.gold + refund)
        elif at == ActionType.BENCH_FROM_BOARD:
            rc = (int(p.get("row", 0)), int(p.get("col", 0)))
            b_idx = int(p.get("bench_idx", 0))
            is_bench_swap = str(b_idx) in (self.state.to_dict().get("bench") or {})
            if self._grab_fn is not None and win.get("found"):
                if not is_bench_swap and pre_board_count is not None and pre_board_count > 0:
                    benched_ok = False
                    valid_polls = 0
                    sc = float(win.get("scale") or 1.0)
                    for _ in range(2):
                        time.sleep(0.090)
                        b_img = self._grab_rect(win.get("board_scan_rect"))
                        if b_img is not None:
                            valid_polls += 1
                            cur_cnt = len(self.board_scanner.detect_green_hp_bars(b_img, scale=sc))
                            if cur_cnt < pre_board_count:
                                benched_ok = True
                                break
                    if not benched_ok:
                        if valid_polls == 0:
                            return False, "Không chụp được ảnh sân đấu sau khi rút tướng về Bench (valid_polls=0)"
                        return False, f"Số tướng trên sân không giảm sau khi kéo về Bench ({pre_board_count} tướng)"
                elif (
                    is_bench_swap
                    and self.enable_vision_verify
                    and (pre_deploy_src_img is not None or pre_deploy_dst_img is not None)
                ):
                    swapped_ok = False
                    for _ in range(2):
                        time.sleep(0.095)
                        post_src = self._grab_rect(deploy_src_rect) if deploy_src_rect is not None else None
                        post_dst = self._grab_rect(deploy_dst_rect) if deploy_dst_rect is not None else None
                        if (
                            self._img_diff_exceeds(pre_deploy_src_img, post_src, 7.5)
                            or self._img_diff_exceeds(pre_deploy_dst_img, post_dst, 7.5)
                        ):
                            swapped_ok = True
                            break
                    if not swapped_ok:
                        return False, f"Hoán đổi tướng từ ({rc[0]},{rc[1]}) vào Bench #{b_idx + 1} không tạo thay đổi trên sân/Bench"
            self.state.move_unit(("board", rc), ("bench", b_idx))
        elif at == ActionType.SWAP_BOARD_UNITS:
            src_rc = (int(p.get("src_row", 0)), int(p.get("src_col", 0)))
            dst_rc = (int(p.get("dst_row", 0)), int(p.get("dst_col", 0)))
            ck_sw = str(p.get("champ_key") or "").strip().lower()
            if (
                self.event_stream is not None
                and bool(getattr(self.event_stream, "in_match", False))
                and pre_drag_ts > 0.0
            ):
                drag_seen = float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts
                if not drag_seen:
                    for _ in range(2):
                        time.sleep(0.045)
                        self._poll_event_stream()
                        if float(getattr(self.event_stream, "last_drag_ts", 0.0) or 0.0) > pre_drag_ts:
                            drag_seen = True
                            break
                if not drag_seen:
                    return False, "TFT.log không ghi nhận sự kiện kéo chuột (drag trượt) — giữ nguyên vị trí"
            if self._grab_fn is not None and win.get("found"):
                sc_sw = max(0.35, float(win.get("scale") or 1.0))
                b_rect = win.get("board_scan_rect")
                b_hexes = win.get("board_hexes") or {}
                moving_to_empty = bool(pre_swap_occ) and (dst_rc not in pre_swap_occ)
                can_check_patches = pre_swap_src_img is not None or pre_swap_dst_img is not None
                if moving_to_empty or can_check_patches:
                    swapped_ok = False
                    for _ in range(2):
                        time.sleep(0.100)
                        if moving_to_empty:
                            b_img_post = self._grab_rect(b_rect)
                            if b_img_post is not None and b_rect and len(b_rect) == 4:
                                post_bars = self.board_scanner.detect_green_hp_bars(
                                    b_img_post,
                                    origin_x=int(b_rect[0]),
                                    origin_y=int(b_rect[1]),
                                    scale=sc_sw,
                                )
                                post_occ = set(self.board_scanner.map_bars_to_hexes(post_bars, b_hexes, sc_sw))
                                if dst_rc in post_occ or (bool(post_occ) and src_rc not in post_occ):
                                    swapped_ok = True
                                    break
                        elif can_check_patches:
                            post_src = self._grab_rect(swap_src_rect) if swap_src_rect is not None else None
                            post_dst = self._grab_rect(swap_dst_rect) if swap_dst_rect is not None else None
                            if (
                                self._img_diff_exceeds(pre_swap_src_img, post_src, 7.5)
                                or self._img_diff_exceeds(pre_swap_dst_img, post_dst, 7.5)
                            ):
                                swapped_ok = True
                                break
                    if not swapped_ok:
                        now_fail = time.time()
                        self._swap_cooldowns[(src_rc, dst_rc)] = now_fail + 25.0
                        if ck_sw:
                            self._swap_champ_cooldowns[ck_sw] = now_fail + 22.0
                        return False, f"Kéo đổi ô {src_rc} -> {dst_rc} không thay đổi vị trí trên sân"
            self.state.move_unit(("board", src_rc), ("board", dst_rc))
            now_ok = time.time()
            self._swap_cooldowns[(src_rc, dst_rc)] = now_ok + 25.0
            if ck_sw:
                self._swap_champ_cooldowns[ck_sw] = now_ok + 22.0
        elif at == ActionType.MIRROR_BOARD:
            # State reconciled pair-by-pair (or headless mirror_board_state fallback) inside _dispatch()
            return True, f"Đã xác minh {action.label or 'Lật cánh sân đấu'}"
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
            sa = int(p.get("slot_a", -1))
            sb = int(p.get("slot_b", -1))
            if self._grab_fn is not None and pre_item_slot_img is not None and item_verify_rect is not None and win.get("found"):
                moved_1 = False
                need_second = pre_item_slot_2_img is not None and item_verify_rect_2 is not None
                moved_2 = not need_second
                for _ in range(2):
                    time.sleep(0.085)
                    if not moved_1:
                        post_it = self._grab_rect(item_verify_rect)
                        if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0):
                            moved_1 = True
                    if need_second and not moved_2:
                        post_it_2 = self._grab_rect(item_verify_rect_2)
                        # Require BOTH diff from pre slot_2 AND diff from pre slot_1 so 1-item slide-left on 3+ item bench never false-passes!
                        if (
                            self._img_diff_exceeds(pre_item_slot_2_img, post_it_2, 8.0)
                            and self._img_diff_exceeds(pre_item_slot_img, post_it_2, 8.0)
                        ):
                            moved_2 = True
                    if moved_1 and moved_2:
                        break
                if not moved_1:
                    try:
                        self.controller.last_craft_consumed_slots = []
                    except Exception:
                        pass
                    return False, "Mảnh ghép vẫn còn nguyên trên khay sau khi kéo ghép BIS"
                if need_second and not moved_2:
                    # Only 1 component left the bench (2nd drag missed): consume max(sa, sb) only instead of fabricating a completed item
                    hi_slot = max(sa, sb)
                    if hi_slot >= 0:
                        comp_key = ""
                        with self.state._lock:
                            for i, it in enumerate(self.state.item_bench):
                                if int(it.get("slot", i)) == hi_slot:
                                    comp_key = str(it.get("key") or "")
                                    break
                        self.state.consume_item_slots([hi_slot])
                        if comp_key:
                            self.state.add_unit_item(str(p.get("zone", "board")), p.get("loc"), comp_key)
                    try:
                        self.controller.last_craft_consumed_slots = []
                    except Exception:
                        pass
                    return False, "Chỉ kéo được 1/2 mảnh ghép (ô kế cuối không đổi) — đã đồng bộ 1 mảnh lẻ"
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
            stacked = self._is_item_slot_stacked(slot_idx) if slot_idx >= 0 else False
            if (
                self._grab_fn is not None
                and win.get("found")
                and pre_item_slot_img is not None
                and item_verify_rect is not None
            ):
                used_ok = False
                for _ in range(2):
                    time.sleep(0.090)
                    post_it = self._grab_rect(item_verify_rect)
                    if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0) or (
                        stacked and self._roi_digit_changed(pre_item_slot_img, post_it)
                    ):
                        used_ok = True
                        break
                    if (not stacked) and pre_item_slot_2_img is not None and item_verify_rect_2 is not None:
                        post_it_2 = self._grab_rect(item_verify_rect_2)
                        if self._img_diff_exceeds(pre_item_slot_2_img, post_it_2, 8.0):
                            used_ok = True
                            break
                if not used_ok:
                    return False, "Máy Nhân Bản vẫn còn nguyên trên khay sau khi kéo (có thể lệch tướng hoặc đầy hàng chờ)"
            # H1: Do NOT delete/shift stacked consumable slot!
            if slot_idx >= 0 and not stacked:
                self.state.consume_item_slots([slot_idx])
            ck = str(p.get("champ_key") or "")
            if ck:
                self.state.record_buy(ck)
        elif at in (ActionType.USE_MAGNETIC_REMOVER, ActionType.USE_REFORGER):
            slot_idx = int(p.get("slot_idx", -1))
            is_stacked = self._is_item_slot_stacked(slot_idx) if slot_idx >= 0 else False
            is_golden_rem = self._is_golden_remover_slot(action, slot_idx)
            use_slot_check = (not is_stacked) and (not is_golden_rem)
            can_check_slot = use_slot_check and (pre_item_slot_img is not None) and (item_verify_rect is not None)
            can_check_unit = (not use_slot_check) and (pre_unit_strip_img is not None) and (unit_strip_rect is not None)
            if self._grab_fn is not None and win.get("found") and (can_check_slot or can_check_unit):
                applied_ok = False
                for _ in range(2):
                    time.sleep(0.095)
                    if can_check_slot:
                        post_it = self._grab_rect(item_verify_rect)
                        if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0):
                            applied_ok = True
                            break
                    elif can_check_unit:
                        post_strip = self._grab_rect(unit_strip_rect)
                        if self._img_diff_exceeds(pre_unit_strip_img, post_strip, 8.0):
                            applied_ok = True
                            break
                if not applied_ok:
                    return False, "Nam Châm/Búa Rèn không trúng tướng hoặc kho đồ không đổi"
            # H1 + P0-5: Do NOT delete/shift stacked consumable OR infinite Golden Item Remover slot!
            if slot_idx >= 0 and not is_stacked and not is_golden_rem:
                self.state.consume_item_slots([slot_idx])
            r_zone = str(p.get("zone", "board"))
            r_loc = p.get("loc")
            if r_zone == "board" and isinstance(r_loc, (list, tuple)) and len(r_loc) == 2:
                r_loc_norm: Any = (int(r_loc[0]), int(r_loc[1]))
            elif r_zone == "bench" and r_loc is not None:
                try:
                    r_loc_norm = int(r_loc)
                except (TypeError, ValueError):
                    r_loc_norm = r_loc
            else:
                r_loc_norm = r_loc
            now_rm = time.time()
            self._remover_cooldowns[(r_zone, r_loc_norm)] = now_rm + 60.0
            ck_rm = str(p.get("champ_key") or "").strip().lower()
            if ck_rm:
                self._remover_cooldowns[("champ", ck_rm)] = now_rm + 60.0
            removed_items = self.state.clear_unit_items(r_zone, r_loc)
            # In headless sim (_grab_fn is None), return Magnetic Remover items immediately; in live vision, let ItemBenchScanner sync true slots!
            if at == ActionType.USE_MAGNETIC_REMOVER and removed_items and self._grab_fn is None:
                self.state.return_items_to_bench(removed_items)
        elif at == ActionType.OPEN_ANVIL:
            slot_idx = int(p.get("slot_idx", -1))
            stacked = self._is_item_slot_stacked(slot_idx) if slot_idx >= 0 else False
            if (
                self._grab_fn is not None
                and win.get("found")
                and (
                    (pre_item_slot_img is not None and item_verify_rect is not None)
                    or (pre_armory_img is not None and armory_crop_rect is not None)
                )
            ):
                opened_ok = False
                for _ in range(2):
                    time.sleep(0.095)
                    if pre_item_slot_img is not None and item_verify_rect is not None:
                        post_it = self._grab_rect(item_verify_rect)
                        if self._img_diff_exceeds(pre_item_slot_img, post_it, 8.0) or (
                            stacked and self._roi_digit_changed(pre_item_slot_img, post_it)
                        ):
                            opened_ok = True
                            break
                    if (not stacked) and pre_item_slot_2_img is not None and item_verify_rect_2 is not None:
                        post_it_2 = self._grab_rect(item_verify_rect_2)
                        if self._img_diff_exceeds(pre_item_slot_2_img, post_it_2, 8.0):
                            opened_ok = True
                            break
                    if pre_armory_img is not None and armory_crop_rect is not None:
                        post_arm = self._grab_rect(armory_crop_rect)
                        if self._img_diff_exceeds(pre_armory_img, post_arm, 12.0):
                            opened_ok = True
                            break
                if not opened_ok:
                    fail_msg = (
                        "Vật phẩm (Lucky Chest / Masterwork) vẫn còn nguyên trên khay sau khi kéo lên tướng"
                        if p.get("loc") is not None
                        else "Gói trang bị (Anvil) vẫn còn nguyên trên khay sau khi kéo ra sân"
                    )
                    return False, fail_msg
            if slot_idx >= 0 and not stacked:
                self.state.consume_item_slots([slot_idx])
        elif at == ActionType.SCOUT_NEXT_BOARD:
            self.camera_away = True
            self.last_scout_ts = time.time()
            scan_rect = win.get("board_scan_rect")
            if self._grab_fn is not None and scan_rect and win.get("found"):
                time.sleep(0.11)
                frame = self._grab_rect(scan_rect)
                if frame is not None:
                    sc_s = float(win.get("scale") or 1.0)
                    red_bars = BoardVisionScanner.detect_red_hp_bars(
                        frame,
                        int(scan_rect[0]),
                        int(scan_rect[1]),
                        scale=sc_s,
                    )
                    if red_bars:
                        hexes = win.get("board_hexes") or {}
                        hex_items: Dict[Tuple[int, int], int] = {}
                        for bx, by, bw, bh in red_bars:
                            mapped = BoardVisionScanner.map_bars_to_hexes([(bx, by, bw, bh)], hexes, scale=sc_s)
                            if mapped:
                                cnt = BoardVisionScanner.count_items_under_bar(
                                    frame,
                                    bx - int(scan_rect[0]),
                                    by - int(scan_rect[1]),
                                    scale=sc_s,
                                )
                                hex_items[mapped[0]] = max(hex_items.get(mapped[0], 0), max(1, cnt))
                        if hex_items:
                            side_inf, _, _ = BoardVisionScanner.compute_carry_side(hex_items)
                            self.last_scout_side = side_inf
                        else:
                            mid_x = int(scan_rect[0]) + int(scan_rect[2]) / 2.0
                            left_n = sum(1 for bx, _by, _bw, _bh in red_bars if bx < mid_x - 30.0 * sc_s)
                            right_n = sum(1 for bx, _by, _bw, _bh in red_bars if bx > mid_x + 30.0 * sc_s)
                            if left_n > right_n:
                                self.last_scout_side = "left"
                            elif right_n > left_n:
                                self.last_scout_side = "right"
                            else:
                                self.last_scout_side = "center"
            if self.controller.return_home_board():
                self.camera_away = False
            else:
                self.camera_away = True
        elif at == ActionType.RETURN_HOME_BOARD:
            self.camera_away = False
        elif at == ActionType.INSPECT_UNIT:
            zone_ins = str(p.get("zone", "board"))
            loc_ins = p.get("loc")
            ocr_eng = getattr(self, "ocr", None) or (
                getattr(self.shop_scanner, "ocr", None) if self.shop_scanner is not None else None
            )
            read_panel_fn = getattr(ocr_eng, "read_inspect_panel_champion", None) if ocr_eng is not None else None
            if zone_ins == "bench" and not self.enable_vision_verify and self._grab_fn is None:
                return True, f"Đã thực thi {action.label or at.value}"
            if zone_ins == "bench" or (self._grab_fn is not None and callable(read_panel_fn)):
                time.sleep(0.090)
                hs_ins = float(win.get("hud_scale") or win.get("scale") or 1.0)
                w_ins = int(win.get("width", 1920))
                panel_rect = [
                    int(win.get("left", 0) + w_ins - 295 * hs_ins),
                    int(win.get("top", 0) + 135 * hs_ins),
                    int(280 * hs_ins),
                    int(230 * hs_ins),
                ]
                panel_bgr = self._grab_rect(panel_rect)
                name_idx = (
                    (
                        getattr(self.shop_scanner, "name_index", None)
                        or getattr(self.shop_scanner, "_name_index", None)
                        or []
                    )
                    if self.shop_scanner is not None
                    else []
                )
                champ_costs = (
                    (
                        getattr(self.shop_scanner, "champ_costs", None)
                        or getattr(self.shop_scanner, "_champ_costs", None)
                        or {}
                    )
                    if self.shop_scanner is not None
                    else {}
                )
                champ_key_det: Optional[str] = None
                star_det: int = 1
                if panel_bgr is not None and getattr(panel_bgr, "size", 0) > 0 and callable(read_panel_fn):
                    try:
                        ins_res = read_panel_fn(panel_bgr, name_idx, champ_costs)
                    except TypeError:
                        try:
                            ins_res = read_panel_fn(panel_bgr, name_idx)
                        except TypeError:
                            ins_res = read_panel_fn(panel_bgr)
                    except Exception:
                        ins_res = None
                    if isinstance(ins_res, dict):
                        raw_k = ins_res.get("champ_key") or ins_res.get("key") or ""
                        ck_cand = normalize_champ_key(str(raw_k))
                        if ck_cand and ck_cand != "unknown":
                            champ_key_det = ck_cand
                        try:
                            star_det = max(1, min(3, int(ins_res.get("star") or 1)))
                        except (TypeError, ValueError):
                            star_det = 1
                    elif isinstance(ins_res, (tuple, list)):
                        if len(ins_res) >= 1 and ins_res[0]:
                            ck_cand = normalize_champ_key(str(ins_res[0]))
                            if ck_cand and ck_cand != "unknown":
                                champ_key_det = ck_cand
                        if len(ins_res) >= 2 and ins_res[1] is not None:
                            try:
                                star_det = max(1, min(3, int(ins_res[1]) or 1))
                            except (TypeError, ValueError):
                                star_det = 1
                    elif isinstance(ins_res, str) and ins_res.strip():
                        ck_cand = normalize_champ_key(ins_res)
                        if ck_cand and ck_cand != "unknown":
                            champ_key_det = ck_cand

                close_pt_raw = win.get("inspect_close_pt", (30, 30))
                closed_panel = False
                if close_pt_raw and hasattr(self.controller, "close_inspect_panel"):
                    try:
                        closed_panel = bool(
                            self.controller.close_inspect_panel((int(close_pt_raw[0]), int(close_pt_raw[1])))
                        )
                    except Exception:
                        closed_panel = False
                if hasattr(self.controller, "park_cursor_safe"):
                    try:
                        self.controller.park_cursor_safe(win)
                    except Exception:
                        pass

                if zone_ins == "bench" and loc_ins is not None:
                    b_loc = int(loc_ins)
                    if champ_key_det:
                        with self.state._lock:
                            prev_bu = self.state.bench.get(b_loc)
                            prev_b_items = list(getattr(prev_bu, "items", []) or []) if prev_bu is not None else []
                        if hasattr(self.state, "set_bench_unit") and callable(getattr(self.state, "set_bench_unit", None)):
                            try:
                                if prev_b_items:
                                    self.state.set_bench_unit(b_loc, champ_key_det, int(star_det), items=prev_b_items)
                                else:
                                    self.state.set_bench_unit(b_loc, champ_key_det, int(star_det))
                            except TypeError:
                                self.state.set_bench_unit(b_loc, champ_key_det, int(star_det))
                            merged_on_inspect = False
                            with self.state._lock:
                                if hasattr(self.state, "_check_star_merge_detail"):
                                    m_any, m_bd = self.state._check_star_merge_detail(
                                        champ_key_det, bench_only=bool(self.state.in_combat)
                                    )
                                    if m_any:
                                        merged_on_inspect = True
                                        if hasattr(self.state, "_recount_equipped"):
                                            self.state._recount_equipped()
                                        if hasattr(self.state, "_touch_domain"):
                                            if m_bd:
                                                self.state._touch_domain("bench", "board")
                                            else:
                                                self.state._touch_domain("bench")
                            if merged_on_inspect:
                                self.bench_full_detected = False
                                self._clear_all_shop_slot_cooldowns()
                        else:
                            with self.state._lock:
                                prev_u = self.state.bench.get(b_loc)
                                if prev_u is not None:
                                    prev_u.key = champ_key_det
                                    prev_u.star = int(star_det)
                                    prev_u.identity_verified = True
                                if hasattr(self.state, "_unknown_bench_created_ts"):
                                    self.state._unknown_bench_created_ts.pop(b_loc, None)
                                if hasattr(self.state, "_check_star_merge_detail"):
                                    self.state._check_star_merge_detail(
                                        champ_key_det, bench_only=bool(self.state.in_combat)
                                    )
                                if hasattr(self.state, "_touch_domain"):
                                    self.state._touch_domain("bench")
                        self._bench_inspect_fails[b_loc] = 0
                        self._bench_inspect_cd.pop(b_loc, None)
                        return True, f"Đã nhận diện tướng Bench #{b_loc + 1}: {champ_key_det} ({star_det}★)"

                    self._bench_inspect_fails[b_loc] = self._bench_inspect_fails.get(b_loc, 0) + 1
                    self._bench_inspect_cd[b_loc] = time.monotonic() + 8.0
                    purged_phantom = False
                    bcs_rect_ins = win.get("bench_scan_rect")
                    bench_slots_ins = win.get("bench_slots") or []
                    if (
                        self.board_scanner is not None
                        and self._grab_fn is not None
                        and bcs_rect_ins
                        and len(bcs_rect_ins) == 4
                        and 0 <= b_loc < len(bench_slots_ins)
                    ):
                        bcs_crop_ins = self._grab_rect(bcs_rect_ins)
                        if bcs_crop_ins is not None and getattr(bcs_crop_ins, "size", 0) > 0:
                            sc_ins = float(win.get("scale") or 1.0)
                            try:
                                b_bars_ins = self.board_scanner.detect_green_hp_bars(
                                    bcs_crop_ins, int(bcs_rect_ins[0]), int(bcs_rect_ins[1]), sc_ins
                                )
                            except TypeError:
                                b_bars_ins = self.board_scanner.detect_green_hp_bars(bcs_crop_ins, scale=sc_ins)
                            map_bench_fn = getattr(
                                self.board_scanner, "map_bars_to_bench", BoardVisionScanner.map_bars_to_bench
                            )
                            occ_bench_ins = map_bench_fn(b_bars_ins, bench_slots_ins, sc_ins)
                            if b_loc not in occ_bench_ins:
                                self.state.remove_bench_unit(b_loc)
                                self._bench_inspect_cd.pop(b_loc, None)
                                self._bench_inspect_fails.pop(b_loc, None)
                                self.bench_full_detected = False
                                self._clear_all_shop_slot_cooldowns()
                                purged_phantom = True
                    if purged_phantom:
                        return False, f"Không thấy thanh máu tại Bench #{b_loc + 1} khi soi — đã xóa ô unknown ảo"
                    return False, f"Chưa đọc được tên tướng Bench #{b_loc + 1} từ bảng Inspect (tạm khóa 8s)"
                elif zone_ins == "board" and champ_key_det and isinstance(loc_ins, (list, tuple)) and len(loc_ins) == 2:
                    rc_ins = (int(loc_ins[0]), int(loc_ins[1]))
                    if hasattr(self.state, "set_board_unit"):
                        with self.state._lock:
                            prev_bd_u = self.state.board.get(rc_ins)
                            prev_bd_items = list(getattr(prev_bd_u, "items", []) or []) if prev_bd_u is not None else []
                        self.state.set_board_unit(rc_ins[0], rc_ins[1], champ_key_det, int(star_det), items=prev_bd_items)
                    return True, f"Đã nhận diện tướng ô ({rc_ins[0]},{rc_ins[1]}): {champ_key_det} ({star_det}★)"
        elif at == ActionType.LOCK_SHOP:
            self.clear_post_roll_shop_bgr()
            lock_rect = win.get("shop_lock_rect")
            if self._grab_fn is not None and lock_rect is not None and win.get("found"):
                expected_locked = (not pre_lock_state) if pre_lock_state is not None else (not self.shop_locked)
                verified_lock = False
                observed_locked: Optional[bool] = None
                for poll_wait in (0.040, 0.075):
                    time.sleep(poll_wait)
                    lock_bgr_post = self._grab_rect(lock_rect)
                    if lock_bgr_post is not None:
                        observed_locked = ShopTemplateScanner.is_shop_locked(lock_bgr_post)
                        if observed_locked == expected_locked:
                            verified_lock = True
                            break
                if not verified_lock:
                    if observed_locked is not None:
                        self.shop_locked = observed_locked
                    return False, "Trạng thái Khóa Shop không thay đổi sau khi click"
                self.shop_locked = observed_locked if observed_locked is not None else expected_locked
            else:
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
        elif at == ActionType.PICKUP_ORB:
            orb_xy = (
                (int(p["xy"][0]), int(p["xy"][1]))
                if p.get("xy")
                else action.dst_xy
            )
            if (
                self._grab_fn is not None
                and orb_verify_rect is not None
                and orb_xy is not None
                and win.get("found")
            ):
                sc_orb = max(0.35, float(win.get("scale") or 1.0))
                ox_t, oy_t = int(orb_xy[0]), int(orb_xy[1])
                walk_px = float(p.get("walk_dist_px") or 0.0)
                if walk_px > 0.0:
                    max_walk_s = min(1.80, max(0.36, walk_px / max(180.0, 520.0 * sc_orb) + 0.30))
                else:
                    max_walk_s = 0.85
                deadline = time.perf_counter() + max_walk_s
                collected = False
                valid_polls = 0
                interrupted_yield = False
                while time.perf_counter() < deadline:
                    time.sleep(0.085)
                    if not self.controller.can_act():
                        interrupted_yield = True
                        break
                    post_orb = self._grab_rect(orb_verify_rect)
                    if post_orb is None:
                        continue
                    valid_polls += 1
                    g_bars_post = (
                        self.board_scanner.detect_green_hp_bars(
                            post_orb,
                            orb_verify_rect[0],
                            orb_verify_rect[1],
                            scale=sc_orb,
                        )
                        if callable(getattr(self.board_scanner, "detect_green_hp_bars", None))
                        else None
                    )
                    tbars_post = (
                        self.board_scanner.detect_tactician_bars(
                            post_orb,
                            orb_verify_rect[0],
                            orb_verify_rect[1],
                            scale=sc_orb,
                        )
                        if callable(getattr(self.board_scanner, "detect_tactician_bars", None))
                        else None
                    )
                    try:
                        rem_orbs = self.board_scanner.detect_loot_orbs(
                            post_orb,
                            orb_verify_rect[0],
                            orb_verify_rect[1],
                            scale=sc_orb,
                            exclude_bars=g_bars_post,
                            tactician_bars=tbars_post,
                        )
                    except TypeError:
                        rem_orbs = self.board_scanner.detect_loot_orbs(
                            post_orb,
                            orb_verify_rect[0],
                            orb_verify_rect[1],
                            scale=sc_orb,
                        )
                    still_there = any(
                        math.hypot(int(rx) - ox_t, int(ry) - oy_t) <= 38.0 * sc_orb
                        for rx, ry, _rc in rem_orbs
                    )
                    if not still_there:
                        collected = True
                        break
                if interrupted_yield and valid_polls == 0:
                    return False, "Nhường tay trong lúc nhặt bóng đồ"
                if not collected:
                    if valid_polls == 0:
                        return False, "Không chụp được ảnh xác minh bóng đồ (valid_polls=0)"
                    return False, "Bóng đồ vẫn còn trên sàn sau khi di chuyển (thử lại hoặc bỏ qua nếu kẹt)"
                return True, f"Đã xác minh nhặt {action.label or 'bóng đồ'}"
            return True, f"Đã thực thi {action.label or 'Nhặt Hộp Báu Vật'}"

        return True, f"Đã thực thi {action.label or at.value}"
