"""22 Typed Symbolic TFT Computer-Use Actions + Pre-Execution Invariant Validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ActionType(str, Enum):
    # Shop & Economy (6)
    BUY_SHOP = "buy_shop"
    ROLL_SHOP = "roll_shop"
    BUY_XP = "buy_xp"
    LOCK_SHOP = "lock_shop"
    SELL_BENCH = "sell_bench"
    SELL_BOARD = "sell_board"

    # Board & Bench Unit Manipulation (6)
    DEPLOY_BENCH_TO_BOARD = "deploy_bench_to_board"
    BENCH_FROM_BOARD = "bench_from_board"
    SWAP_BOARD_UNITS = "swap_board_units"
    MIRROR_BOARD = "mirror_board"
    INSPECT_UNIT = "inspect_unit"
    CLOSE_INSPECT = "close_inspect"

    # Items, Consumables & Armory (6)
    EQUIP_ITEM = "equip_item"
    CRAFT_BIS_PAIR = "craft_bis_pair"
    USE_MAGNETIC_REMOVER = "use_magnetic_remover"
    USE_REFORGER = "use_reforger"
    USE_DUPLICATOR = "use_duplicator"
    OPEN_ANVIL = "open_anvil"
    PICK_ARMORY = "pick_armory"

    # Augments, Carousel, Loot, Camera & VLM SoM (6)
    PICK_AUGMENT = "pick_augment"
    REROLL_AUGMENT = "reroll_augment"
    CAROUSEL_MOVE = "carousel_move"
    PICKUP_ORB = "pickup_orb"
    SCOUT_NEXT_BOARD = "scout_next_board"
    RETURN_HOME_BOARD = "return_home_board"
    SOM_CLICK = "som_click"


PLANNING_ONLY_ACTIONS = {
    ActionType.DEPLOY_BENCH_TO_BOARD,
    ActionType.BENCH_FROM_BOARD,
    ActionType.SWAP_BOARD_UNITS,
    ActionType.MIRROR_BOARD,
    ActionType.SELL_BOARD,
    ActionType.USE_MAGNETIC_REMOVER,
    ActionType.USE_REFORGER,
    ActionType.OPEN_ANVIL,
}


_VOLATILE_SIG_KEYS = {
    "gold",
    "level",
    "cost",
    "item_name",
    "score",
    "confidence",
    "card_rect",
    "title_rect",
    "reroll_rect",
    "rerolled_slots",
    "reroll_available",
    "tier",
    "pivot_comp_title",
}


@dataclass
class AgentAction:
    action_type: ActionType
    params: Dict[str, Any] = field(default_factory=dict)
    priority: int = 50
    label: str = ""
    reason: str = ""
    # Optional screen coordinates computed by Set-of-Marks grounder for Shadow HUD arrows
    src_xy: Optional[Tuple[int, int]] = None
    dst_xy: Optional[Tuple[int, int]] = None

    @property
    def signature(self) -> str:
        """Stable key used by Anti-Loop Watchdog (excludes volatile OCR fields & buckets xy to 48px grid)."""
        key_parts = [self.action_type.value]
        for k in sorted(self.params.keys()):
            if k in _VOLATILE_SIG_KEYS:
                continue
            v = self.params[k]
            if (k == "xy" or k.endswith("_xy")) and isinstance(v, (list, tuple)) and len(v) == 2:
                try:
                    v_str = f"({int(v[0]) // 48},{int(v[1]) // 48})"
                except (TypeError, ValueError):
                    v_str = str(v)
            else:
                v_str = str(v)
            key_parts.append(f"{k}={v_str}")
        return "|".join(key_parts)


@dataclass
class ActionResult:
    action: AgentAction
    status: str  # 'executed' | 'dry_run' | 'blocked_safe' | 'blocked_invariant' | 'blocked_user_busy' | 'failed_verify' | 'cooldown'
    verified: bool = False
    detail: str = ""
    latency_ms: int = 0


class ActionInvariantValidator:
    """Enforces hard TFT gameplay & safety invariants before any macro executes."""

    @staticmethod
    def validate(
        action: AgentAction,
        phase: str,
        state_dict: Dict[str, Any],
        max_board_size: int,
    ) -> Tuple[bool, str]:
        at = action.action_type
        p = action.params

        # 1) Phase gate: never drag board units or use removers/anvils during Combat
        if phase == "combat" and at in PLANNING_ONLY_ACTIONS:
            return False, f"Khóa pha giao tranh (không thực hiện {at.value} khi đang Combat)"

        if phase == "carousel" and at not in (ActionType.CAROUSEL_MOVE, ActionType.SOM_CLICK):
            return False, "Đang ở Vòng Đi Chợ — chỉ cho phép điều hướng Carousel"

        board = state_dict.get("board") or {}
        bench = state_dict.get("bench") or {}
        items = state_dict.get("item_bench") or []
        gold = int(state_dict.get("gold") or 0)

        # 2) Buy / Roll / XP economy guards
        if at == ActionType.BUY_SHOP:
            slot = int(p.get("slot", -1))
            if not (0 <= slot <= 4):
                return False, f"Ô shop không hợp lệ: {slot}"
        elif at == ActionType.ROLL_SHOP:
            if gold < 2:
                return False, "Không đủ 2 vàng để Roll"
        elif at == ActionType.BUY_XP:
            lvl = int(state_dict.get("level") or 1)
            if lvl >= 10:
                return False, "Đã đạt cấp tối đa (Lv10)"
            xp_cost = max(1, int(p.get("xp_cost", 4) or 4))
            if gold < xp_cost:
                return False, f"Không đủ {xp_cost} vàng để mua XP"

        # 3) Deploy / Bench / Swap board & bench geometry & capacity guards
        elif at == ActionType.DEPLOY_BENCH_TO_BOARD:
            b_idx_int = int(p.get("bench_idx", -1))
            b_idx = str(b_idx_int)
            r, c = int(p.get("row", -1)), int(p.get("col", -1))
            if not (0 <= b_idx_int <= 8):
                return False, f"Ô hàng chờ không hợp lệ: {b_idx_int}"
            if not (0 <= r <= 3 and 0 <= c <= 6):
                return False, f"Tọa độ hex không hợp lệ: ({r},{c})"
            dst_key = f"{r},{c}"
            is_swap = dst_key in board
            if not is_swap and len(board) >= max_board_size:
                return False, f"Sân đã đủ tối đa {len(board)}/{max_board_size} tướng"
            if b_idx not in bench and p.get("require_tracked", False):
                return False, f"Hàng chờ #{b_idx} trống"
        elif at == ActionType.BENCH_FROM_BOARD:
            b_idx_int = int(p.get("bench_idx", -1))
            r, c = int(p.get("row", -1)), int(p.get("col", -1))
            if not (0 <= b_idx_int <= 8):
                return False, f"Ô hàng chờ không hợp lệ: {b_idx_int}"
            if not (0 <= r <= 3 and 0 <= c <= 6):
                return False, f"Tọa độ hex không hợp lệ: ({r},{c})"
            if str(b_idx_int) not in bench and len(bench) >= 9:
                return False, "Hàng chờ đã đầy 9/9 — không thể rút tướng về Bench"
        elif at == ActionType.SWAP_BOARD_UNITS:
            sr, sc = int(p.get("src_row", -1)), int(p.get("src_col", -1))
            dr, dc = int(p.get("dst_row", -1)), int(p.get("dst_col", -1))
            if not (0 <= sr <= 3 and 0 <= sc <= 6 and 0 <= dr <= 3 and 0 <= dc <= 6):
                return False, f"Tọa độ hoán đổi hex không hợp lệ: ({sr},{sc}) -> ({dr},{dc})"
            if (sr, sc) == (dr, dc):
                return False, f"Ô nguồn và ô đích trùng nhau: ({sr},{sc})"

        # 4) Protect 3★ carries, itemized units, and unidentified ('unknown') units from accidental sell
        elif at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
            allow_item_holder = bool(p.get("allow_item_holder", False))
            if at == ActionType.SELL_BENCH:
                u = bench.get(str(p.get("bench_idx", -1)))
            else:
                u = board.get(f"{p.get('row', -1)},{p.get('col', -1)}")
            if u:
                uk_sell = str(u.get("key") or "").strip().lower()
                if not uk_sell or uk_sell == "unknown":
                    return False, "Cấm bán tướng chưa rõ danh tính (unknown) — tránh bán nhầm tướng 2★/3★ slowroll!"
                if int(u.get("star", 1)) >= 3:
                    return False, f"Bảo vệ tướng 3★ ({u.get('key')}) — cấm bán!"
                if (u.get("items") or []) and not allow_item_holder:
                    return False, f"Bảo vệ tướng đang cầm đồ ({u.get('key')}) — cấm bán!"

        # 5) Item slot bounds, Thief's Gloves empty-unit rule & Magnetic Remover item-bench overflow guard (max 10 slots!)
        elif at in (ActionType.EQUIP_ITEM, ActionType.OPEN_ANVIL):
            slot_idx = int(p.get("slot_idx", -1))
            if not (0 <= slot_idx <= 9):
                return False, f"Ô kho đồ không hợp lệ: {slot_idx}"
            if at == ActionType.EQUIP_ITEM:
                ik_eq = str(p.get("item_key") or "").lower().replace("_", "").replace(" ", "")
                if ik_eq in ("thiefsgloves", "thiefsglovesradiant"):
                    zone = p.get("zone", "board")
                    loc = p.get("loc")
                    u = (
                        board.get(f"{loc[0]},{loc[1]}")
                        if (zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2)
                        else bench.get(str(loc))
                    )
                    if u and (u.get("items") or []):
                        return False, "Găng Đạo Tặc chỉ lắp được lên tướng chưa có trang bị nào (0/3 đồ)!"
        elif at == ActionType.CRAFT_BIS_PAIR:
            sa = int(p.get("slot_a", -1))
            sb = int(p.get("slot_b", -1))
            if not (0 <= sa <= 9 and 0 <= sb <= 9) or sa == sb:
                return False, f"Cặp ô kho đồ không hợp lệ: ({sa}, {sb})"
        elif at == ActionType.USE_REFORGER:
            if "slot_idx" in p and not (0 <= int(p.get("slot_idx", -1)) <= 9):
                return False, f"Ô kho đồ không hợp lệ: {p.get('slot_idx')}"
            zone = p.get("zone", "board")
            loc = p.get("loc")
            u = (
                board.get(f"{loc[0]},{loc[1]}")
                if (zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2)
                else bench.get(str(loc))
            )
            n_held = len((u or {}).get("items") or [])
            if loc is not None and n_held < 1:
                return False, "Tướng không có trang bị để dùng Búa Rèn!"
            # Conservative check (len(items) + n_held > 10) handles stacked x2+ Reforgers whose slot is not freed
            if n_held >= 1 and len(items) + n_held > 10:
                return False, f"Kho đồ không đủ chỗ trống ({len(items)}/10) để rèn lại {n_held} món!"
        elif at == ActionType.USE_MAGNETIC_REMOVER:
            if "slot_idx" in p and not (0 <= int(p.get("slot_idx", -1)) <= 9):
                return False, f"Ô kho đồ không hợp lệ: {p.get('slot_idx')}"
            zone = p.get("zone", "board")
            loc = p.get("loc")
            u = (
                board.get(f"{loc[0]},{loc[1]}")
                if (zone == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2)
                else bench.get(str(loc))
            )
            n_held = len((u or {}).get("items") or [])
            # Conservative check (len(items) + n_held > 10) handles stacked x2+ Removers whose slot is not freed
            if len(items) + n_held > 10:
                return False, f"Kho đồ không đủ chỗ trống ({len(items)}/10) để gỡ {n_held} món!"

        # 6) Duplicator tier legality check (Small <=2g, Lesser <=3g, Large 1-5g)
        elif at == ActionType.USE_DUPLICATOR:
            if "slot_idx" in p and not (0 <= int(p.get("slot_idx", -1)) <= 9):
                return False, f"Ô kho đồ không hợp lệ: {p.get('slot_idx')}"
            dup_key = str(p.get("duplicator_key", "")).lower()
            unit_cost = int(p.get("unit_cost", 1))
            if "small" in dup_key and unit_cost > 2:
                return False, f"Máy Nhân Bản Cỡ Bé chỉ dùng cho tướng ≤2v (tướng {unit_cost}v)!"
            if "lesser" in dup_key and unit_cost > 3:
                return False, f"Máy Nhân Bản Thường chỉ dùng cho tướng ≤3v (tướng {unit_cost}v)!"

        # 7) Augment / Armory bounds & Augment Reroll safety guards
        elif at in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT):
            idx = int(p.get("index", -1))
            if not (0 <= idx <= 2):
                return False, f"Chỉ số Lõi không hợp lệ: {idx}"
            if at == ActionType.REROLL_AUGMENT:
                raw_rerolled = p.get("rerolled_slots") or ()
                try:
                    rerolled_set = {int(x) for x in raw_rerolled}
                except (TypeError, ValueError):
                    rerolled_set = set()
                if idx in rerolled_set:
                    return False, f"Ô Lõi #{idx + 1} đã đổi rồi trong vòng này!"
                if p.get("reroll_available") is False:
                    return False, f"Nút đổi Lõi #{idx + 1} không khả dụng (hết lượt đổi)!"
                try:
                    conf = float(p.get("confidence", 1.0))
                except (TypeError, ValueError):
                    conf = 0.0
                if conf < 0.55:
                    return False, f"Độ tin cậy nhận diện Lõi #{idx + 1} thấp ({conf:.2f} < 0.55) — không đổi!"
        elif at == ActionType.PICK_ARMORY:
            idx = int(p.get("index", -1))
            if not (0 <= idx <= 4):
                return False, f"Chỉ số Armory không hợp lệ: {idx}"

        return True, "OK"
