"""26 Typed Symbolic TFT Computer-Use Actions + Pre-Execution Invariant Validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CRAFT_RECIPES,
    ITEM_TO_RECIPE,
    is_non_equippable_special_item,
    normalize_champ_key,
    normalize_item_key,
)

try:
    from ..data.game_constants import UNIQUE_PER_CHAMP_ITEMS
except ImportError:
    UNIQUE_PER_CHAMP_ITEMS = {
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
    }

try:
    from ..data.game_constants import TACTICIAN_ITEMS
except ImportError:
    TACTICIAN_ITEMS = {"tacticianscrown", "tacticianscape", "tacticiansshield"}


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

    # Items, Consumables & Armory (7)
    EQUIP_ITEM = "equip_item"
    CRAFT_BIS_PAIR = "craft_bis_pair"
    USE_MAGNETIC_REMOVER = "use_magnetic_remover"
    USE_REFORGER = "use_reforger"
    USE_DUPLICATOR = "use_duplicator"
    OPEN_ANVIL = "open_anvil"
    PICK_ARMORY = "pick_armory"

    # Augments, Carousel, Loot, Camera & VLM SoM (7)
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
    "rect",
    "rerolled_slots",
    "reroll_available",
    "tier",
    "pivot_comp_title",
    "pivot_comp_cluster_key",
    "orb_idx",
    "orb_tier",
    "tactician_xy",
    "walk_dist_px",
    "click_xy",
    "near_unit",
    "orb_attempt",
    "retry_y_nudge",
    "lock_board_units",
    "golden_dragon",
    "can_buy_xp",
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
    status: str  # 'executed' | 'dry_run' | 'blocked_safe' | 'blocked_invariant' | 'blocked_user_busy' | 'failed_verify' | 'aborted_changed' | 'cooldown'
    verified: bool = False
    detail: str = ""
    latency_ms: int = 0


class ActionInvariantValidator:
    """Enforces hard TFT gameplay & safety invariants before any macro executes."""

    @staticmethod
    def _lookup_unit(
        board: Dict[str, Any],
        bench: Dict[str, Any],
        zone: Any,
        loc: Any,
    ) -> Optional[Dict[str, Any]]:
        z = str(zone or "board")
        if z == "board" and isinstance(loc, (list, tuple)) and len(loc) == 2:
            try:
                return board.get(f"{int(loc[0])},{int(loc[1])}")
            except (TypeError, ValueError):
                return None
        if z == "bench" and loc is not None:
            try:
                return bench.get(str(int(loc)))
            except (TypeError, ValueError):
                return bench.get(str(loc))
        return None

    @staticmethod
    def _count_copies(
        board: Dict[str, Any],
        bench: Dict[str, Any],
        champ_key: str,
    ) -> Tuple[int, int]:
        ck = normalize_champ_key(champ_key)
        if not ck:
            return 0, 0
        c1 = 0
        c2 = 0
        for u in list(board.values()) + list(bench.values()):
            if not isinstance(u, dict):
                continue
            if normalize_champ_key(str(u.get("key") or "")) == ck:
                st = int(u.get("star") or 1)
                if st == 1:
                    c1 += 1
                elif st == 2:
                    c2 += 1
        return c1, c2

    @staticmethod
    def _effective_returned_item_count(raw_items: Any) -> int:
        items_list = list(raw_items or [])
        if not items_list:
            return 0
        if any(
            normalize_item_key(str(x)) in ("thiefsgloves", "thiefsglovesradiant")
            for x in items_list
        ):
            return 1
        return len(items_list)

    @staticmethod
    def _base_item_key(ik: str) -> str:
        nk = normalize_item_key(str(ik or ""))
        if nk.endswith("radiant") and len(nk) > 7:
            base = normalize_item_key(nk[:-7])
            if base:
                return base
        return nk

    @staticmethod
    def _unit_slots(unit: Optional[Dict[str, Any]], golden_dragon: bool = False) -> int:
        if not isinstance(unit, dict):
            return 0
        uk = normalize_champ_key(str(unit.get("key") or ""))
        if uk == "baronnashor":
            return 2
        if golden_dragon:
            u_items = {normalize_item_key(str(x)) for x in (unit.get("items") or []) if x}
            if "mogulsmail" in u_items:
                return 2
        return 1

    @staticmethod
    def validate(
        action: AgentAction,
        phase: str,
        state_dict: Dict[str, Any],
        max_board_size: int,
    ) -> Tuple[bool, str]:
        at = action.action_type
        p = action.params
        phase_norm = str(phase or "unknown").strip().lower()

        # 1) Phase gate: strict exclusivity for Carousel/Augment, and block board edits outside Planning
        if phase_norm == "carousel" and at not in (ActionType.CAROUSEL_MOVE, ActionType.SOM_CLICK):
            return False, "Đang ở Vòng Đi Chợ — chỉ cho phép điều hướng Carousel"

        if phase_norm == "augment" and at not in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT):
            return False, f"Đang ở pha Chọn Lõi — chỉ cho phép chọn hoặc đổi Lõi (chặn {at.value})"

        if phase_norm in ("combat", "carousel", "augment", "unknown") or phase_norm != "planning":
            phase_label = "giao tranh" if phase_norm == "combat" else phase_norm
            if at in PLANNING_ONLY_ACTIONS:
                return False, f"Khóa pha {phase_label} (không thực hiện {at.value} ngoài pha Chuẩn Bị)"
            if at in (
                ActionType.EQUIP_ITEM,
                ActionType.CRAFT_BIS_PAIR,
                ActionType.USE_DUPLICATOR,
                ActionType.INSPECT_UNIT,
            ):
                if str(p.get("zone", "board")) == "board":
                    return False, f"Khóa pha {phase_label} (không thể {at.value} lên tướng trên sân ngoài pha Chuẩn Bị)"

        board = state_dict.get("board") or {}
        bench = state_dict.get("bench") or {}
        items = state_dict.get("item_bench") or []
        gold = int(state_dict.get("gold") or 0)

        # 2) Buy / Roll / XP economy guards
        if at == ActionType.BUY_SHOP:
            slot = int(p.get("slot", -1))
            if not (0 <= slot <= 4):
                return False, f"Ô shop không hợp lệ: {slot}"
            cost = int(p.get("cost") or 0)
            if cost > 0 and gold < cost:
                return False, f"Không đủ {cost} vàng để mua tướng (hiện có {gold}g)"
            shop_list = state_dict.get("shop") or []
            if any(shop_list) and (slot >= len(shop_list) or shop_list[slot] is None):
                return False, f"Ô shop #{slot + 1} trống"
            if len(bench) >= 9:
                raw_ck = p.get("champ_key") or (
                    shop_list[slot] if (0 <= slot < len(shop_list) and shop_list[slot]) else ""
                )
                buy_star = int(p.get("star") or 1)
                if phase_norm != "planning":
                    # Outside planning (e.g. combat), board units cannot merge mid-fight — only bench-only pairs can merge into a 9/9 bench!
                    c1, c2 = ActionInvariantValidator._count_copies({}, bench, str(raw_ck))
                    can_merge = (c2 >= 2) if buy_star >= 2 else (c1 >= 2)
                    if not can_merge:
                        return False, "Hàng chờ đã đầy 9/9 trong giao tranh — chỉ cho mua khi đủ ghép trên hàng chờ!"
                else:
                    c1, c2 = ActionInvariantValidator._count_copies(board, bench, str(raw_ck))
                    can_merge = (c2 >= 2) if buy_star >= 2 else (c1 >= 2)
                    if not can_merge:
                        return False, "Hàng chờ đã đầy 9/9 — chỉ cho mua khi đủ ghép lên sao!"
        elif at == ActionType.ROLL_SHOP:
            is_free_roll_act = bool(p.get("free_roll"))
            if not is_free_roll_act and p.get("roll_cost") is not None:
                try:
                    is_free_roll_act = int(p.get("roll_cost")) <= 0
                except (TypeError, ValueError):
                    pass
            if gold < 2 and not is_free_roll_act:
                return False, "Không đủ 2 vàng để Roll"
        elif at == ActionType.BUY_XP:
            if p.get("can_buy_xp") is False:
                return False, "Lõi không cho phép mua XP (March of Progress)"
            lvl = int(state_dict.get("level") or 1)
            if lvl >= 10:
                return False, "Đã đạt cấp tối đa (Lv10)"
            xp_cost = max(1, int(p.get("xp_cost", 4) or 4))
            if gold < xp_cost:
                return False, f"Không đủ {xp_cost} vàng để mua XP"

        # 3) Deploy / Bench / Swap / Mirror board & bench geometry & capacity guards
        elif at == ActionType.DEPLOY_BENCH_TO_BOARD:
            b_idx_int = int(p.get("bench_idx", -1))
            b_idx = str(b_idx_int)
            r, c = int(p.get("row", -1)), int(p.get("col", -1))
            if not (0 <= b_idx_int <= 8):
                return False, f"Ô hàng chờ không hợp lệ: {b_idx_int}"
            if not (0 <= r <= 3 and 0 <= c <= 6):
                return False, f"Tọa độ hex không hợp lệ: ({r},{c})"
            if b_idx not in bench and (bool(bench) or p.get("require_tracked", False)):
                return False, f"Hàng chờ #{b_idx} trống"
            dst_key = f"{r},{c}"
            is_swap = dst_key in board
            if is_swap and bool(p.get("lock_board_units")):
                return False, "Khóa tướng trên sân (No Scout No Pivot) — không thể thay thế tướng đang đứng trên sân!"
            if is_swap:
                dst_u_dep = board.get(dst_key)
                if dst_u_dep is not None and (
                    str(dst_u_dep.get("key") or "").strip().lower() in ("", "unknown")
                    or dst_u_dep.get("identity_verified", True) is False
                ):
                    return False, f"Ô sân ({r},{c}) có tướng chưa xác minh danh tính — cấm thay thế!"
            golden_dragon = bool(p.get("golden_dragon"))
            used_slots = sum(ActionInvariantValidator._unit_slots(bu, golden_dragon) for bu in board.values())
            cand_unit = bench.get(b_idx)
            if cand_unit is not None:
                cand_slots = ActionInvariantValidator._unit_slots(cand_unit, golden_dragon)
            else:
                cand_ck = normalize_champ_key(str(p.get("champ_key") or ""))
                cand_slots = 2 if cand_ck == "baronnashor" else 1
            if not is_swap:
                if used_slots + cand_slots > max_board_size:
                    return False, f"Sân đã đủ tối đa {used_slots}/{max_board_size} slot (cần +{cand_slots})"
            else:
                dst_slots = ActionInvariantValidator._unit_slots(board.get(dst_key), golden_dragon)
                if used_slots - dst_slots + cand_slots > max_board_size:
                    return False, f"Không đủ slot trên sân để thay tướng {cand_slots}-ô ({used_slots - dst_slots + cand_slots}/{max_board_size})"
        elif at == ActionType.BENCH_FROM_BOARD:
            if bool(p.get("lock_board_units")):
                return False, "Khóa tướng trên sân (No Scout No Pivot) — không thể rút tướng về Bench!"
            b_idx_int = int(p.get("bench_idx", -1))
            r, c = int(p.get("row", -1)), int(p.get("col", -1))
            if not (0 <= b_idx_int <= 8):
                return False, f"Ô hàng chờ không hợp lệ: {b_idx_int}"
            if not (0 <= r <= 3 and 0 <= c <= 6):
                return False, f"Tọa độ hex không hợp lệ: ({r},{c})"
            src_key = f"{r},{c}"
            if src_key not in board and (bool(board) or p.get("require_tracked", False)):
                return False, f"Ô sân ({r},{c}) trống — không có tướng để rút về Bench"
            b_key = str(b_idx_int)
            if b_key not in bench and len(bench) >= 9:
                return False, "Hàng chờ đã đầy 9/9 — không thể rút tướng về Bench"
            # L14: Bench-swap safety — verify identity_verified on both units & guard 2-slot units (e.g. baronnashor)
            if b_key in bench:
                src_u_bf = board.get(src_key)
                dst_u_bf = bench.get(b_key)
                if src_u_bf is not None and (
                    str(src_u_bf.get("key") or "").strip().lower() in ("", "unknown")
                    or src_u_bf.get("identity_verified", True) is False
                ):
                    return False, f"Ô sân ({r},{c}) có tướng chưa xác minh danh tính — cấm hoán đổi với Bench!"
                if dst_u_bf is not None and (
                    str(dst_u_bf.get("key") or "").strip().lower() in ("", "unknown")
                    or dst_u_bf.get("identity_verified", True) is False
                ):
                    return False, f"Ô hàng chờ #{b_idx_int + 1} có tướng chưa xác minh danh tính — cấm hoán đổi với sân!"
                golden_dragon = bool(p.get("golden_dragon"))
                used_slots = sum(ActionInvariantValidator._unit_slots(bu, golden_dragon) for bu in board.values())
                src_slots = ActionInvariantValidator._unit_slots(src_u_bf, golden_dragon) if src_u_bf is not None else 1
                dst_slots = ActionInvariantValidator._unit_slots(dst_u_bf, golden_dragon) if dst_u_bf is not None else 1
                if dst_slots > src_slots and (used_slots - src_slots + dst_slots) > max_board_size:
                    return False, (
                        f"Không đủ slot trên sân để hoán đổi tướng {dst_slots}-ô từ Bench #{b_idx_int + 1} "
                        f"({used_slots - src_slots + dst_slots}/{max_board_size})"
                    )
        elif at == ActionType.SWAP_BOARD_UNITS:
            sr, sc = int(p.get("src_row", -1)), int(p.get("src_col", -1))
            dr, dc = int(p.get("dst_row", -1)), int(p.get("dst_col", -1))
            if not (0 <= sr <= 3 and 0 <= sc <= 6 and 0 <= dr <= 3 and 0 <= dc <= 6):
                return False, f"Tọa độ hoán đổi hex không hợp lệ: ({sr},{sc}) -> ({dr},{dc})"
            if (sr, sc) == (dr, dc):
                return False, f"Ô nguồn và ô đích trùng nhau: ({sr},{sc})"
            if bool(board):
                src_u = board.get(f"{sr},{sc}")
                if (
                    src_u is None
                    or str(src_u.get("key") or "").strip().lower() in ("", "unknown")
                    or src_u.get("identity_verified", True) is False
                ):
                    return False, f"Ô nguồn ({sr},{sc}) trống hoặc chưa xác minh danh tính — cấm hoán đổi!"
                dst_u = board.get(f"{dr},{dc}")
                if dst_u is not None and (
                    str(dst_u.get("key") or "").strip().lower() in ("", "unknown")
                    or dst_u.get("identity_verified", True) is False
                ):
                    return False, f"Ô đích ({dr},{dc}) có tướng chưa xác minh danh tính — cấm hoán đổi!"
        elif at == ActionType.MIRROR_BOARD:
            occ = p.get("occupied_hexes") or []
            has_valid = False
            for h in occ:
                if isinstance(h, (list, tuple)) and len(h) == 2:
                    try:
                        hr, hc = int(h[0]), int(h[1])
                    except (TypeError, ValueError):
                        continue
                    if 0 <= hr <= 3 and 0 <= hc <= 6 and hc != 3:
                        has_valid = True
                        break
            if not has_valid:
                return False, "Không có ô tướng lệch cánh hợp lệ để lật sân (MIRROR_BOARD)"

        # 4) Protect 3★ carries, itemized units, unverified board units & unidentified ('unknown') units from accidental sell
        elif at in (ActionType.SELL_BENCH, ActionType.SELL_BOARD):
            allow_item_holder = bool(p.get("allow_item_holder", False))
            if at == ActionType.SELL_BENCH:
                b_idx_int = int(p.get("bench_idx", -1))
                if not (0 <= b_idx_int <= 8):
                    return False, f"Ô hàng chờ không hợp lệ: {b_idx_int}"
                u = bench.get(str(b_idx_int))
                if u is None and bool(bench):
                    return False, f"Ô hàng chờ #{b_idx_int + 1} trống — không có tướng để bán"
            else:
                if bool(p.get("lock_board_units")):
                    return False, "Khóa tướng trên sân (No Scout No Pivot) — không thể bán tướng trên sân!"
                r, c = int(p.get("row", -1)), int(p.get("col", -1))
                if not (0 <= r <= 3 and 0 <= c <= 6):
                    return False, f"Tọa độ hex không hợp lệ: ({r},{c})"
                u = board.get(f"{r},{c}")
                if u is None and bool(board):
                    return False, f"Ô sân ({r},{c}) trống — không có tướng để bán"
            if u:
                if at == ActionType.SELL_BOARD and u.get("identity_verified", True) is False:
                    return False, f"Cấm bán tướng sân chưa xác minh danh tính ({u.get('key')})!"
                uk_sell = str(u.get("key") or "").strip().lower()
                if not uk_sell or uk_sell == "unknown":
                    return False, "Cấm bán tướng chưa rõ danh tính (unknown) — tránh bán nhầm tướng 2★/3★ slowroll!"
                if int(u.get("star", 1)) >= 3:
                    return False, f"Bảo vệ tướng 3★ ({u.get('key')}) — cấm bán!"
                u_items = u.get("items") or []
                if u_items and not allow_item_holder:
                    return False, f"Bảo vệ tướng đang cầm đồ ({u.get('key')}) — cấm bán!"
                if u_items and allow_item_holder:
                    n_return = ActionInvariantValidator._effective_returned_item_count(u_items)
                    if len(items) + n_return > 10:
                        return False, f"Kho đồ không đủ chỗ trống ({len(items)}/10) để nhận {n_return} món khi bán tướng!"

        # 5) Item slot bounds, Thief's Gloves & 3/3 item-cap rules, and Magnetic Remover / Reforger overflow guards (max 10 slots!)
        elif at in (ActionType.EQUIP_ITEM, ActionType.OPEN_ANVIL):
            slot_idx = int(p.get("slot_idx", -1))
            if not (0 <= slot_idx <= 9):
                return False, f"Ô kho đồ không hợp lệ: {slot_idx}"
            if at == ActionType.OPEN_ANVIL:
                if p.get("loc") is not None:
                    u_anvil = ActionInvariantValidator._lookup_unit(board, bench, p.get("zone", "board"), p.get("loc"))
                    if u_anvil is None:
                        return False, f"Ô mục tiêu ({p.get('zone', 'board')}:{p.get('loc')}) trống — không thể dùng vật phẩm!"
                    if str(p.get("zone", "board")) == "board" and bool(board):
                        if str(u_anvil.get("key") or "") in ("", "unknown") or u_anvil.get("identity_verified", True) is False:
                            return False, f"Tướng tại {p.get('loc')} chưa xác minh danh tính — chặn dùng vật phẩm mục tiêu!"
                    ik_anv = normalize_item_key(str(p.get("item_key") or ""))
                    if not ik_anv:
                        for i_it, it in enumerate(items):
                            if int(it.get("slot", i_it)) == slot_idx:
                                ik_anv = normalize_item_key(str(it.get("key") or ""))
                                break
                    if ik_anv == "masterworkupgrade":
                        if len(items) > 9:
                            return False, f"Kho đồ quá đầy ({len(items)}/10) — cần ≤9 món để dùng Nâng Cấp Tuyệt Phẩm!"
                        u_anv_items = [
                            normalize_item_key(str(x))
                            for x in (u_anvil.get("items") or [])
                            if normalize_item_key(str(x))
                        ]
                        has_craftable = any(
                            x in ITEM_TO_RECIPE
                            and "radiant" not in x
                            and "emblem" not in x
                            and x not in TACTICIAN_ITEMS
                            for x in u_anv_items
                        )
                        if not has_craftable:
                            return False, f"Tướng ({u_anvil.get('key')}) không có trang bị hoàn chỉnh thường để Nâng Cấp Tuyệt Phẩm!"
            elif at == ActionType.EQUIP_ITEM:
                raw_ik_eq = str(p.get("item_key") or "")
                if not raw_ik_eq:
                    for i_it, it in enumerate(items):
                        if int(it.get("slot", i_it)) == slot_idx:
                            raw_ik_eq = str(it.get("key") or "")
                            break
                ik_eq = normalize_item_key(raw_ik_eq)
                if is_non_equippable_special_item(raw_ik_eq) or is_non_equippable_special_item(ik_eq):
                    return False, f"Vật phẩm đặc biệt ({raw_ik_eq or ik_eq}) không thể lắp lên tướng!"
                zone_eq = str(p.get("zone", "board"))
                u = ActionInvariantValidator._lookup_unit(board, bench, zone_eq, p.get("loc"))
                if zone_eq == "board" and bool(board):
                    u_ck_eq = normalize_champ_key(str((u or {}).get("key") or ""))
                    allow_unv_unlock_eq = (
                        bool(p.get("unlock_mission"))
                        and u is not None
                        and u_ck_eq not in ("", "unknown")
                        and u_ck_eq == normalize_champ_key(str(p.get("champ_key") or u_ck_eq))
                        and int(u.get("star", 1) or 1) >= 2
                        and sum(
                            1
                            for bu in board.values()
                            if isinstance(bu, dict) and normalize_champ_key(str(bu.get("key") or "")) == u_ck_eq
                        ) == 1
                    )
                    if (
                        u is None
                        or str(u.get("key") or "").strip().lower() in ("", "unknown")
                        or (u.get("identity_verified", True) is False and not allow_unv_unlock_eq)
                    ):
                        return False, f"Ô sân ({p.get('loc')}) trống hoặc chưa xác minh danh tính — cấm lắp đồ!"
                if u:
                    u_items_norm = [
                        normalize_item_key(str(x))
                        for x in (u.get("items") or [])
                        if normalize_item_key(str(x))
                    ]
                    if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in u_items_norm):
                        return False, "Tướng đã đeo Găng Đạo Tặc — không thể lắp thêm trang bị!"
                    if ik_eq in ("thiefsgloves", "thiefsglovesradiant") and u_items_norm:
                        return False, "Găng Đạo Tặc chỉ lắp được lên tướng chưa có trang bị nào (0/3 đồ)!"
                    if ik_eq == "sparringgloves" and "sparringgloves" in u_items_norm and len(u_items_norm) > 1:
                        return False, "Găng Đạo Tặc chỉ ghép được trên tướng chưa có trang bị khác!"
                    base_eq = ActionInvariantValidator._base_item_key(ik_eq)
                    u_bases = [ActionInvariantValidator._base_item_key(x) for x in u_items_norm]
                    if base_eq and base_eq in UNIQUE_PER_CHAMP_ITEMS and base_eq in u_bases:
                        return False, f"Tướng ({u.get('key')}) đã có trang bị duy nhất ({base_eq}) — không thể lắp trùng!"
                    if ik_eq and "emblem" in ik_eq and (ik_eq in u_items_norm or base_eq in u_bases):
                        return False, f"Tướng ({u.get('key')}) đã mang Ấn ({ik_eq}) — không thể lắp trùng!"
                    # M14: Defense-in-depth combine guard — compute resulting CRAFT_RECIPES item when equipping a base component onto a loose component
                    if ik_eq in BASE_COMPONENTS_VI:
                        for lc in u_items_norm:
                            if lc not in BASE_COMPONENTS_VI:
                                continue
                            pair_sorted = (ik_eq, lc) if ik_eq <= lc else (lc, ik_eq)
                            rec = CRAFT_RECIPES.get(pair_sorted) or CRAFT_RECIPES.get((ik_eq, lc)) or CRAFT_RECIPES.get((lc, ik_eq))
                            if rec:
                                combined_ik = normalize_item_key(str(rec[0]))
                                combined_base = ActionInvariantValidator._base_item_key(combined_ik)
                                if combined_base and combined_base in UNIQUE_PER_CHAMP_ITEMS and combined_base in u_bases:
                                    return False, f"Ghép {ik_eq}+{lc} tạo trang bị duy nhất ({combined_base}) bị trùng trên {u.get('key')}!"
                                if combined_ik and "emblem" in combined_ik and (combined_ik in u_items_norm or combined_base in u_bases):
                                    return False, f"Ghép {ik_eq}+{lc} tạo Ấn ({combined_ik}) bị trùng trên {u.get('key')}!"
                                if combined_ik == "thiefsgloves" and len(u_items_norm) > 1:
                                    return False, "Găng Đạo Tặc chỉ ghép được trên tướng chưa có trang bị khác!"
                    if len(u_items_norm) >= 3:
                        can_combine = (
                            ik_eq in BASE_COMPONENTS_VI
                            and any(x in BASE_COMPONENTS_VI for x in u_items_norm)
                        )
                        if not can_combine:
                            return False, f"Tướng ({u.get('key')}) đã đủ 3/3 trang bị!"
        elif at == ActionType.CRAFT_BIS_PAIR:
            sa = int(p.get("slot_a", -1))
            sb = int(p.get("slot_b", -1))
            if not (0 <= sa <= 9 and 0 <= sb <= 9) or sa == sb:
                return False, f"Cặp ô kho đồ không hợp lệ: ({sa}, {sb})"
            ik_craft = normalize_item_key(str(p.get("item_key") or ""))
            if not ik_craft:
                slot_keys: Dict[int, str] = {}
                for i_it, it in enumerate(items):
                    slot_keys[int(it.get("slot", i_it))] = normalize_item_key(str(it.get("key") or ""))
                if slot_keys.get(sa) == "sparringgloves" and slot_keys.get(sb) == "sparringgloves":
                    ik_craft = "thiefsgloves"
            zone_cr = str(p.get("zone", "board"))
            u = ActionInvariantValidator._lookup_unit(board, bench, zone_cr, p.get("loc"))
            if zone_cr == "board" and bool(board):
                u_ck_cr = normalize_champ_key(str((u or {}).get("key") or ""))
                allow_unv_unlock_cr = (
                    bool(p.get("unlock_mission"))
                    and u is not None
                    and u_ck_cr not in ("", "unknown")
                    and u_ck_cr == normalize_champ_key(str(p.get("champ_key") or u_ck_cr))
                    and int(u.get("star", 1) or 1) >= 2
                    and sum(
                        1
                        for bu in board.values()
                        if isinstance(bu, dict) and normalize_champ_key(str(bu.get("key") or "")) == u_ck_cr
                    ) == 1
                )
                if (
                    u is None
                    or str(u.get("key") or "").strip().lower() in ("", "unknown")
                    or (u.get("identity_verified", True) is False and not allow_unv_unlock_cr)
                ):
                    return False, f"Ô sân ({p.get('loc')}) trống hoặc chưa xác minh danh tính — cấm ghép đồ!"
            if u:
                u_items_norm = [
                    normalize_item_key(str(x))
                    for x in (u.get("items") or [])
                    if normalize_item_key(str(x))
                ]
                if any(x in ("thiefsgloves", "thiefsglovesradiant") for x in u_items_norm):
                    return False, "Tướng đã đeo Găng Đạo Tặc — không thể ghép thêm trang bị!"
                if ik_craft in ("thiefsgloves", "thiefsglovesradiant") and u_items_norm:
                    return False, "Găng Đạo Tặc chỉ lắp được lên tướng chưa có trang bị nào (0/3 đồ)!"
                # M14: Reject CRAFT_BIS_PAIR if target unit already holds a stray loose base component (drag #1 would fuse into the wrong item!)
                stray_loose = [x for x in u_items_norm if x in BASE_COMPONENTS_VI]
                if stray_loose:
                    return False, f"Tướng ({u.get('key')}) đang cầm mảnh lẻ ({stray_loose[0]}) — cấm ghép cặp đồ tránh ghép nhầm!"
                base_craft = ActionInvariantValidator._base_item_key(ik_craft)
                u_bases = [ActionInvariantValidator._base_item_key(x) for x in u_items_norm]
                if base_craft and base_craft in UNIQUE_PER_CHAMP_ITEMS and base_craft in u_bases:
                    return False, f"Tướng ({u.get('key')}) đã có trang bị duy nhất ({base_craft}) — không thể ghép trùng!"
                if ik_craft and "emblem" in ik_craft and (ik_craft in u_items_norm or base_craft in u_bases):
                    return False, f"Tướng ({u.get('key')}) đã mang Ấn ({ik_craft}) — không thể ghép trùng!"
                if len(u_items_norm) >= 3:
                    return False, f"Tướng ({u.get('key')}) đã đủ 3/3 trang bị!"
        elif at == ActionType.USE_REFORGER:
            if "slot_idx" in p and not (0 <= int(p.get("slot_idx", -1)) <= 9):
                return False, f"Ô kho đồ không hợp lệ: {p.get('slot_idx')}"
            zone = p.get("zone", "board")
            loc = p.get("loc")
            u = ActionInvariantValidator._lookup_unit(board, bench, zone, loc)
            n_held = ActionInvariantValidator._effective_returned_item_count((u or {}).get("items") or [])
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
            u = ActionInvariantValidator._lookup_unit(board, bench, zone, loc)
            n_held = ActionInvariantValidator._effective_returned_item_count((u or {}).get("items") or [])
            if loc is not None and n_held < 1:
                return False, "Tướng không có trang bị để dùng Nam Châm!"
            # Conservative check (len(items) + n_held > 10) handles stacked x2+ Removers whose slot is not freed
            if len(items) + n_held > 10:
                return False, f"Kho đồ không đủ chỗ trống ({len(items)}/10) để gỡ {n_held} món!"

        # 6) Duplicator tier legality, board identity_verified guard [C7] & 9/9 bench merge guard (Small <=2g, Lesser <=3g, Large 1-5g)
        elif at == ActionType.USE_DUPLICATOR:
            if "slot_idx" in p and not (0 <= int(p.get("slot_idx", -1)) <= 9):
                return False, f"Ô kho đồ không hợp lệ: {p.get('slot_idx')}"
            dup_key = str(p.get("duplicator_key", "")).lower()
            unit_cost = int(p.get("unit_cost", 1))
            if "small" in dup_key and unit_cost > 2:
                return False, f"Máy Nhân Bản Cỡ Bé chỉ dùng cho tướng ≤2v (tướng {unit_cost}v)!"
            if "lesser" in dup_key and unit_cost > 3:
                return False, f"Máy Nhân Bản Thường chỉ dùng cho tướng ≤3v (tướng {unit_cost}v)!"
            zone_dup = str(p.get("zone", "board"))
            loc_dup = p.get("loc")
            u_dup = (
                ActionInvariantValidator._lookup_unit(board, bench, zone_dup, loc_dup)
                if loc_dup is not None
                else None
            )
            if zone_dup == "board" and loc_dup is not None and bool(board):
                if (
                    u_dup is None
                    or str(u_dup.get("key") or "").strip().lower() in ("", "unknown")
                    or u_dup.get("identity_verified", True) is False
                ):
                    return False, f"Ô sân ({loc_dup}) trống hoặc chưa xác minh danh tính — cấm dùng Máy Nhân Bản!"
            if len(bench) >= 9:
                ck_dup = normalize_champ_key(str(p.get("champ_key") or ""))
                if not ck_dup and u_dup is not None:
                    ck_dup = normalize_champ_key(str(u_dup.get("key") or ""))
                # Duplicator spawns a 1★ copy; both 2★ merge (c1 >= 2) and 3★ merge (c2 >= 2 and c1 >= 2) require c1 >= 2
                if phase_norm != "planning":
                    c1, _c2 = ActionInvariantValidator._count_copies({}, bench, ck_dup)
                else:
                    c1, _c2 = ActionInvariantValidator._count_copies(board, bench, ck_dup)
                if c1 < 2:
                    return False, "Hàng chờ đã đầy 9/9 — Máy Nhân Bản chỉ dùng được khi đủ ghép sao tức thì!"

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
