"""Phase-Gated Tactical FSM Planner fusing GameState, MetaTFT Positioning, Item/Augment/Econ Planners, and Qwen LLM into 22+ Symbolic Actions."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    ITEM_VI_NAMES,
    normalize_champ_key,
    normalize_item_key,
)
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..engine.game_state import TFTGameStateTracker
from ..engine.planners import (
    AugmentAdvisor,
    AugmentDirectives,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    build_counter_positioning,
    plan_carousel_orbit,
)
from .actions import ActionInvariantValidator, ActionType, AgentAction
from .som_grounder import SetOfMarksGrounder


class TacticalFSMPlanner:
    """Produces a priority-ordered, invariant-checked, coordinate-grounded list of symbolic TFT actions."""

    def __init__(
        self,
        db: MetaTFTDatabase,
        item_planner: ItemCraftPlanner,
        augment_advisor: AugmentAdvisor,
        grounder: Optional[SetOfMarksGrounder] = None,
    ) -> None:
        self.db = db
        self.item_planner = item_planner
        self.augment_advisor = augment_advisor
        self.grounder = grounder or SetOfMarksGrounder()

    def _champ_name(self, ck: str) -> str:
        ch = self.db.champions.get(ck)
        return ch.name if ch else ck.title()

    def _champ_cost(self, ck: str) -> int:
        ch = self.db.champions.get(ck)
        return int(ch.cost) if ch else 1

    def _copy_count(self, state_dict: Dict[str, Any], ck: str) -> Tuple[int, int]:
        """Return (one_star_count, two_star_count) across board + bench."""
        c1, c2 = 0, 0
        for u in list((state_dict.get("board") or {}).values()) + list((state_dict.get("bench") or {}).values()):
            if u.get("key") == ck:
                st = int(u.get("star", 1))
                if st == 1:
                    c1 += 1
                elif st == 2:
                    c2 += 1
        return c1, c2

    def _find_best_unit_for_item(
        self,
        board: Dict[str, Dict[str, Any]],
        champ_key: str,
        target_set: Set[str],
    ) -> Optional[Tuple[int, int]]:
        """Find the best board unit (rc) with <3 items matching champ_key, or highest-priority carry fallback."""
        exact: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        fallback: List[Tuple[Tuple[int, int, int], Tuple[int, int]]] = []
        for rc_str, u in board.items():
            if len(u.get("items") or []) >= 3:
                continue
            r_s, c_s = rc_str.split(",")
            rc = (int(r_s), int(c_s))
            uk = u.get("key", "")
            star = int(u.get("star", 1))
            cost = self._champ_cost(uk)
            if champ_key and uk == champ_key:
                exact.append(((star, cost), rc))
            else:
                in_tgt = 1 if uk in target_set else 0
                fallback.append(((in_tgt, star, cost), rc))
        if exact:
            exact.sort(key=lambda x: x[0], reverse=True)
            return exact[0][1]
        if not champ_key and fallback:
            fallback.sort(key=lambda x: x[0], reverse=True)
            return fallback[0][1]
        return None

    def plan(
        self,
        state: TFTGameStateTracker,
        win: Dict[str, Any],
        target_comp: Optional[MetaComp] = None,
        target_champs: Optional[List[str]] = None,
        phase: Optional[str] = None,
        augment_choices: Optional[List[str]] = None,
        armory_items: Optional[List[Dict[str, Any]]] = None,
        loot_orbs_xy: Optional[List[Tuple[int, int]]] = None,
        carousel_ctx: Optional[Dict[str, Any]] = None,
        llm_plan: Optional[Dict[str, Any]] = None,
        enemy_side: str = "center",
        mirror_side: bool = False,
        shop_locked: bool = False,
        uninspected_hexes: Optional[List[Tuple[int, int]]] = None,
        max_board_override: Optional[int] = None,
        allow_scout_in_combat: bool = True,
    ) -> List[AgentAction]:
        state_dict = state.to_dict()
        stage = str(state_dict.get("stage") or "2-1")
        gold = int(state_dict.get("gold") or 0)
        hp = int(state_dict.get("hp") or 100)
        level = max(1, int(state_dict.get("level") or 1))
        shop: List[Optional[str]] = state_dict.get("shop") or [None] * 5
        board: Dict[str, Dict[str, Any]] = state_dict.get("board") or {}
        bench: Dict[str, Dict[str, Any]] = state_dict.get("bench") or {}
        item_bench: List[Dict[str, Any]] = state_dict.get("item_bench") or []
        augs_picked: List[str] = state_dict.get("augments") or []

        directives = AugmentDirectives.from_augments(augs_picked)
        max_board = max_board_override if max_board_override is not None else max(1, level + directives.bonus_team_size)
        active_phase = phase or ("combat" if state_dict.get("in_combat") else "planning")

        target_list = list(target_champs or (target_comp.champs if target_comp else []) or state_dict.get("target_champs") or [])
        target_set: Set[str] = {normalize_champ_key(c) for c in target_list if c}
        llm_buy_set: Set[str] = {normalize_champ_key(c) for c in ((llm_plan or {}).get("buy") or []) if c}
        llm_sell_set: Set[str] = {normalize_champ_key(c) for c in ((llm_plan or {}).get("sell") or []) if c}
        llm_out_set: Set[str] = {normalize_champ_key(c) for c in ((llm_plan or {}).get("out") or []) if c}
        buy_interest_set = target_set | llm_buy_set

        play_style = target_comp.play_style if target_comp else "Fast 8"
        raw_actions: List[AgentAction] = []

        # ===================================================================
        # A) CAROUSEL PHASE (2-phase Orbit / Grab navigation)
        # ===================================================================
        if active_phase == "carousel":
            ctx = carousel_ctx or {}
            center = tuple(ctx.get("center_xy") or win.get("arena_center_pt") or (960, 540))
            tac = tuple(ctx.get("tactician_xy") or (center[0] - 260, center[1] + 120))
            tgt = tuple(ctx.get("target_xy") or (center[0] + 180, center[1] - 80))
            obs = [tuple(o) for o in (ctx.get("obstacles_xy") or [])]
            mode, wp = plan_carousel_orbit(tac, tgt, center, obs, scale=float(win.get("scale") or 1.0))
            mode_vi = "Đi vòng né tướng" if mode == "orbit" else "Lao thẳng nhặt đồ"
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.CAROUSEL_MOVE,
                    params={"tactician_xy": tac, "waypoint_xy": wp, "mode": mode},
                    priority=100,
                    label=f"Chợ: {mode_vi}",
                    reason=f"Carousel {mode} -> {wp}",
                )
            )
            return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

        # ===================================================================
        # B) MODAL OVERLAYS: AUGMENT PICK / REROLL & ARMORY PICK
        # ===================================================================
        if augment_choices:
            scored = self.augment_advisor.score_choices(augment_choices, target_comp, stage=stage)
            choices = scored.get("choices") or []
            if choices:
                best = max(choices, key=lambda c: c["score"])
                worst = min(choices, key=lambda c: c["score"])
                if worst["score"] < 62.0 and best["score"] < 88.0:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.REROLL_AUGMENT,
                            params={"index": int(worst["index"]), "name": worst["name"]},
                            priority=98,
                            label=f"Đổi Lõi #{int(worst['index']) + 1} ({worst['name'][:18]})",
                            reason=f"Điểm thấp ({worst['score']:.0f}) và chưa có Lõi S-tier",
                        )
                    )
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.PICK_AUGMENT,
                        params={"index": int(best["index"]), "name": best["name"]},
                        priority=96,
                        label=f"Chọn Lõi [{best['tier']}]: {best['name'][:22]}",
                        reason=best["reason"],
                    )
                )

        if armory_items:
            bench_comps = [
                normalize_item_key(it.get("key", ""))
                for it in item_bench
                if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
            ]
            scored_armory = self.item_planner.score_armory_choices(
                armory_items, target_comp, bench_comps, state.equipped_counts
            )
            if scored_armory:
                top_arm = scored_armory[0]
                a_idx = int(top_arm.get("slot_idx", top_arm.get("index", 0)))
                a_name = ITEM_VI_NAMES.get(normalize_item_key(top_arm.get("key", "")), top_arm.get("name", f"Món #{a_idx + 1}"))
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.PICK_ARMORY,
                        params={"index": a_idx, "item_key": top_arm.get("key", "")},
                        priority=97,
                        label=f"Lò Rèn: Chọn {a_name}",
                        reason=top_arm.get("reason", "Tối ưu đội hình"),
                    )
                )

        # ===================================================================
        # C) SHOP BUY & SHOP LOCK (Allowed in Planning & Combat if bench space)
        # ===================================================================
        has_unbought_target = False
        free_bench_slots = [i for i in range(9) if str(i) not in bench]

        for slot_idx, raw_ck in enumerate(shop[:5]):
            ck = normalize_champ_key(raw_ck or "")
            if not ck or ck not in buy_interest_set:
                continue
            has_unbought_target = True
            cost = self._champ_cost(ck)
            c1, c2 = self._copy_count(state_dict, ck)
            completes_merge = (c1 >= 2) or (c1 >= 1 and c2 >= 2)
            if gold >= cost and (free_bench_slots or completes_merge):
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.BUY_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=92 if completes_merge else 90,
                        label=f"Mua {self._champ_name(ck)} (ô {slot_idx + 1})",
                        reason="Lên sao ngay!" if completes_merge else "Tướng mục tiêu trong đội hình",
                    )
                )
            elif gold < cost and not shop_locked and (cost >= 3 or completes_merge):
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.LOCK_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=88,
                        label=f"Khóa Shop giữ {self._champ_name(ck)}",
                        reason=f"Thiếu vàng ({gold}g < {cost}g) cho tướng quan trọng",
                    )
                )

        # ===================================================================
        # D) PLANNING-ONLY TACTICAL ACTIONS (Orbs, Anvils, Board, Items, Consumables)
        # ===================================================================
        if active_phase == "planning":
            # D1) Loot Orbs
            for oi, xy in enumerate((loot_orbs_xy or [])[:2]):
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.PICKUP_ORB,
                        params={"xy": (int(xy[0]), int(xy[1])), "orb_idx": oi},
                        priority=95,
                        label=f"Nhặt Hộp Báu Vật #{oi + 1}",
                        reason="Phát hiện hộp đồ/vàng trên sân",
                    )
                )

            # D2) Open Anvils / Tome of Traits in item bench
            for i_idx, it in enumerate(item_bench):
                ik = normalize_item_key(it.get("key", ""))
                if "anvil" in ik or "tomeoftraits" in ik:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.OPEN_ANVIL,
                            params={"slot_idx": i_idx, "item_key": ik},
                            priority=93,
                            label=f"Mở Gói Trang Bị (ô {i_idx + 1})",
                            reason="Kéo gói đồ/búa rèn ra giữa sân để chọn trang bị",
                        )
                    )
                    break

            # Desired MetaTFT positioning map
            desired_pos: Dict[Tuple[int, int], str] = {}
            if target_comp is not None:
                desired_pos = build_counter_positioning(
                    target_comp,
                    self.db,
                    mirror_side=mirror_side,
                    enemy_side=enemy_side,
                )
            champ_to_desired_hex: Dict[str, Tuple[int, int]] = {ck: rc for rc, ck in desired_pos.items()}
            occupied_rc: Set[Tuple[int, int]] = {
                (int(k.split(",")[0]), int(k.split(",")[1])) for k in board.keys()
            }

            # D3) Deploy Bench -> Board (fill empty board capacity or upgrade weak non-target)
            if bench:
                bench_candidates: List[Tuple[Tuple[int, int, int], int, Dict[str, Any]]] = []
                for b_str, u in bench.items():
                    uk = u.get("key", "")
                    if uk in llm_sell_set:
                        continue
                    score_tuple = (
                        1 if uk in target_set else 0,
                        int(u.get("star", 1)),
                        self._champ_cost(uk),
                    )
                    bench_candidates.append((score_tuple, int(b_str), u))
                bench_candidates.sort(key=lambda x: x[0], reverse=True)

                if len(board) < max_board and bench_candidates:
                    _, b_idx, best_u = bench_candidates[0]
                    uk = best_u.get("key", "")
                    dst_rc = champ_to_desired_hex.get(uk)
                    if dst_rc is None or dst_rc in occupied_rc:
                        # Pick any desired hex not occupied, else first empty hex
                        free_desired = [rc for rc in desired_pos.keys() if rc not in occupied_rc]
                        if free_desired:
                            dst_rc = free_desired[0]
                        else:
                            ch = self.db.champions.get(uk)
                            pref_rows = (0, 1, 2, 3) if (ch and ch.role in ("tank", "bruiser")) else (3, 2, 1, 0)
                            dst_rc = next(
                                ((r, c) for r in pref_rows for c in (3, 2, 4, 1, 5, 0, 6) if (r, c) not in occupied_rc),
                                (0, 3),
                            )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.DEPLOY_BENCH_TO_BOARD,
                            params={"bench_idx": b_idx, "row": dst_rc[0], "col": dst_rc[1], "champ_key": uk},
                            priority=87,
                            label=f"Đưa {self._champ_name(uk)} (#{b_idx + 1}) → ({dst_rc[0]},{dst_rc[1]})",
                            reason=f"Đang thiếu tướng trên sân ({len(board)}/{max_board})",
                        )
                    )
                elif bench_candidates and board:
                    # Check if top target bench unit should swap with a non-target 1★ board unit without items
                    _, b_idx, best_u = bench_candidates[0]
                    uk = best_u.get("key", "")
                    if uk in target_set:
                        weak_board = [
                            (rc_str, bu)
                            for rc_str, bu in board.items()
                            if bu.get("key", "") not in target_set
                            and int(bu.get("star", 1)) == 1
                            and not (bu.get("items") or [])
                        ]
                        if weak_board:
                            rc_str, bu = weak_board[0]
                            r0, c0 = map(int, rc_str.split(","))
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.DEPLOY_BENCH_TO_BOARD,
                                    params={"bench_idx": b_idx, "row": r0, "col": c0, "champ_key": uk, "swap_out": bu.get("key", "")},
                                    priority=84,
                                    label=f"Thay {self._champ_name(uk)} vào chỗ {self._champ_name(bu.get('key', ''))}",
                                    reason="Ưu tiên tướng chuẩn đội hình mục tiêu lên sân",
                                )
                            )

            # D4) Bench from Board (if LLM specifically requests `out` and bench has empty slot)
            if llm_out_set and free_bench_slots:
                for rc_str, u in board.items():
                    if u.get("key", "") in llm_out_set:
                        r0, c0 = map(int, rc_str.split(","))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.BENCH_FROM_BOARD,
                                params={"row": r0, "col": c0, "bench_idx": free_bench_slots[0], "champ_key": u.get("key", "")},
                                priority=82,
                                label=f"Rút {self._champ_name(u.get('key', ''))} về Bench #{free_bench_slots[0] + 1}",
                                reason="Theo kế hoạch xoay bài AI",
                            )
                        )
                        break

            # D5) Consumables: Champion Duplicators (Small <=2g, Lesser <=3g, Large 1-5g)
            for i_idx, it in enumerate(item_bench):
                ik = normalize_item_key(it.get("key", ""))
                if "duplicator" not in ik:
                    continue
                max_cost = 2 if "small" in ik else (3 if "lesser" in ik else 5)
                best_dup_target: Optional[Tuple[int, str, Any, str, int]] = None
                for zone, mapping in (("board", board), ("bench", bench)):
                    for loc_k, u in mapping.items():
                        uk = u.get("key", "")
                        if uk not in target_set:
                            continue
                        cost = self._champ_cost(uk)
                        if cost > max_cost:
                            continue
                        c1, c2 = self._copy_count(state_dict, uk)
                        hits_3 = (c2 == 2 and c1 == 2)
                        hits_2 = (c1 == 2 and cost >= (3 if max_cost == 5 else 2))
                        if hits_3 or hits_2:
                            score = (100 if hits_3 else 50) + cost * 5
                            loc_val = tuple(map(int, loc_k.split(","))) if zone == "board" else int(loc_k)
                            if best_dup_target is None or score > best_dup_target[0]:
                                best_dup_target = (score, zone, loc_val, uk, cost)
                if best_dup_target is not None:
                    _, zone, loc_val, uk, cost = best_dup_target
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.USE_DUPLICATOR,
                            params={
                                "slot_idx": i_idx,
                                "duplicator_key": ik,
                                "zone": zone,
                                "loc": loc_val,
                                "unit_cost": cost,
                                "champ_key": uk,
                            },
                            priority=83,
                            label=f"Nhân bản {self._champ_name(uk)} ({ITEM_VI_NAMES.get(ik, 'Duplicator')})",
                            reason="Dùng Máy Nhân Bản chốt nâng sao tức thì",
                        )
                    )
                    break

            # D6) Consumables: Magnetic Remover & Reforger
            for i_idx, it in enumerate(item_bench):
                ik = normalize_item_key(it.get("key", ""))
                if ik == "magneticremover":
                    # Find non-target holder with >= 1 item when a target board carry has < 3 items
                    carry_needs_items = any(
                        u.get("key", "") in target_set and len(u.get("items") or []) < 3
                        for u in board.values()
                    )
                    if carry_needs_items:
                        for rc_str, u in board.items():
                            held = u.get("items") or []
                            if u.get("key", "") not in target_set and len(held) >= 1:
                                r0, c0 = map(int, rc_str.split(","))
                                raw_actions.append(
                                    AgentAction(
                                        action_type=ActionType.USE_MAGNETIC_REMOVER,
                                        params={"slot_idx": i_idx, "zone": "board", "loc": (r0, c0), "champ_key": u.get("key", "")},
                                        priority=79,
                                        label=f"Nam Châm gỡ {len(held)} đồ từ {self._champ_name(u.get('key', ''))}",
                                        reason="Chuyển trang bị sang Carry chính trong đội hình",
                                    )
                                )
                                break
                elif ik == "reforger":
                    # Suggest reforging an off-BIS completed item on a non-target holder
                    bis_all: Set[str] = set()
                    if target_comp:
                        for lst in target_comp.items.values():
                            bis_all.update(normalize_item_key(x) for x in lst)
                    for rc_str, u in board.items():
                        held = [normalize_item_key(x) for x in (u.get("items") or [])]
                        if held and bis_all and all(x not in bis_all and x not in BASE_COMPONENTS_VI for x in held):
                            r0, c0 = map(int, rc_str.split(","))
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.USE_REFORGER,
                                    params={"slot_idx": i_idx, "zone": "board", "loc": (r0, c0), "champ_key": u.get("key", "")},
                                    priority=68,
                                    label=f"Búa Rèn đổi đồ trên {self._champ_name(u.get('key', ''))}",
                                    reason="Trang bị hiện tại không khớp BIS đội hình",
                                )
                            )
                            break

            # D7) Craft BIS Pairs & Equip Completed Items
            owned_board_champs = [u.get("key", "") for u in board.values()]
            craft_advice = self.item_planner.get_item_craft_advice(
                item_bench, target_comp, owned_board_champs, state.equipped_counts
            )
            for adv in craft_advice:
                if directives.pandora_items and adv.get("tag") == "GIỮ MÁU":
                    continue
                target_rc = self._find_best_unit_for_item(board, adv.get("champ_key", ""), target_set)
                if target_rc is None:
                    continue
                comps = adv.get("components") or []
                if len(comps) == 2:
                    c1, c2 = comps[0], comps[1]
                    s1 = next((i for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == c1), None)
                    s2 = next(
                        (i for i, it in enumerate(item_bench) if i != s1 and normalize_item_key(it.get("key", "")) == c2),
                        None,
                    )
                    if s1 is not None and s2 is not None:
                        u_key = board.get(f"{target_rc[0]},{target_rc[1]}", {}).get("key", adv.get("champ_key", ""))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.CRAFT_BIS_PAIR,
                                params={
                                    "slot_a": s1,
                                    "slot_b": s2,
                                    "zone": "board",
                                    "loc": target_rc,
                                    "item_key": adv["item_key"],
                                    "item_name": adv["item_name"],
                                    "champ_key": u_key,
                                },
                                priority=77 if adv.get("tag") == "GHÉP BIS" else 72,
                                label=f"Ghép {adv['item_name']} → {self._champ_name(u_key)}",
                                reason=f"[{adv.get('tag', 'BIS')}] Kéo ô #{max(s1, s2) + 1} rồi #{min(s1, s2) + 1}",
                            )
                        )
                        break
                else:
                    s_idx = next(
                        (i for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == adv["item_key"]),
                        None,
                    )
                    if s_idx is not None:
                        u_key = board.get(f"{target_rc[0]},{target_rc[1]}", {}).get("key", adv.get("champ_key", ""))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.EQUIP_ITEM,
                                params={
                                    "slot_idx": s_idx,
                                    "zone": "board",
                                    "loc": target_rc,
                                    "item_key": adv["item_key"],
                                    "item_name": adv["item_name"],
                                    "champ_key": u_key,
                                },
                                priority=78,
                                label=f"Lắp {adv['item_name']} → {self._champ_name(u_key)}",
                                reason=f"[{adv.get('tag', 'BIS')}] Lắp trang bị hoàn chỉnh ngay",
                            )
                        )
                        break

            # D8) MetaTFT Positioning Swap / Mirror Board
            if (llm_plan or {}).get("mirror_side") and len(occupied_rc) >= 2:
                asym = [rc for rc in sorted(occupied_rc) if rc[1] != 3]
                if asym:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.MIRROR_BOARD,
                            params={"occupied_hexes": asym},
                            priority=71,
                            label=f"Lật cánh toàn bộ sân ({len(asym)} tướng)",
                            reason="Né Carry/khống chế cánh đối thủ",
                        )
                    )
            elif desired_pos and board:
                for rc_str, u in board.items():
                    uk = u.get("key", "")
                    cur_rc = tuple(map(int, rc_str.split(",")))
                    want_rc = champ_to_desired_hex.get(uk)
                    if want_rc is not None and want_rc != cur_rc:
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.SWAP_BOARD_UNITS,
                                params={
                                    "src_row": cur_rc[0],
                                    "src_col": cur_rc[1],
                                    "dst_row": want_rc[0],
                                    "dst_col": want_rc[1],
                                    "champ_key": uk,
                                },
                                priority=70,
                                label=f"Xếp {self._champ_name(uk)} ({cur_rc[0]},{cur_rc[1]}) → ({want_rc[0]},{want_rc[1]})",
                                reason="Khớp vị trí chuẩn MetaTFT",
                            )
                        )
                        break

            # D9) Inspect Untracked Board Units
            if uninspected_hexes:
                for rc in uninspected_hexes:
                    if f"{rc[0]},{rc[1]}" not in board:
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.INSPECT_UNIT,
                                params={"zone": "board", "loc": rc},
                                priority=60,
                                label=f"Soi thông tin ô ({rc[0]},{rc[1]})",
                                reason="Đọc tên, sao và trang bị tướng chưa rõ",
                            )
                        )
                        break

        # ===================================================================
        # E) BENCH OVERFLOW / CLEAR MIND SELL (Safe in Planning & Combat)
        # ===================================================================
        need_sell_bench = (
            directives.bench_mode == "clear"
            or len(bench) >= 8
            or bool(llm_sell_set)
        )
        if need_sell_bench and bench:
            sell_cands: List[Tuple[Tuple[int, int, int], int, Dict[str, Any]]] = []
            for b_str, u in bench.items():
                uk = u.get("key", "")
                star = int(u.get("star", 1))
                if star >= 3 or (u.get("items") or []):
                    continue
                is_llm_sell = 0 if uk in llm_sell_set else 1
                is_target = 1 if uk in target_set else 0
                if directives.bench_mode != "clear" and is_target and is_llm_sell == 1 and len(bench) < 9:
                    continue
                sell_cands.append(((is_llm_sell, is_target, star), int(b_str), u))
            if sell_cands:
                sell_cands.sort(key=lambda x: x[0])
                _, b_idx, su = sell_cands[0]
                reason = (
                    "Lõi Thông Thoáng (giữ hàng chờ trống nhận +3 XP)"
                    if directives.bench_mode == "clear"
                    else ("Dọn hàng chờ đầy" if len(bench) >= 8 else "Bán theo kế hoạch AI")
                )
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.SELL_BENCH,
                        params={"bench_idx": b_idx, "champ_key": su.get("key", "")},
                        priority=66 if directives.bench_mode == "clear" else 64,
                        label=f"Bán {self._champ_name(su.get('key', ''))} (Bench #{b_idx + 1})",
                        reason=reason,
                    )
                )

        # ===================================================================
        # F) ECONOMY: BUY XP ('F') & ROLL SHOP ('D')
        # ===================================================================
        do_xp, xp_reason = LevelingPlanner.should_buy_xp(stage, level, gold, hp, play_style, directives)
        if not do_xp and (llm_plan or {}).get("economy") == "buy_xp" and gold >= 4 and level < 10:
            do_xp, xp_reason = True, "AI đề xuất lên cấp"
        if do_xp:
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.BUY_XP,
                    params={"level": level, "gold": gold},
                    priority=54,
                    label=f"Mua XP [F] → Lv{level + 1}",
                    reason=xp_reason,
                )
            )

        do_roll, roll_reason = RollPlanner.should_roll(
            stage, level, gold, hp, play_style, has_unbought_target, directives
        )
        if not do_roll and not has_unbought_target and (llm_plan or {}).get("economy") == "roll" and gold >= 2:
            do_roll, roll_reason = True, "AI đề xuất roll tìm bài"
        if do_roll:
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.ROLL_SHOP,
                    params={"gold": gold},
                    priority=48,
                    label=f"Đổi Shop [D] ({gold}g)",
                    reason=roll_reason,
                )
            )

        # ===================================================================
        # G) COMBAT SCOUTING (Passive board scout while fighting)
        # ===================================================================
        if active_phase == "combat" and allow_scout_in_combat and not raw_actions:
            raw_actions.append(
                AgentAction(
                    action_type=ActionType.SCOUT_NEXT_BOARD,
                    params={},
                    priority=35,
                    label="Scout nhà đối thủ [3]",
                    reason="Tranh thủ lúc giao tranh soi cánh Carry lobby",
                )
            )

        return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

    def _finalize(
        self,
        raw_actions: List[AgentAction],
        phase: str,
        state_dict: Dict[str, Any],
        max_board: int,
        win: Dict[str, Any],
    ) -> List[AgentAction]:
        valid: List[AgentAction] = []
        seen_sigs: Set[str] = set()
        for act in sorted(raw_actions, key=lambda a: a.priority, reverse=True):
            if act.signature in seen_sigs:
                continue
            ok, _reason = ActionInvariantValidator.validate(act, phase, state_dict, max_board)
            if not ok:
                continue
            self.grounder.attach_coordinates(win, act)
            seen_sigs.add(act.signature)
            valid.append(act)
            if len(valid) >= 8:
                break
        return valid
