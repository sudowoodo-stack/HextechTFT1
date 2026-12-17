"""Phase-Gated Tactical FSM Planner fusing GameState, MetaTFT Positioning, Item/Augment/Econ Planners, and Qwen LLM into 22+ Symbolic Actions."""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    ITEM_ROLE_MAP,
    ITEM_VI_NAMES,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..engine.game_state import TFTGameStateTracker
from ..engine.planners import (
    AugmentAdvisor,
    AugmentContext,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    LevelingPlanner,
    RollPlanner,
    breaks_interest,
    build_counter_positioning,
    is_board_stabilized,
    parse_stage,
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
        comp_selector: Optional[DynamicCompSelector] = None,
    ) -> None:
        self.db = db
        self.item_planner = item_planner
        self.augment_advisor = augment_advisor
        self.grounder = grounder or SetOfMarksGrounder()
        self.comp_selector = comp_selector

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

    def _has_three_star(self, state_dict: Dict[str, Any], ck: str) -> bool:
        for u in list((state_dict.get("board") or {}).values()) + list((state_dict.get("bench") or {}).values()):
            if u.get("key") == ck and int(u.get("star", 1)) >= 3:
                return True
        return False

    def _trait_synergy_delta(
        self,
        board: Dict[str, Dict[str, Any]],
        cand_ck: str,
        comp_traits: Set[str],
    ) -> float:
        """Score trait breakpoint synergy gained by adding `cand_ck` to `board` using `db.trait_breakpoints`."""
        ck = normalize_champ_key(cand_ck)
        if not ck or ck == "unknown":
            return 0.0
        ch_cand = self.db.champions.get(ck)
        if not ch_cand or not ch_cand.traits:
            return 0.0
        unique_board = {
            normalize_champ_key(u.get("key", ""))
            for u in board.values()
            if u.get("key") and u.get("key") != "unknown"
        }
        if ck in unique_board:
            return 0.0

        trait_counts: Counter[str] = Counter()
        for b_ck in unique_board:
            ch_b = self.db.champions.get(b_ck)
            if ch_b:
                for tr in ch_b.traits:
                    trait_counts[tr] += 1

        bp_map = getattr(self.db, "trait_breakpoints", None) or {}
        delta = 0.0
        for tr in ch_cand.traits:
            before = trait_counts[tr]
            after = before + 1
            tr_norm = strip_accents(tr).lower()
            raw_bps = bp_map.get(tr) or bp_map.get(tr_norm) or [2, 4, 6]
            bps = [int(b) for b in raw_bps if int(b) > 0] if isinstance(raw_bps, (list, tuple, set)) else [2, 4, 6]
            is_comp_trait = (tr in comp_traits) or (tr_norm in comp_traits)
            if any(before < bp <= after for bp in bps):
                delta += 14.0 if is_comp_trait else 9.0
            elif any(after + 1 == bp for bp in bps):
                delta += 3.0 if is_comp_trait else 1.5
        return delta

    def _unit_combat_score(
        self,
        unit: Dict[str, Any],
        board_without: Dict[str, Dict[str, Any]],
        target_set: Set[str],
        llm_in_set: Set[str],
        comp_traits: Set[str],
    ) -> float:
        """Unified combat power score combining star level, cost, target/LLM priority, items, and trait breakpoints."""
        uk = normalize_champ_key(unit.get("key", ""))
        if not uk or uk == "unknown":
            return 8.0
        star = max(1, int(unit.get("star", 1)))
        cost = self._champ_cost(uk)
        n_items = len(unit.get("items") or [])
        star_base = 65.0 if star >= 3 else (28.0 if star == 2 else 10.0)
        cost_mult = 15.0 if star >= 3 else (9.5 if star == 2 else 5.5)
        score = star_base + cost * cost_mult
        if uk in target_set:
            score += 10.0
        if uk in llm_in_set:
            score += 8.0
        score += n_items * 14.0
        score += self._trait_synergy_delta(board_without, uk, comp_traits)
        return score

    def _find_best_unit_for_item(
        self,
        board: Dict[str, Dict[str, Any]],
        champ_key: str,
        target_set: Set[str],
        allowed_loose: Optional[Set[str]] = None,
        forbid_unrelated_loose: bool = False,
        allow_fallback: bool = False,
        item_key: str = "",
    ) -> Optional[Tuple[int, int]]:
        """Find the best board unit (rc) eligible to receive an item or 2-component craft."""
        norm_ik = normalize_item_key(item_key) if item_key else ""
        requires_empty_slots = norm_ik in ("thiefsgloves", "thiefsglovesradiant")
        item_role = ITEM_ROLE_MAP.get(norm_ik, "") if norm_ik else ""
        exact: List[Tuple[Tuple[int, int, int], Tuple[int, int]]] = []
        fallback: List[Tuple[Tuple[int, int, int, int, int], Tuple[int, int]]] = []
        for rc_str, u in board.items():
            raw_items = u.get("items") or []
            norm_items = [normalize_item_key(x) for x in raw_items if normalize_item_key(x)]
            if requires_empty_slots and len(norm_items) > 0:
                continue
            loose_items = [x for x in norm_items if x in BASE_COMPONENTS_VI]
            has_matching_loose = 1 if (allowed_loose and any(x in allowed_loose for x in loose_items)) else 0

            if forbid_unrelated_loose and loose_items and not has_matching_loose:
                continue
            if len(norm_items) >= 3 and not has_matching_loose:
                continue

            r_s, c_s = rc_str.split(",")
            rc = (int(r_s), int(c_s))
            uk = u.get("key", "")
            star = int(u.get("star", 1))
            cost = self._champ_cost(uk)
            if champ_key and uk == champ_key:
                exact.append(((has_matching_loose, star, cost), rc))
            else:
                ch = self.db.champions.get(uk)
                u_role = ch.role if ch else ""
                role_match = 0
                if item_role and u_role:
                    if item_role == u_role:
                        role_match = 2
                    elif item_role == "tank" and u_role == "bruiser":
                        role_match = 1
                    elif item_role == "bruiser" and u_role in ("tank", "ad"):
                        role_match = 1
                    elif item_role == "ad" and u_role in ("bruiser", "ap"):
                        role_match = 1
                    elif item_role == "ap" and u_role == "ad":
                        role_match = 1
                in_tgt = 1 if uk in target_set else 0
                fallback.append(((has_matching_loose, role_match, in_tgt, star, cost), rc))
        if exact:
            exact.sort(key=lambda x: x[0], reverse=True)
            return exact[0][1]
        if (not champ_key or allow_fallback) and fallback:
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
        camera_away: bool = False,
        rerolled_aug_slots: Optional[Set[int]] = None,
        bench_full_hint: bool = False,
        gold_known: bool = True,
        orb_blacklist: Optional[List[Tuple[int, int]]] = None,
        swap_cooldown_pairs: Optional[Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
        last_scout_ts: float = 0.0,
        allow_carousel_fallback: bool = True,
        anvil_opening_wait: bool = False,
        overall_win_chance: float = 50.0,
        remover_cooldown_locs: Optional[Set[Tuple[str, Any]]] = None,
        round_timer_s: Optional[int] = None,
        live_players: Optional[List[Any]] = None,
        aug_reroll_available: Optional[List[bool]] = None,
        aug_tiers: Optional[List[str]] = None,
        aug_card_geoms: Optional[List[Dict[str, Any]]] = None,
    ) -> List[AgentAction]:
        state_dict = state.to_dict()
        stage = str(state_dict.get("stage") or "2-1")
        stage_num, round_num = parse_stage(stage) or (2, 1)
        gold = int(state_dict.get("gold") or 0)
        hp = int(state_dict.get("hp") or 100)
        level = max(1, int(state_dict.get("level") or 1))
        cur_xp = int(getattr(state, "cur_xp", 0) or 0)
        max_xp = int(getattr(state, "max_xp", 0) or 0)
        shop: List[Optional[str]] = state_dict.get("shop") or [None] * 5
        board: Dict[str, Dict[str, Any]] = state_dict.get("board") or {}
        bench: Dict[str, Dict[str, Any]] = state_dict.get("bench") or {}
        item_bench: List[Dict[str, Any]] = state_dict.get("item_bench") or []
        augs_picked: List[str] = state_dict.get("augments") or []
        comp_traits: Set[str] = (
            set(target_comp.traits) | {strip_accents(t).lower() for t in target_comp.traits}
            if (target_comp and target_comp.traits)
            else set()
        )

        directives = AugmentDirectives.from_augments(
            augs_picked,
            equipped_items=state.equipped_counts,
            db=self.db,
        )
        max_board = max_board_override if max_board_override is not None else max(1, level + directives.bonus_team_size)
        active_phase = phase or ("combat" if state_dict.get("in_combat") else "planning")

        # ===================================================================
        # 0) CAMERA RETURN GUARD (C1): Immediately snap back home if scouting away
        # ===================================================================
        if camera_away and active_phase != "carousel":
            return self._finalize(
                [
                    AgentAction(
                        action_type=ActionType.RETURN_HOME_BOARD,
                        params={},
                        priority=99,
                        label="Quay về sân nhà [Space]",
                        reason="Camera đang ở sân đối thủ — quay về sân nhà ngay",
                    )
                ],
                active_phase,
                state_dict,
                max_board,
                win,
            )

        # H7: Respect intentionally emptied target_champs=[] without resurrecting 3★ targets
        if target_champs is not None:
            target_list = list(target_champs)
        else:
            target_list = list((target_comp.champs if target_comp else []) or state_dict.get("target_champs") or [])
        target_set: Set[str] = {normalize_champ_key(c) for c in target_list if c}
        if directives.hero_augment_champ:
            hero_ck_dir = normalize_champ_key(directives.hero_augment_champ)
            if hero_ck_dir:
                target_set.add(hero_ck_dir)

        # H1: Merge MetaTFT early_options[str(level)] (Lv <= 7) into buy_interest_set
        early_interest_set: Set[str] = set()
        if target_comp is not None and level <= 7 and target_comp.early_options and (target_champs is None or bool(target_list)):
            eo_key = str(level) if str(level) in target_comp.early_options else ("4" if level < 4 and "4" in target_comp.early_options else "")
            if eo_key:
                for opt in (target_comp.early_options.get(eo_key) or [])[:2]:
                    for c in (opt.get("champs") or []):
                        nc = normalize_champ_key(c)
                        if nc and not self._has_three_star(state_dict, nc):
                            early_interest_set.add(nc)

        # H3: Support both Qwen3 schema (action/in/out/sell) and legacy schema (economy/buy)
        llm = llm_plan or {}
        llm_action = str(llm.get("action") or "").lower().strip()
        llm_economy = str(llm.get("economy") or "").lower().strip()
        llm_buy_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("buy") or []) if c}
        llm_in_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("in") or []) if c}
        llm_sell_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("sell") or []) if c}
        llm_out_set: Set[str] = {normalize_champ_key(c) for c in (llm.get("out") or []) if c}
        buy_interest_set = target_set | early_interest_set | llm_buy_set

        play_style = target_comp.play_style if target_comp else "Fast 8"
        raw_actions: List[AgentAction] = []

        # ===================================================================
        # A) CAROUSEL PHASE (2-phase Orbit / Grab navigation — no blind clicks!)
        # ===================================================================
        if active_phase == "carousel":
            ctx = carousel_ctx or {}
            has_real_ctx = bool(ctx.get("target_xy") and ctx.get("tactician_xy"))
            if not has_real_ctx and not allow_carousel_fallback:
                return []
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
        # B) MODAL OVERLAYS: AUGMENT PICK / REROLL & ARMORY PICK (Exclusive Modal Guard)
        # ===================================================================
        if augment_choices:
            contested_cnt = 0
            if self.comp_selector is not None and target_comp is not None and live_players:
                try:
                    contested_cnt = self.comp_selector._count_live_contesters(target_comp, live_players)
                except Exception:
                    contested_cnt = 0
            aug_ctx = AugmentContext.from_state_dict(
                state_dict,
                live_players=live_players,
                overall_win_chance=overall_win_chance,
                contested_count=contested_cnt,
                round_timer_s=round_timer_s,
                equipped_counts=dict(state.equipped_counts),
            )
            rerolled = {int(x) for x in (rerolled_aug_slots or set())}
            scored = self.augment_advisor.score_choices(
                augment_choices,
                target_comp,
                stage=stage,
                ctx=aug_ctx,
                rerolled_slots=rerolled,
                comp_selector=self.comp_selector,
                card_tiers=aug_tiers,
                reroll_available=aug_reroll_available,
            )
            choices = scored.get("choices") or []
            matched = [c for c in choices if float(c.get("confidence") or 0.0) >= 0.55]
            # C6: Require >=1 confident OCR match and guard combat false triggers
            if choices and matched and (active_phase != "combat" or len(matched) >= 2):
                win_cards = win.get("augment_cards") or []
                scan_cards = aug_card_geoms or []

                def _card_geom(idx_c: int) -> Dict[str, Any]:
                    g_base = dict(win_cards[idx_c]) if 0 <= idx_c < len(win_cards) else {}
                    if 0 <= idx_c < len(scan_cards) and isinstance(scan_cards[idx_c], dict):
                        for gk in ("card_rect", "title_rect", "reroll_rect", "click_pt", "reroll_pt"):
                            if scan_cards[idx_c].get(gk):
                                g_base[gk] = scan_cards[idx_c][gk]
                    return g_base

                def _build_aug_params(ch_d: Dict[str, Any], is_reroll: bool) -> Dict[str, Any]:
                    idx_c = int(ch_d["index"])
                    geom = _card_geom(idx_c)
                    ap: Dict[str, Any] = {
                        "index": idx_c,
                        "name": str(ch_d.get("name") or ""),
                        "api_name": str(ch_d.get("api_name") or ""),
                        "tier": str(ch_d.get("tier") or ""),
                        "score": float(ch_d.get("score") or 0.0),
                        "confidence": float(ch_d.get("confidence") or 0.0),
                        "pivot_comp_title": str(ch_d.get("pivot_comp_title") or ""),
                    }
                    if is_reroll:
                        ap["rerolled_slots"] = sorted(rerolled)
                        ap["reroll_available"] = bool(ch_d.get("reroll_available", True))
                        if geom.get("reroll_pt"):
                            ap["xy"] = (int(geom["reroll_pt"][0]), int(geom["reroll_pt"][1]))
                    else:
                        if geom.get("click_pt"):
                            ap["xy"] = (int(geom["click_pt"][0]), int(geom["click_pt"][1]))
                    if geom.get("card_rect"):
                        ap["card_rect"] = [int(v) for v in geom["card_rect"]]
                    if geom.get("title_rect"):
                        ap["title_rect"] = [int(v) for v in geom["title_rect"]]
                    if geom.get("reroll_rect"):
                        ap["reroll_rect"] = [int(v) for v in geom["reroll_rect"]]
                    return ap

                best_idx = int(scored.get("best_idx", 0))
                best = next((c for c in choices if int(c["index"]) == best_idx), max(choices, key=lambda c: float(c["score"])))
                rec_action = str(scored.get("recommended_action") or "pick")
                reroll_plan = scored.get("reroll_plan") or {}
                reroll_indices = list(scored.get("reroll_indices") or [])

                if rec_action == "reroll" and reroll_indices:
                    r_idx = int(reroll_plan.get("target_idx", reroll_indices[0]))
                    r_ch = next((c for c in choices if int(c["index"]) == r_idx), None)
                    if r_ch is not None:
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.REROLL_AUGMENT,
                                params=_build_aug_params(r_ch, is_reroll=True),
                                priority=99,
                                label=f"Đổi Lõi #{r_idx + 1} ({str(r_ch['name'])[:18]})",
                                reason=str(reroll_plan.get("reason") or f"Điểm thấp ({r_ch['score']:.0f}đ) — tối ưu EV đổi miễn phí"),
                            )
                        )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.PICK_AUGMENT,
                            params=_build_aug_params(best, is_reroll=False),
                            priority=96,
                            label=f"Chọn Lõi [{best['tier']}]: {str(best['name'])[:22]}",
                            reason=str(best.get("reason") or "Lõi dự phòng cao điểm nhất"),
                        )
                    )
                else:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.PICK_AUGMENT,
                            params=_build_aug_params(best, is_reroll=False),
                            priority=98,
                            label=f"Chọn Lõi [{best['tier']}]: {str(best['name'])[:22]}",
                            reason=str(best.get("reason") or "Lõi tối ưu đội hình"),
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
                arm_params: Dict[str, Any] = {"index": a_idx, "item_key": top_arm.get("key", "")}
                if top_arm.get("click_pt"):
                    arm_params["xy"] = tuple(top_arm["click_pt"])
                if top_arm.get("rect"):
                    arm_params["rect"] = list(top_arm["rect"])
                pick_arm_act = AgentAction(
                    action_type=ActionType.PICK_ARMORY,
                    params=arm_params,
                    priority=97,
                    label=f"Lò Rèn: Chọn {a_name}",
                    reason=top_arm.get("reason", "Tối ưu đội hình"),
                )
                # Armory Modal Exclusivity: return modal action(s) immediately so nothing clicks behind the Armory modal!
                if raw_actions:
                    raw_actions.append(pick_arm_act)
                    return self._finalize(raw_actions, active_phase, state_dict, max_board, win)
                return self._finalize([pick_arm_act], active_phase, state_dict, max_board, win)
        elif anvil_opening_wait and not raw_actions:
            return []

        # Augment Modal Exclusivity Guard: ZERO shop/board/orb actions leak behind an open Augment modal!
        if any(a.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) for a in raw_actions):
            return self._finalize(raw_actions, active_phase, state_dict, max_board, win)

        # ===================================================================
        # C) SHOP BUY & SHOP LOCK (Core, Early Pairs/2★, Trait Synergy & Interest Protection)
        # ===================================================================
        has_unbought_target = False
        free_bench_slots = [i for i in range(9) if str(i) not in bench]
        bought_slots_planned: Set[int] = set()
        need_units_for_empty_board = (len(board) < max_board and not bench)
        ps_low = play_style.lower()
        slow_roll_lvl = next((tl for tl in (5, 6, 7) if f"lvl {tl}" in ps_low or f"lv{tl}" in ps_low), 0)
        is_slow_roll = slow_roll_lvl > 0
        raw_stars = (
            (getattr(target_comp, "star_targets", None) or getattr(target_comp, "stars", None) or [])
            if target_comp is not None
            else []
        )
        star_targets = {normalize_champ_key(c) for c in raw_stars if c}
        if directives.hero_augment_champ:
            hero_ck_st = normalize_champ_key(directives.hero_augment_champ)
            if hero_ck_st:
                star_targets.add(hero_ck_st)

        for slot_idx, raw_ck in enumerate(shop[:5]):
            ck = normalize_champ_key(raw_ck or "")
            if not ck or ck not in buy_interest_set:
                continue
            cost = self._champ_cost(ck)
            c1, c2 = self._copy_count(state_dict, ck)
            completes_merge = (c1 >= 2)
            is_core = ck in (target_set | llm_buy_set)
            is_star_carry = ck in star_targets

            # Fast 8/9 4th+ copy guard: avoid clogging bench buying extra copies of already-2★ units (unless Double Trouble!)
            if (
                not is_slow_roll
                and not (directives.double_trouble and is_core and c2 < 2)
                and len(board) >= max_board
                and c2 >= 1
                and not is_star_carry
                and (cost <= 3 or len(bench) >= 6 or gold < 40)
            ):
                continue

            # Slow-Roll 3★ eco discipline: at/below roll level, keep 50g interest by skipping non-star 4-5g copies that break interest
            if (
                is_slow_roll
                and level <= slow_roll_lvl
                and not is_star_carry
                and cost >= 4
                and gold_known
                and breaks_interest(gold, cost, directives.interest_cap)
                and not completes_merge
                and hp > 35
            ):
                continue

            # Interest protection for non-core (early_interest_set) buys [Track 4A]
            if (
                not is_core
                and gold_known
                and breaks_interest(gold, cost, directives.interest_cap)
                and not completes_merge
                and not need_units_for_empty_board
                and hp > 35
            ):
                continue

            has_unbought_target = True
            if gold >= cost and ((free_bench_slots and not bench_full_hint) or completes_merge):
                bought_slots_planned.add(slot_idx)
                buy_prio = 93 if (completes_merge and is_star_carry) else (92 if completes_merge else (91 if is_star_carry else (90 if is_core else 89)))
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.BUY_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=buy_prio,
                        label=f"Mua {self._champ_name(ck)} (ô {slot_idx + 1})",
                        reason=(
                            "Lên sao ngay!"
                            if completes_merge
                            else ("Tướng chủ lực 3★ Slow Roll" if is_star_carry else ("Tướng mục tiêu trong đội hình" if is_core else f"Tướng đầu trận MetaTFT Lv{level}"))
                        ),
                    )
                )
            elif (
                gold_known
                and gold < cost
                and not shop_locked
                and is_core
                and (cost >= 3 or completes_merge)
            ):
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.LOCK_SHOP,
                        params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                        priority=88,
                        label=f"Khóa Shop giữ {self._champ_name(ck)}",
                        reason=f"Thiếu vàng ({gold}g < {cost}g) cho tướng quan trọng",
                    )
                )

        # Track 3B: Early-Mid (Stage <= 3, Level <= 6) non-target 2★ completions & 1-2g early pairs
        if stage_num <= 3 and level <= 6:
            for slot_idx, raw_ck in enumerate(shop[:5]):
                if slot_idx in bought_slots_planned:
                    continue
                ck = normalize_champ_key(raw_ck or "")
                if not ck or ck in buy_interest_set or self._has_three_star(state_dict, ck):
                    continue
                cost = self._champ_cost(ck)
                if cost > 3 or gold < cost:
                    continue
                c1, _c2 = self._copy_count(state_dict, ck)
                if c1 >= 2:
                    # Instant 2★ completion (allowed even if bench full or breaks interest!)
                    bought_slots_planned.add(slot_idx)
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=91,
                            label=f"Mua lên 2★ {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason="Chốt tướng 2★ giữ máu đầu-giữa trận!",
                        )
                    )
                elif (
                    c1 == 1
                    and cost <= 2
                    and free_bench_slots
                    and not bench_full_hint
                    and directives.bench_mode != "clear"
                    and not (is_slow_roll and (len(bench) >= 5 or level >= slow_roll_lvl - 1))
                ):
                    if (
                        (stage_num, round_num) > (2, 3)
                        and gold_known
                        and breaks_interest(gold, cost, directives.interest_cap)
                        and not need_units_for_empty_board
                        and hp > 35
                    ):
                        continue
                    bought_slots_planned.add(slot_idx)
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=88,
                            label=f"Mua giữ cặp {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason="Giữ cặp rẻ 1-2v lên 2★ giữ máu",
                        )
                    )

        # H1 + Track 3A/4A: Early-game full-board safeguard with trait breakpoint synergy & interest guard
        if (
            level <= 6
            and (len(board) + len(bench) + len(bought_slots_planned)) < max_board
            and free_bench_slots
            and not bench_full_hint
        ):
            filler_cands: List[Tuple[Tuple[int, float, int], int, str, int]] = []
            for slot_idx, raw_ck in enumerate(shop[:5]):
                if slot_idx in bought_slots_planned:
                    continue
                ck = normalize_champ_key(raw_ck or "")
                if not ck or ck in buy_interest_set:
                    continue
                cost = self._champ_cost(ck)
                if cost <= 2 and gold >= cost:
                    if (
                        gold_known
                        and breaks_interest(gold, cost, directives.interest_cap)
                        and not need_units_for_empty_board
                        and hp > 35
                    ):
                        continue
                    c1, _ = self._copy_count(state_dict, ck)
                    is_pair = 1 if c1 >= 1 else 0
                    syn_delta = self._trait_synergy_delta(board, ck, comp_traits)
                    filler_cands.append(((is_pair, syn_delta, -cost), slot_idx, ck, cost))
            if filler_cands:
                filler_cands.sort(key=lambda x: x[0], reverse=True)
                needed = max(1, max_board - (len(board) + len(bench) + len(bought_slots_planned)))
                for (is_pair, syn_delta, _), slot_idx, ck, cost in filler_cands[:needed]:
                    reason_f = (
                        "Mua giữ cặp đầu trận cho đủ tướng ra sân"
                        if is_pair
                        else (f"Kích mốc tộc/hệ (+{syn_delta:.0f}đ) cho đủ đội hình" if syn_delta > 0 else "Mua tướng rẻ 1-2v giữ máu đầu trận")
                    )
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_SHOP,
                            params={"slot": slot_idx, "champ_key": ck, "cost": cost},
                            priority=86,
                            label=f"Mua tạm {self._champ_name(ck)} (ô {slot_idx + 1})",
                            reason=reason_f,
                        )
                    )

        # ===================================================================
        # D) PLANNING-ONLY TACTICAL ACTIONS (Anvils, Board, Items, Consumables, Orbs)
        # ===================================================================
        if active_phase == "planning":
            # D1) Loot Orbs (C4: lower priority 62 below Buy/Deploy/Items/Anvil & skip blacklisted)
            orb_bl = orb_blacklist or []
            picked_orbs = 0
            for xy in (loot_orbs_xy or []):
                ox, oy = int(xy[0]), int(xy[1])
                if any(math.hypot(ox - int(bx), oy - int(by)) <= 65.0 for bx, by in orb_bl):
                    continue
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.PICKUP_ORB,
                        params={"xy": (ox, oy), "orb_idx": picked_orbs},
                        priority=62,
                        label=f"Nhặt Hộp Báu Vật #{picked_orbs + 1}",
                        reason="Phát hiện hộp đồ/vàng trên sân",
                    )
                )
                picked_orbs += 1
                if picked_orbs >= 2:
                    break

            # D2) Open Anvils / Tome of Traits / Lucky Item Chest in item bench (C2: physical slot index!)
            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
                ik = normalize_item_key(it.get("key", ""))
                if any(k in ik for k in ("anvil", "tomeoftraits", "luckyitemchest")):
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.OPEN_ANVIL,
                            params={"slot_idx": phys_slot, "item_key": ik},
                            priority=93,
                            label=f"Mở Gói Trang Bị (ô {phys_slot + 1})",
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

            # D3) Deploy Bench -> Board (Unified Combat Power Board Optimizer + Double Trouble + No Scout No Pivot)
            if bench:
                board_max_star_by_key: Dict[str, int] = {}
                board_copy_counts: Counter[str] = Counter()
                for bu in board.values():
                    bk = normalize_champ_key(bu.get("key", ""))
                    if bk and bk != "unknown":
                        board_max_star_by_key[bk] = max(board_max_star_by_key.get(bk, 0), int(bu.get("star", 1)))
                        board_copy_counts[bk] += 1
                board_keys: Set[str] = set(board_max_star_by_key.keys())

                bench_candidates: List[Tuple[Tuple[int, int, float], int, Dict[str, Any]]] = []
                for b_str, u in bench.items():
                    uk = normalize_champ_key(u.get("key", ""))
                    if uk in llm_sell_set:
                        continue
                    # Double Trouble: actively allow deploying a 2nd copy of a target/star carry on board!
                    allow_dt_dup = bool(
                        directives.double_trouble
                        and uk
                        and uk != "unknown"
                        and uk in (target_set | star_targets)
                        and board_copy_counts[uk] == 1
                    )
                    already_on_board = 1 if (allow_dt_dup or not (uk and uk != "unknown" and uk in board_keys)) else 0
                    is_known = 1 if (uk and uk != "unknown") else 0
                    c_score = self._unit_combat_score(u, board, target_set, llm_in_set, comp_traits)
                    if allow_dt_dup:
                        c_score += 18.0
                    bench_candidates.append(((already_on_board, is_known, c_score), int(b_str), u))
                bench_candidates.sort(key=lambda x: x[0], reverse=True)

                if len(board) < max_board and bench_candidates:
                    _, b_idx, best_u = bench_candidates[0]
                    uk = normalize_champ_key(best_u.get("key", ""))
                    dst_rc = champ_to_desired_hex.get(uk) if uk and uk != "unknown" else None
                    if dst_rc is None or dst_rc in occupied_rc:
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
                elif bench_candidates and board and not directives.lock_board_units:
                    # Unified Combat Power Swap: protect 3★, unknown & itemized units; block duplicate swap-ins unless bench_star > board_copy_star or Double Trouble; require +6.0 margin
                    best_swap: Optional[Tuple[float, int, Dict[str, Any], str, Dict[str, Any]]] = None
                    for _, b_idx, bench_u in bench_candidates:
                        bk = normalize_champ_key(bench_u.get("key", ""))
                        if not bk or bk == "unknown":
                            continue
                        b_star = max(1, int(bench_u.get("star", 1)))
                        is_dup_on_board = bk in board_max_star_by_key
                        dt_second_copy = bool(
                            directives.double_trouble
                            and bk in (target_set | star_targets)
                            and board_copy_counts[bk] == 1
                        )
                        if is_dup_on_board and b_star <= board_max_star_by_key[bk] and not dt_second_copy:
                            continue  # Never swap in duplicate unless strictly higher star (or Double Trouble 2nd copy)!

                        for rc_str, board_u in board.items():
                            uk = normalize_champ_key(board_u.get("key", ""))
                            u_star = max(1, int(board_u.get("star", 1)))
                            u_items = board_u.get("items") or []
                            if not uk or uk == "unknown" or u_star >= 3:
                                continue
                            # Protect itemized units: NEVER bench itemized unit for a 1★ unit (or itemized target unit)
                            if u_items and (b_star <= 1 or uk in target_set):
                                continue
                            # If bench unit is a higher-star duplicate of a board copy (not Double Trouble 2nd copy), only replace that lower-star copy!
                            if is_dup_on_board and not dt_second_copy and (uk != bk or u_star >= b_star):
                                continue
                            if dt_second_copy and uk == bk:
                                continue
                            board_without = {k: v for k, v in board.items() if k != rc_str}
                            cur_sc = self._unit_combat_score(board_u, board_without, target_set, llm_in_set, comp_traits)
                            new_sc = self._unit_combat_score(bench_u, board_without, target_set, llm_in_set, comp_traits)
                            if dt_second_copy:
                                new_sc += 18.0
                            gain = new_sc - cur_sc
                            if gain >= 6.0 and (best_swap is None or gain > best_swap[0]):
                                best_swap = (gain, b_idx, bench_u, rc_str, board_u)

                    if best_swap is not None:
                        gain, b_idx, bench_u, rc_str, board_u = best_swap
                        bk = normalize_champ_key(bench_u.get("key", ""))
                        uk = normalize_champ_key(board_u.get("key", ""))
                        r0, c0 = map(int, rc_str.split(","))
                        raw_actions.append(
                            AgentAction(
                                action_type=ActionType.DEPLOY_BENCH_TO_BOARD,
                                params={"bench_idx": b_idx, "row": r0, "col": c0, "champ_key": bk, "swap_out": uk},
                                priority=84,
                                label=f"Thay {self._champ_name(bk)} vào chỗ {self._champ_name(uk)}",
                                reason=f"Tăng sức mạnh đội hình (+{gain:.0f}đ)",
                            )
                        )

            # D4) Bench from Board (if LLM specifically requests `out`, bench has empty slot, and NOT locked by No Scout No Pivot)
            if llm_out_set and free_bench_slots and not directives.lock_board_units:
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

            # D5) Consumables: Champion Duplicators (C2: physical slot index!)
            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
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
                                "slot_idx": phys_slot,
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

            # D6) Consumables: Magnetic Remover & Reforger (C2: physical slot index + per-unit cooldown + TG 0-item rule!)
            emitted_remover = False
            emitted_reforger = False
            rem_cd = remover_cooldown_locs or set()
            for i_idx, it in enumerate(item_bench):
                phys_slot = int(it.get("slot", i_idx))
                ik = normalize_item_key(it.get("key", ""))
                if ik == "magneticremover" and not emitted_remover:
                    # Collect on-board target units with free item slots + item count + exact BIS & role
                    board_targets_open: List[Tuple[str, str, Set[str], int]] = []
                    for bu in board.values():
                        bk = normalize_champ_key(bu.get("key", ""))
                        b_nitems = len(bu.get("items") or [])
                        if bk and bk in target_set and b_nitems < 3:
                            ch_b = self.db.champions.get(bk)
                            b_role = ch_b.role if ch_b else ""
                            bis_for_b = {
                                normalize_item_key(x)
                                for x in ((target_comp.items or {}).get(bk) or [])
                                if normalize_item_key(x)
                            } if target_comp else set()
                            board_targets_open.append((bk, b_role, bis_for_b, b_nitems))

                    if board_targets_open:
                        remover_target: Optional[Tuple[str, Any, Dict[str, Any]]] = None
                        # Prefer stripping benched non-target holders first (zero risk of re-equip ping-pong)
                        for b_str, u in bench.items():
                            loc_b = int(b_str)
                            if ("bench", loc_b) in rem_cd:
                                continue
                            held = u.get("items") or []
                            uk = normalize_champ_key(u.get("key", ""))
                            if uk not in target_set and len(held) >= 1:
                                remover_target = ("bench", loc_b, u)
                                break
                        # On-board non-target holders: strip ONLY if an on-board target unit wants >=1 REAL held item
                        # (Thief's Gloves only stripped if a target unit has 0 items; never count TG temp bonus items!)
                        if remover_target is None:
                            for rc_str, u in board.items():
                                r0, c0 = map(int, rc_str.split(","))
                                if ("board", (r0, c0)) in rem_cd:
                                    continue
                                held_raw = u.get("items") or []
                                uk = normalize_champ_key(u.get("key", ""))
                                if uk in target_set or not held_raw:
                                    continue
                                held_norm = [normalize_item_key(x) for x in held_raw if normalize_item_key(x)]
                                tg_key = next((x for x in held_norm if x in ("thiefsgloves", "thiefsglovesradiant")), None)
                                real_held = [tg_key] if tg_key is not None else held_norm
                                wanted_by_target = False
                                for h_ik in real_held:
                                    if h_ik in BASE_COMPONENTS_VI:
                                        continue
                                    is_tg = h_ik in ("thiefsgloves", "thiefsglovesradiant")
                                    h_role = ITEM_ROLE_MAP.get(h_ik, "")
                                    for _bk, b_role, bis_for_b, b_nitems in board_targets_open:
                                        if is_tg and b_nitems > 0:
                                            continue
                                        if h_ik in bis_for_b or (h_role and (h_role == b_role or h_role == "flex")):
                                            wanted_by_target = True
                                            break
                                    if wanted_by_target:
                                        break
                                if wanted_by_target:
                                    remover_target = ("board", (r0, c0), u)
                                    break
                        if remover_target is not None:
                            r_zone, r_loc, u = remover_target
                            held = u.get("items") or []
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.USE_MAGNETIC_REMOVER,
                                    params={"slot_idx": phys_slot, "zone": r_zone, "loc": r_loc, "champ_key": u.get("key", "")},
                                    priority=79,
                                    label=f"Nam Châm gỡ {len(held)} đồ từ {self._champ_name(u.get('key', ''))}",
                                    reason="Chuyển trang bị sang Carry chính trong đội hình",
                                )
                            )
                            emitted_remover = True
                elif ik == "reforger" and not emitted_reforger:
                    bis_all: Set[str] = set()
                    if target_comp:
                        for lst in target_comp.items.values():
                            bis_all.update(normalize_item_key(x) for x in lst)
                    for rc_str, u in board.items():
                        r0, c0 = map(int, rc_str.split(","))
                        if ("board", (r0, c0)) in rem_cd:
                            continue
                        held = [normalize_item_key(x) for x in (u.get("items") or [])]
                        if held and bis_all and all(x not in bis_all and x not in BASE_COMPONENTS_VI for x in held):
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.USE_REFORGER,
                                    params={"slot_idx": phys_slot, "zone": "board", "loc": (r0, c0), "champ_key": u.get("key", "")},
                                    priority=68,
                                    label=f"Búa Rèn đổi đồ trên {self._champ_name(u.get('key', ''))}",
                                    reason="Trang bị hiện tại không khớp BIS đội hình",
                                )
                            )
                            emitted_reforger = True
                            break

            # D7) Craft BIS Pairs & Equip Completed Items (C2 physical slots + H5 loose-component collision guard)
            owned_board_champs = [u.get("key", "") for u in board.values()]
            craft_advice = self.item_planner.get_item_craft_advice(
                item_bench, target_comp, owned_board_champs, state.equipped_counts
            )
            for adv in craft_advice:
                if directives.pandora_items and adv.get("tag") == "GIỮ MÁU":
                    continue
                comps = adv.get("components") or []
                if len(comps) == 2:
                    c1, c2 = normalize_item_key(comps[0]), normalize_item_key(comps[1])
                    target_rc = self._find_best_unit_for_item(
                        board,
                        adv.get("champ_key", ""),
                        target_set,
                        allowed_loose={c1, c2},
                        forbid_unrelated_loose=True,
                        allow_fallback=(adv.get("tag") in ("GIỮ ĐỒ", "TẠM GIỮ", "LẮP ĐỒ") or stage_num >= 4 or directives.slam_all_items),
                        item_key=adv.get("item_key", ""),
                    )
                    if target_rc is None:
                        continue
                    target_u = board.get(f"{target_rc[0]},{target_rc[1]}") or {}
                    u_key = target_u.get("key", adv.get("champ_key", ""))
                    held_norm = [normalize_item_key(x) for x in (target_u.get("items") or []) if normalize_item_key(x)]
                    loose_held = [x for x in held_norm if x in BASE_COMPONENTS_VI]

                    # H5: If unit already holds c1 or c2, emit single EQUIP_ITEM for partner instead of dragging both!
                    if c1 in loose_held or c2 in loose_held:
                        partner = c2 if c1 in loose_held else c1
                        p_slot = next(
                            (int(it.get("slot", i)) for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == partner),
                            None,
                        )
                        if p_slot is not None:
                            raw_actions.append(
                                AgentAction(
                                    action_type=ActionType.EQUIP_ITEM,
                                    params={
                                        "slot_idx": p_slot,
                                        "zone": "board",
                                        "loc": target_rc,
                                        "item_key": partner,
                                        "item_name": ITEM_VI_NAMES.get(partner, partner),
                                        "champ_key": u_key,
                                    },
                                    priority=78 if adv.get("tag") == "GHÉP BIS" else 73,
                                    label=f"Hoàn thiện {adv['item_name']} → {self._champ_name(u_key)}",
                                    reason=f"Tướng đã cầm sẵn mảnh ghép — chỉ kéo ô #{p_slot + 1}",
                                )
                            )
                            break
                        continue

                    # H5: Skip unit holding an unrelated loose base component
                    if loose_held:
                        continue

                    idx1 = next((i for i, it in enumerate(item_bench) if normalize_item_key(it.get("key", "")) == c1), None)
                    idx2 = next(
                        (i for i, it in enumerate(item_bench) if i != idx1 and normalize_item_key(it.get("key", "")) == c2),
                        None,
                    )
                    if idx1 is not None and idx2 is not None:
                        s1 = int(item_bench[idx1].get("slot", idx1))
                        s2 = int(item_bench[idx2].get("slot", idx2))
                        if s1 != s2:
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
                    target_rc = self._find_best_unit_for_item(
                        board,
                        adv.get("champ_key", ""),
                        target_set,
                        allow_fallback=(adv.get("tag") in ("GIỮ ĐỒ", "TẠM GIỮ", "LẮP ĐỒ") or stage_num >= 4 or directives.slam_all_items),
                        item_key=adv.get("item_key", ""),
                    )
                    if target_rc is None:
                        continue
                    s_idx = next(
                        (
                            int(it.get("slot", i))
                            for i, it in enumerate(item_bench)
                            if normalize_item_key(it.get("key", "")) == adv["item_key"]
                        ),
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
                                priority=78 if adv.get("priority", 74) >= 90 else 74,
                                label=f"Lắp {adv['item_name']} → {self._champ_name(u_key)}",
                                reason=f"[{adv.get('tag', 'BIS')}] Lắp trang bị hoàn chỉnh ngay",
                            )
                        )
                        break

            # D8) MetaTFT Positioning Swap / Mirror Board (C5: anti ping-pong guard)
            if llm.get("mirror_side") and len(occupied_rc) >= 2:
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
                cd_pairs = swap_cooldown_pairs or set()
                for rc_str, u in board.items():
                    uk = u.get("key", "")
                    if not uk or uk == "unknown":
                        continue
                    cur_rc = tuple(map(int, rc_str.split(",")))
                    want_rc = champ_to_desired_hex.get(uk)
                    if want_rc is None or want_rc == cur_rc:
                        continue
                    if (cur_rc, want_rc) in cd_pairs or (want_rc, cur_rc) in cd_pairs:
                        continue
                    dst_u = board.get(f"{want_rc[0]},{want_rc[1]}")
                    if dst_u and dst_u.get("key", "") == uk:
                        cur_rank = (int(u.get("star", 1)), len(u.get("items") or []))
                        dst_rank = (int(dst_u.get("star", 1)), len(dst_u.get("items") or []))
                        if dst_rank >= cur_rank:
                            continue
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
        # E) BENCH ITEM-HOLDER TRANSFER / OVERFLOW / CLEAR MIND / INTEREST-BRACKET SELL [C5 / Track 4B]
        # ===================================================================
        emitted_sell_bench = False
        has_remover = any(normalize_item_key(it.get("key", "")) == "magneticremover" for it in item_bench)
        carry_needs_items = any(
            normalize_champ_key(u.get("key", "")) in target_set and len(u.get("items") or []) < 3
            for u in board.values()
        )
        if not has_remover and carry_needs_items and bench:
            for b_str, u in bench.items():
                uk = normalize_champ_key(u.get("key", ""))
                u_star = int(u.get("star", 1))
                u_items = u.get("items") or []
                if (
                    u_star == 1
                    and uk
                    and uk != "unknown"
                    and uk not in target_set
                    and len(u_items) >= 1
                    and len(item_bench) + len(u_items) <= 10
                ):
                    b_idx = int(b_str)
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.SELL_BENCH,
                            params={
                                "bench_idx": b_idx,
                                "champ_key": uk,
                                "cost": self._champ_cost(uk),
                                "star": 1,
                                "allow_item_holder": True,
                            },
                            priority=78,
                            label=f"Bán {self._champ_name(uk)} thu hồi {len(u_items)} đồ (Bench #{b_idx + 1})",
                            reason="Không có Nam Châm — bán tướng giữ đồ 1★ trên Bench để chuyển đồ cho Carry!",
                        )
                    )
                    emitted_sell_bench = True
                    break

        # Slow-Roll 3★ & Pandora's Bench protection: protect rightmost slots >= 9 - protect_right_bench_slots from junk-sell!
        protected_bench_min = (
            9 - int(directives.protect_right_bench_slots)
            if int(directives.protect_right_bench_slots or 0) > 0
            else 9
        )
        bench_overflow_limit = 9 if is_slow_roll else 8
        need_sell_bench = (
            directives.bench_mode == "clear"
            or len(bench) >= bench_overflow_limit
            or (bench_full_hint and len(bench) >= bench_overflow_limit)
            or bool(llm_sell_set)
        )
        # Never override target protection in Slow-Roll 3★ comps (never sell 3★ carry copies for space or eco!)
        can_override_target_protection = (not is_slow_roll) and (
            (len(bench) >= 9) or (bench_full_hint and len(bench) >= 8)
        )
        allow_sell_phase = (active_phase == "planning") or (len(bench) >= 9) or (directives.bench_mode == "clear")
        if not emitted_sell_bench and need_sell_bench and allow_sell_phase and bench:
            sell_cands: List[Tuple[Tuple[int, int, int, int], int, Dict[str, Any]]] = []
            for b_str, u in bench.items():
                b_idx_int = int(b_str)
                uk = normalize_champ_key(u.get("key", ""))
                star = int(u.get("star", 1))
                # Hard law: NEVER sell unidentified ('unknown'), 3★, or itemized bench units!
                if not uk or uk == "unknown" or star >= 3 or (u.get("items") or []):
                    continue
                # Pandora's Bench: protect rightmost bench slots from junk-sell unless Clear Mind demands empty bench
                if directives.bench_mode != "clear" and b_idx_int >= protected_bench_min:
                    continue
                is_star_carry = uk in star_targets
                is_target = 1 if (uk in target_set or is_star_carry) else 0
                # Never sell 2★ target carries or ANY Slow-Roll 3★ star_targets!
                if is_target and (star >= 2 or is_star_carry):
                    continue
                is_llm_sell = 0 if uk in llm_sell_set else 1
                if directives.bench_mode != "clear" and is_target and is_llm_sell == 1 and not can_override_target_protection:
                    continue
                c1_u, _ = self._copy_count(state_dict, uk)
                sell_cands.append(((is_llm_sell, is_target, 1 if c1_u >= 2 else 0, star), b_idx_int, u))
            if sell_cands:
                sell_cands.sort(key=lambda x: x[0])
                _, b_idx, su = sell_cands[0]
                su_key = su.get("key", "")
                reason = (
                    "Lõi Thông Thoáng (giữ hàng chờ trống nhận +3 XP)"
                    if directives.bench_mode == "clear"
                    else ("Dọn hàng chờ đầy" if (len(bench) >= 8 or bench_full_hint) else "Bán theo kế hoạch AI")
                )
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.SELL_BENCH,
                        params={
                            "bench_idx": b_idx,
                            "champ_key": su_key,
                            "cost": self._champ_cost(su_key),
                            "star": int(su.get("star", 1)),
                        },
                        priority=66 if directives.bench_mode == "clear" else 64,
                        label=f"Bán {self._champ_name(su_key)} (Bench #{b_idx + 1})",
                        reason=reason,
                    )
                )
                emitted_sell_bench = True

        # Track 4B: Pre-Combat Interest-Bracket Junk Selling
        cap = directives.interest_cap
        interest_gap = (10 - (gold % 10)) % 10
        if (
            not emitted_sell_bench
            and active_phase == "planning"
            and gold_known
            and cap > 0
            and gold < cap
            and len(board) >= max_board
            and 1 <= interest_gap <= 4
            and bench
        ):
            disposable: List[Tuple[int, int, str]] = []
            for b_str, u in bench.items():
                b_idx_int = int(b_str)
                if b_idx_int >= protected_bench_min:
                    continue
                uk = normalize_champ_key(u.get("key", ""))
                star = int(u.get("star", 1))
                if (
                    star != 1
                    or (u.get("items") or [])
                    or not uk
                    or uk == "unknown"
                    or uk in target_set
                    or uk in star_targets
                    or uk in llm_in_set
                    or (stage_num <= 3 and uk in early_interest_set)
                    or (is_slow_roll and uk in early_interest_set)
                ):
                    continue
                c1, c2 = self._copy_count(state_dict, uk)
                if c1 > 1 or c2 > 0:
                    continue  # Protect pairs / copies of 2★ units
                disposable.append((self._champ_cost(uk), b_idx_int, uk))
            if disposable and sum(c for c, _, _ in disposable) >= interest_gap:
                # Prefer exact-gap unit or cheapest disposable unit to cross the 10g bracket cleanly
                disposable.sort(key=lambda item: (0 if item[0] == interest_gap else 1, item[0]))
                u_cost, b_idx, su_key = disposable[0]
                next_bracket = (gold // 10 + 1) * 10
                raw_actions.append(
                    AgentAction(
                        action_type=ActionType.SELL_BENCH,
                        params={"bench_idx": b_idx, "champ_key": su_key, "cost": u_cost, "star": 1},
                        priority=65,
                        label=f"Bán {self._champ_name(su_key)} lấy mốc lãi {next_bracket}g",
                        reason=f"Thiếu {interest_gap}g để lên mốc lợi tức {next_bracket}g",
                    )
                )

        # ===================================================================
        # F) ECONOMY: BUY XP ('F') & ROLL SHOP ('D') [Track 4C & H3 gold_known Gate]
        # ===================================================================
        board_stabilized = is_board_stabilized(
            state_dict, target_comp, self.db, overall_win_chance=overall_win_chance
        )
        if gold_known:
            if not (max_xp == 0 and level >= 10):
                do_xp, xp_reason = LevelingPlanner.should_buy_xp(
                    stage,
                    level,
                    gold,
                    hp,
                    play_style,
                    directives,
                    cur_xp=cur_xp,
                    max_xp=max_xp,
                    board_stabilized=board_stabilized,
                    streak=int(state_dict.get("streak") or 0),
                )
                if not do_xp and (llm_action == "level" or llm_economy == "buy_xp") and gold >= directives.xp_cost and level < 10:
                    do_xp, xp_reason = True, "AI đề xuất lên cấp"
                if do_xp:
                    raw_actions.append(
                        AgentAction(
                            action_type=ActionType.BUY_XP,
                            params={"level": level, "gold": gold, "xp_cost": directives.xp_cost, "xp_bonus": directives.xp_bonus_per_buy},
                            priority=54,
                            label=f"Mua XP [F] → Lv{level + 1}",
                            reason=xp_reason,
                        )
                    )

            is_bench_full = (len(bench) >= 9) or (bench_full_hint and len(bench) >= 7)
            timer_too_low_to_roll = (active_phase == "planning" and round_timer_s is not None and round_timer_s <= 3)
            do_roll, roll_reason = (False, "Sắp hết giờ chuẩn bị (<=3s)") if timer_too_low_to_roll else RollPlanner.should_roll(
                stage,
                level,
                gold,
                hp,
                play_style,
                has_unbought_target,
                directives,
                bench_full=is_bench_full,
                board_stabilized=board_stabilized,
            )
            if (
                not do_roll
                and not has_unbought_target
                and not (board_stabilized and level < 9 and hp > 32)
                and (not is_bench_full or hp <= 25)
                and (llm_action == "roll" or llm_economy == "roll")
                and gold >= 2
            ):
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
        # G) COMBAT SCOUTING (C1: Only if not camera_away and >= 4s since last scout)
        # ===================================================================
        if (
            active_phase == "combat"
            and allow_scout_in_combat
            and not camera_away
            and (time.time() - float(last_scout_ts or 0.0)) >= 4.0
            and not raw_actions
        ):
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
            if act.action_type in (ActionType.PICK_AUGMENT, ActionType.REROLL_AUGMENT) and act.params.get("xy"):
                act.dst_xy = (int(act.params["xy"][0]), int(act.params["xy"][1]))
            seen_sigs.add(act.signature)
            valid.append(act)
            if len(valid) >= 8:
                break
        return valid
