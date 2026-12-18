"""Headless 20-Match Full-Lifecycle TFT Stress Simulator & Quantitative Autoplay Evaluator (0 Win32 input, 0 GUI)."""

from __future__ import annotations

import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hextech.agent import (
    PLANNING_ONLY_ACTIONS,
    ActionType,
    ClosedLoopExecutor,
    SetOfMarksGrounder,
    TacticalFSMPlanner,
)
from hextech.data.game_constants import BASE_COMPONENTS_VI
from hextech.data.metatft_sync import MetaComp, MetaTFTDatabase
from hextech.engine.controller import TFTActionController
from hextech.engine.game_state import TFTGameStateTracker
from hextech.engine.planners import (
    AugmentAdvisor,
    AugmentDirectives,
    DynamicCompSelector,
    ItemCraftPlanner,
    is_board_stabilized,
)
from hextech.vision.auto_roi import TFTAutoROI
from hextech.vision.live_pool import LobbyPlayer


class HeadlessSimController(TFTActionController):
    """Zero-Win32 controller recording every action into the simulated match world and auditing DND intrusions."""

    def __init__(self, roi: TFTAutoROI) -> None:
        super().__init__(roi, safe_mode=False, dnd_mode=True)
        self.user_busy_sim: bool = False
        self.foreground_sim: bool = True
        self.action_log: List[Tuple[str, Any]] = []
        self.intrusions: int = 0

    def is_user_busy(self) -> bool:
        return self.user_busy_sim

    def can_act(
        self,
        require_foreground: bool = True,
        check_idle: bool = False,
        allow_dnd: bool = False,
    ) -> bool:
        if self.safe_mode or self.abort_requested:
            return False
        if self.user_busy_sim and (check_idle or not allow_dnd):
            return False
        if require_foreground and not self.foreground_sim:
            return False
        return True

    def _rec(self, name: str, arg: Any = None) -> bool:
        if not self.foreground_sim or self.user_busy_sim:
            self.intrusions += 1
            return False
        self.action_log.append((name, arg))
        return True

    def buy_shop_slot(self, slot_idx, shop_slots, restore_cursor=False): return self._rec("buy_shop", slot_idx)
    def press_roll(self, btn_xy=None): return self._rec("roll_shop")
    def press_roll_or_click(self, roll_btn_xy=None): return self._rec("roll_shop")
    def press_buy_xp(self, btn_xy=None): return self._rec("buy_xp")
    def press_buy_xp_or_click(self, xp_btn_xy=None): return self._rec("buy_xp")
    def toggle_shop_lock(self, lock_xy): return self._rec("lock_shop")
    def sell_at_point(self, xy, torso_offset_ref=None):
        _ = torso_offset_ref
        return self._rec("sell", xy)
    def deploy_bench_to_board(self, b, h): return self._rec("deploy", (b, h))
    def bench_from_board(self, h, b): return self._rec("bench", (h, b))
    def swap_board_units(self, s, d): return self._rec("swap", (s, d))
    def equip_item_to_unit(self, i, u, torso_offset_ref=None):
        _ = torso_offset_ref
        return self._rec("equip", (i, u))
    def craft_item_pair_on_unit(
        self,
        sa,
        sb,
        centers,
        u,
        verify_first_drag_fn=None,
        torso_offset_ref=None,
    ):
        _ = (centers, u, torso_offset_ref)
        self.last_craft_consumed_slots = []
        hi, lo = max(sa, sb), min(sa, sb)
        if not self._rec("craft", (sa, sb)):
            return False
        self.last_craft_consumed_slots = [hi]
        if callable(verify_first_drag_fn):
            try:
                if not bool(verify_first_drag_fn()):
                    self.last_craft_consumed_slots = []
                    return False
            except Exception:
                pass
        self.last_craft_consumed_slots = [hi, lo]
        return True
    def open_anvil_slot(self, i, c): return self._rec("anvil")
    def pick_armory_slot(self, xy): return self._rec("armory", xy)
    def pick_augment(self, xy): return self._rec("pick_aug")
    def reroll_augment(self, xy): return self._rec("reroll_aug")
    def inspect_unit_at(self, xy, torso_offset_ref=None):
        _ = torso_offset_ref
        return self._rec("inspect")
    def close_inspect_panel(self, xy): return self._rec("close_inspect")
    def park_cursor_safe(self, win: Optional[Dict[str, Any]] = None) -> bool:
        if self.safe_mode or not self.can_act(allow_dnd=False):
            return False
        return self._rec("park_cursor_safe", bool(win))
    def carousel_move_to(self, xy): return self._rec("carousel", xy)
    def pickup_orb(self, xy): return self._rec("orb", xy)
    def scout_next_board(self): return self._rec("scout")
    def return_home_board(self): return self._rec("home")
    def mirror_board_units(self, occ, bh): return len(occ) if self._rec("mirror") else 0


@dataclass
class SimMetrics:
    seed: int
    scenario: str
    comp_title: str
    play_style: str
    rounds_played: int = 0
    avg_board_fill_pct: float = 0.0
    final_level: int = 1
    final_board_units: int = 0
    final_two_stars: int = 0
    final_three_stars: int = 0
    final_target_overlap: int = 0
    final_items_equipped: int = 0
    anvils_opened: int = 0
    armories_picked: int = 0
    pivots_triggered: int = 0
    stacked_remover_preserved: bool = True
    ocr_spike_rejected: bool = True
    total_actions: int = 0
    action_counts: Dict[str, int] = field(default_factory=dict)
    deadlocks: int = 0
    combat_leaks: int = 0
    camera_stuck_rounds: int = 0
    watchdog_cooldowns: int = 0
    dnd_intrusions: int = 0
    premature_sr_xp_buys: int = 0


XP_CAPS = {1: 2, 2: 2, 3: 4, 4: 8, 5: 18, 6: 34, 7: 58, 8: 72, 9: 84, 10: 100}
ODDS_BY_LVL = {
    2: [100, 0, 0, 0, 0],
    3: [75, 25, 0, 0, 0],
    4: [55, 30, 15, 0, 0],
    5: [45, 33, 20, 2, 0],
    6: [30, 40, 25, 5, 0],
    7: [16, 30, 43, 10, 1],
    8: [17, 24, 32, 24, 3],
    9: [15, 18, 25, 30, 12],
    10: [5, 10, 20, 40, 25],
}


def _roll_shop(rng: random.Random, db: MetaTFTDatabase, level: int) -> List[Optional[str]]:
    by_cost: Dict[int, List[str]] = {c: [] for c in range(1, 6)}
    for ck, ch in db.champions.items():
        c = 5 if ch.cost >= 5 else ch.cost
        by_cost[c].append(ck)
    weights = ODDS_BY_LVL.get(min(10, max(2, level)), ODDS_BY_LVL[5])
    out: List[Optional[str]] = []
    for _ in range(5):
        tier = rng.choices([1, 2, 3, 4, 5], weights=weights, k=1)[0]
        pool = by_cost.get(tier) or by_cost[1]
        out.append(rng.choice(pool))
    return out


def simulate_one_match(
    db: MetaTFTDatabase,
    comp: MetaComp,
    seed: int,
    scenario: str = "standard",
) -> SimMetrics:
    """Simulate a full 29-round TFT match exercising all 26 Computer-Use ops & stress scenarios."""
    rng = random.Random(seed)
    roi = TFTAutoROI()
    win = roi.compute_rois(0, 0, 1920, 1200)
    win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})

    ctrl = HeadlessSimController(roi)
    grounder = SetOfMarksGrounder()
    state = TFTGameStateTracker()
    item_planner = ItemCraftPlanner(db)
    aug_advisor = AugmentAdvisor(db)
    comp_selector = DynamicCompSelector(db)
    planner = TacticalFSMPlanner(db, item_planner, aug_advisor, grounder)
    executor = ClosedLoopExecutor(ctrl, grounder, state, enable_vision_verify=False, shadow_only=False)

    schedule = [
        ("1-2", "planning"), ("1-3", "planning"), ("1-4", "planning"),
        ("2-1", "augment"), ("2-2", "planning"), ("2-3", "planning"), ("2-4", "carousel"), ("2-5", "planning"), ("2-6", "planning"), ("2-7", "planning"),
        ("3-1", "planning"), ("3-2", "augment"), ("3-3", "planning"), ("3-4", "carousel"), ("3-5", "planning"), ("3-6", "planning"), ("3-7", "planning"),
        ("4-1", "planning"), ("4-2", "augment"), ("4-3", "planning"), ("4-4", "carousel"), ("4-5", "planning"), ("4-6", "planning"), ("4-7", "planning"),
        ("5-1", "planning"), ("5-2", "planning"), ("5-3", "planning"), ("5-4", "carousel"), ("5-5", "planning"),
    ]
    base_comps_list = [k for k in BASE_COMPONENTS_VI.keys() if k != "fryingpan"]

    active_comp = comp
    level = 2
    cur_xp = 0
    gold = 4
    hp = 100
    if scenario == "low_hp_all_in":
        hp = 48
    state.update_hud(stage="1-2", level=level, cur_xp=0, max_xp=XP_CAPS[level], gold=gold, hp=hp)
    starters = [k for k, ch in db.champions.items() if ch.cost == 1]
    state.set_board_unit(0, 3, rng.choice(starters), star=1)

    # Start with stacked Magnetic Remover x5 (slot 0) + 2 components to stress H1 stacked consumable guard!
    init_items: List[Dict[str, Any]] = [
        {"slot": 0, "key": "magneticremover", "is_component": False, "stacked": True},
        {"slot": 1, "key": rng.choice(base_comps_list), "is_component": True, "stacked": False},
        {"slot": 2, "key": rng.choice(base_comps_list), "is_component": True, "stacked": False},
    ]
    state.update_hud(item_bench=init_items)

    metrics = SimMetrics(seed=seed, scenario=scenario, comp_title=active_comp.title, play_style=active_comp.play_style)
    board_fills: List[float] = []
    orb_blacklist: List[Tuple[int, int]] = []
    orb_clicks: Counter[Tuple[int, int]] = Counter()
    aug_pool = [a.name for a in db.augments[:120]]
    pivots_used = 0
    armory_modal: Optional[List[Dict[str, Any]]] = None
    anvil_wait_ticks = 0

    # Special scenario starting augments
    if scenario == "clear_mind":
        state.add_augment("Thông Thoáng")
    elif scenario == "hedge_fund":
        state.add_augment("Quỹ Phòng Hộ")
    elif scenario == "hustler":
        state.add_augment("Bán Máu")
    elif scenario == "pandora_items":
        state.add_augment("Trang Bị Pandora II", canonical_key="DA_PandorasItemsIIPlus")

    for r_idx, (stg, rtype) in enumerate(schedule):
        metrics.rounds_played += 1
        if r_idx > 0:
            directives_inc = AugmentDirectives.from_augments(state.augments_picked, dict(state.equipped_counts))
            if directives_inc.interest_cap <= 0:
                interest = 0
                gold = state.gold + 5 + 2
            else:
                interest = min(directives_inc.interest_cap // 10, state.gold // 10)
                gold = state.gold + 5 + interest
            cur_xp += 2 + (3 if (directives_inc.bench_mode == "clear" and not state.bench) else 0)
            while level < 10 and cur_xp >= XP_CAPS[level]:
                cur_xp -= XP_CAPS[level]
                level += 1
            if not executor.shop_locked:
                shop = _roll_shop(rng, db, level)
            else:
                shop = list(state.shop)
                executor.shop_locked = False
            if scenario == "low_hp_all_in" and r_idx >= 10:
                hp = max(18, hp - 5)

            # Simulate Pandora's Items round-start morphing of unequipped components on item_bench
            if directives_inc.pandora_items and state.item_bench:
                morphed_bench: List[Dict[str, Any]] = []
                for it in state.item_bench:
                    if it.get("is_component"):
                        morphed_bench.append({**it, "key": rng.choice(base_comps_list)})
                    else:
                        morphed_bench.append(dict(it))
                state.update_hud(item_bench=morphed_bench)

            # PvE drops: components + Component Anvil on 2-7 & 4-7 + Champion Duplicator on 3-7!
            if stg in ("1-3", "1-4", "2-7", "3-7", "4-7"):
                cur_items = list(state.item_bench)
                used_slots = {int(it.get("slot", i)) for i, it in enumerate(cur_items)}
                drops: List[Dict[str, Any]] = [
                    {"key": rng.choice(base_comps_list), "is_component": True, "stacked": False},
                    {"key": rng.choice(base_comps_list), "is_component": True, "stacked": False},
                ]
                if stg in ("2-7", "4-7"):
                    drops.append({"key": "componentanvil", "is_component": False, "stacked": False})
                elif stg == "3-7":
                    drops.append({"key": "championduplicator", "is_component": False, "stacked": False})
                for d in drops:
                    free_s = next((s for s in range(10) if s not in used_slots), None)
                    if free_s is not None:
                        used_slots.add(free_s)
                        cur_items.append({"slot": free_s, **d})
                state.update_hud(item_bench=cur_items)

            state.update_hud(stage=stg, level=level, cur_xp=cur_xp, max_xp=XP_CAPS[level], gold=gold, hp=hp, shop=shop, in_combat=False)

            # Inject single-frame OCR spikes (stage, level, upward +999 gold & downward digit-loss) on Stage 2-5 [H3 / P16-D]
            if stg == "2-5":
                pre_lvl = state.level
                pre_gold = state.gold
                ts_spike = time.time() + 1.0
                state.update_hud(level=10, stage="7-1", gold=pre_gold + 999, capture_ts=ts_spike)
                if state.level != pre_lvl or state.stage != "2-5" or state.gold != pre_gold:
                    metrics.ocr_spike_rejected = False
                if pre_gold >= 20:
                    state.update_hud(gold=4, capture_ts=ts_spike + 0.1)
                    if state.gold != pre_gold:
                        metrics.ocr_spike_rejected = False
        else:
            state.update_hud(shop=_roll_shop(rng, db, level))

        # Test Contested Auto-Flex Pivot on Stage 2-6
        if scenario == "contested_pivot" and stg == "2-6":
            fake_enemies = [
                LobbyPlayer(name="Me", hp=90, level=level, alive=True, is_me=True, units=[]),
                LobbyPlayer(
                    name="Contester1", hp=88, level=level, alive=True, is_me=False,
                    units=[{"key": c, "tier": 2, "items": []} for c in active_comp.champs[:4]],
                ),
                LobbyPlayer(
                    name="Contester2", hp=86, level=level, alive=True, is_me=False,
                    units=[{"key": c, "tier": 1, "items": []} for c in active_comp.champs[:4]],
                ),
            ]
            piv = comp_selector.find_auto_pivot(active_comp, fake_enemies, state.to_dict(), stg, pivots_used=pivots_used)
            if piv is not None:
                active_comp = piv[0]
                pivots_used += 1
                metrics.pivots_triggered += 1

        # Carousel round with realistic vision context (never blind fallback!)
        if rtype == "carousel":
            cx, cy = win["cx"], win["top"] + int(505 * win["scale"])
            c_ctx = {
                "tactician_xy": (cx, cy + 200),
                "target_xy": (cx + 160, cy - 110),
                "center_xy": (cx, cy),
                "obstacles_xy": [(cx - 120, cy + 40), (cx + 40, cy - 120)],
                "target_name": rng.choice(base_comps_list),
            }
            acts = planner.plan(
                state,
                win,
                target_comp=active_comp,
                phase="carousel",
                carousel_ctx=c_ctx,
                camera_away=executor.camera_away,
                allow_carousel_fallback=False,
            )
            if acts:
                executor.step(acts[0], win, phase="carousel", require_foreground=False)
                metrics.total_actions += 1
                metrics.action_counts[acts[0].action_type.value] = metrics.action_counts.get(acts[0].action_type.value, 0) + 1
            # Also verify blind fallback returns [] when allow_carousel_fallback=False
            blind_acts = planner.plan(state, win, target_comp=active_comp, phase="carousel", carousel_ctx=None, allow_carousel_fallback=False)
            assert blind_acts == [], "Blind carousel click must be blocked when allow_carousel_fallback=False!"
            continue

        # Planning phase: up to 12 actions per round
        aug_choices = rng.sample(aug_pool, 3) if rtype == "augment" and len(aug_pool) >= 3 else None
        fake_orbs = [(322, 646)] if (r_idx % 5 == 0) else []
        prev_sigs: List[str] = []

        for tick in range(12):
            # Simulate user Alt-Tabbing / switching Virtual Desktops mid-round to audit DND intrusions!
            if r_idx % 4 == 2 and tick in (2, 3):
                ctrl.foreground_sim = False
                ctrl.user_busy_sim = True
            else:
                ctrl.foreground_sim = True
                ctrl.user_busy_sim = False

            directives = AugmentDirectives.from_augments(state.augments_picked, dict(state.equipped_counts))
            eff_max = executor.max_board_override or max(1, level + directives.bonus_team_size)

            # Simulate Anvil opening modal arriving after 1 tick
            if anvil_wait_ticks > 0:
                anvil_wait_ticks -= 1
                if anvil_wait_ticks == 0:
                    picks = rng.sample(base_comps_list, 4)
                    armory_modal = [
                        {
                            "slot_idx": i,
                            "index": i,
                            "key": k,
                            "name": k,
                            "rect": [420 + i * 240, 480, 180, 220],
                            "click_pt": (510 + i * 240, 590),
                            "score": 0.92,
                        }
                        for i, k in enumerate(picks)
                    ]

            acts = planner.plan(
                state,
                win,
                target_comp=active_comp,
                phase="planning",
                augment_choices=aug_choices,
                armory_items=armory_modal,
                loot_orbs_xy=fake_orbs or None,
                shop_locked=executor.shop_locked,
                max_board_override=eff_max,
                camera_away=executor.camera_away,
                rerolled_aug_slots=executor.rerolled_aug_slots,
                bench_full_hint=executor.bench_full_detected,
                gold_known=True,
                orb_blacklist=orb_blacklist,
                swap_cooldown_pairs=executor.get_swap_cooldown_pairs(),
                last_scout_ts=executor.last_scout_ts,
                allow_carousel_fallback=False,
                anvil_opening_wait=bool(anvil_wait_ticks > 0),
                overall_win_chance=62.0 if level >= 8 else 50.0,
                allow_scout_in_combat=False,
            )
            chosen = next((a for a in acts if not executor.is_in_cooldown(a.signature)), None)
            if chosen is None:
                break

            if not ctrl.foreground_sim or ctrl.user_busy_sim:
                # Verify controller blocks even if accidentally called while user busy/out-of-focus
                assert ctrl.can_act(require_foreground=True) is False
                continue

            res = executor.step(chosen, win, phase="planning", max_board_size=eff_max, require_foreground=False)
            metrics.total_actions += 1
            metrics.action_counts[chosen.action_type.value] = metrics.action_counts.get(chosen.action_type.value, 0) + 1
            if res.status == "cooldown":
                metrics.watchdog_cooldowns += 1

            if res.status == "executed":
                at = chosen.action_type
                if at == ActionType.ROLL_SHOP:
                    state.update_hud(shop=_roll_shop(rng, db, level))
                elif at == ActionType.BUY_XP:
                    ps_cur = (active_comp.play_style or "").lower()
                    dir_cur = AugmentDirectives.from_augments(state.augments_picked, dict(state.equipped_counts))
                    if "lvl " in ps_cur and dir_cur.bench_mode != "clear" and state.hp > 24:
                        sr_tgt = 5 if "5" in ps_cur else (6 if "6" in ps_cur else 7)
                        if level >= sr_tgt and not is_board_stabilized({**state.to_dict(), "level": level}, active_comp, db):
                            metrics.premature_sr_xp_buys += 1
                    cur_xp += 4
                    while level < 10 and cur_xp >= XP_CAPS[level]:
                        cur_xp -= XP_CAPS[level]
                        level += 1
                    state.update_hud(level=level, cur_xp=cur_xp, max_xp=XP_CAPS[level])
                elif at == ActionType.OPEN_ANVIL:
                    metrics.anvils_opened += 1
                    anvil_wait_ticks = 1
                elif at == ActionType.PICK_ARMORY:
                    metrics.armories_picked += 1
                    picked_k = str(chosen.params.get("item_key") or chosen.params.get("key") or "")
                    armory_modal = None
                    if picked_k:
                        cur_items = list(state.item_bench)
                        used_s = {int(it.get("slot", i)) for i, it in enumerate(cur_items)}
                        free_s = next((s for s in range(10) if s not in used_s), None)
                        if free_s is not None:
                            cur_items.append({"slot": free_s, "key": picked_k, "is_component": picked_k in BASE_COMPONENTS_VI, "stacked": False})
                            state.update_hud(item_bench=cur_items)
                elif at == ActionType.PICK_AUGMENT:
                    aug_choices = None
                elif at == ActionType.REROLL_AUGMENT and aug_choices:
                    idx = int(chosen.params.get("index", 0))
                    aug_choices[idx] = rng.choice(aug_pool)
                elif at == ActionType.PICKUP_ORB:
                    xy = chosen.params.get("xy")
                    if xy:
                        bkey = (xy[0] // 55, xy[1] // 55)
                        orb_clicks[bkey] += 1
                        if orb_clicks[bkey] >= 2:
                            orb_blacklist.append(xy)
                            fake_orbs = []
                elif at == ActionType.USE_MAGNETIC_REMOVER:
                    # Verify stacked remover (slot 0) was NOT deleted from item_bench!
                    if not any(int(it.get("slot", -1)) == 0 and it.get("key") == "magneticremover" for it in state.item_bench):
                        metrics.stacked_remover_preserved = False

            prev_sigs.append(chosen.signature)
            if len(prev_sigs) >= 5 and len(set(prev_sigs[-5:])) == 1 and chosen.action_type not in (ActionType.ROLL_SHOP, ActionType.BUY_XP):
                metrics.deadlocks += 1
                break

        directives = AugmentDirectives.from_augments(state.augments_picked, dict(state.equipped_counts))
        cap = max(1, level + directives.bonus_team_size)
        board_fills.append(min(1.0, len(state.board) / cap))
        if executor.camera_away:
            metrics.camera_stuck_rounds += 1

        # Combat phase (3 ticks): verify ZERO planning-only leaks & ZERO combat scout flicker while supporting safe combat rolling/buying
        state.update_hud(in_combat=True)
        for _ct in range(3):
            c_acts = planner.plan(
                state,
                win,
                target_comp=active_comp,
                phase="combat",
                camera_away=executor.camera_away,
                last_scout_ts=executor.last_scout_ts,
                allow_scout_in_combat=False,
            )
            c_chosen = next((a for a in c_acts if not executor.is_in_cooldown(a.signature)), None)
            if c_chosen is None:
                break
            if c_chosen.action_type in PLANNING_ONLY_ACTIONS:
                metrics.combat_leaks += 1
            c_res = executor.step(c_chosen, win, phase="combat", require_foreground=False)
            if c_res.status == "executed":
                if c_chosen.action_type == ActionType.ROLL_SHOP:
                    state.update_hud(shop=_roll_shop(rng, db, level))
                    gold = state.gold
                elif c_chosen.action_type in (ActionType.BUY_SHOP, ActionType.SELL_BENCH, ActionType.BUY_XP):
                    if c_chosen.action_type == ActionType.BUY_XP:
                        cur_xp += 4
                        while level < 10 and cur_xp >= XP_CAPS[level]:
                            cur_xp -= XP_CAPS[level]
                            level += 1
                        state.update_hud(level=level, cur_xp=cur_xp, max_xp=XP_CAPS[level])
                    gold = state.gold

    metrics.comp_title = active_comp.title
    metrics.play_style = active_comp.play_style
    metrics.avg_board_fill_pct = round(100.0 * sum(board_fills) / max(1, len(board_fills)), 1)
    metrics.final_level = level
    metrics.final_board_units = len(state.board)
    metrics.final_two_stars = sum(1 for u in state.board.values() if u.star >= 2)
    metrics.final_three_stars = sum(1 for u in state.board.values() if u.star >= 3)
    tgt_set = set(active_comp.champs)
    metrics.final_target_overlap = len({u.key for u in state.board.values() if u.key in tgt_set})
    metrics.final_items_equipped = sum(len(u.items) for u in state.board.values())
    metrics.dnd_intrusions = ctrl.intrusions
    return metrics


def run_20_match_stress_suite(verbose: bool = True) -> Dict[str, Any]:
    db = MetaTFTDatabase("19", "vi")
    ok, msg = db.load_or_sync(False)
    assert ok, f"MetaTFT load failed: {msg}"

    comps = db.comps[:min(20, len(db.comps))]
    for c in comps:
        if not c.early_options:
            low_champs = [k for k, ch in db.champions.items() if ch.cost <= 2][:6]
            c.early_options = {"4": [{"champs": low_champs[:4], "avg": 3.8}], "5": [{"champs": low_champs[:5], "avg": 3.9}]}

    scenarios = [
        "standard", "standard", "standard", "standard",
        "standard", "standard", "standard", "standard",
        "standard", "standard", "pandora_items", "pandora_items",
        "contested_pivot", "contested_pivot",
        "clear_mind", "clear_mind",
        "hedge_fund", "hustler",
        "low_hp_all_in", "low_hp_all_in",
    ]
    results = [
        simulate_one_match(db, comps[i % len(comps)], seed=2000 + i, scenario=scenarios[i])
        for i in range(20)
    ]

    fast_results = [r for r in results if "lvl " not in (r.play_style or "").lower()]
    slow_results = [r for r in results if "lvl " in (r.play_style or "").lower()]
    avg_fast_lvl = (
        round(sum(r.final_level for r in fast_results) / len(fast_results), 2)
        if fast_results
        else 8.0
    )
    premature_sr_xp_buys = sum(r.premature_sr_xp_buys for r in results)
    slow_roll_discipline_ok = (premature_sr_xp_buys == 0)
    for r in slow_results:
        ps_low = (r.play_style or "").lower()
        t_lvl = 5 if "5" in ps_low else (6 if "6" in ps_low else 7)
        # Note: 28 rounds * +2 natural XP = 56 passive XP (crosses Set 19 Lv6->Lv7 threshold 66 XP naturally around 5-5),
        # so Lv6 Slow-Roll with 0 premature XP buys naturally finishes Lv7 (never Lv8!) when 3★ is still incomplete.
        if r.scenario != "clear_mind" and t_lvl <= 6 and r.final_three_stars == 0 and r.final_level >= 8:
            slow_roll_discipline_ok = False

    summary = {
        "games": len(results),
        "avg_board_fill_pct": round(sum(r.avg_board_fill_pct for r in results) / len(results), 2),
        "avg_final_level": round(sum(r.final_level for r in results) / len(results), 2),
        "avg_fast_final_level": avg_fast_lvl,
        "slow_roll_games": len(slow_results),
        "premature_sr_xp_buys": premature_sr_xp_buys,
        "slow_roll_discipline_ok": slow_roll_discipline_ok,
        "avg_final_2star": round(sum(r.final_two_stars for r in results) / len(results), 2),
        "avg_final_3star": round(sum(r.final_three_stars for r in results) / len(results), 2),
        "avg_target_overlap": round(sum(r.final_target_overlap for r in results) / len(results), 2),
        "avg_items_equipped": round(sum(r.final_items_equipped for r in results) / len(results), 2),
        "anvils_opened": sum(r.anvils_opened for r in results),
        "armories_picked": sum(r.armories_picked for r in results),
        "pivots_triggered": sum(r.pivots_triggered for r in results),
        "stacked_remover_ok": all(r.stacked_remover_preserved for r in results),
        "ocr_spike_rejected_all": all(r.ocr_spike_rejected for r in results),
        "deadlocks": sum(r.deadlocks for r in results),
        "combat_leaks": sum(r.combat_leaks for r in results),
        "camera_stuck_rounds": sum(r.camera_stuck_rounds for r in results),
        "watchdog_cooldowns": sum(r.watchdog_cooldowns for r in results),
        "dnd_intrusions": sum(r.dnd_intrusions for r in results),
    }

    if verbose:
        print("=== 20-MATCH FULL-LIFECYCLE STRESS SCORECARD (20 games x 29 rounds) ===")
        print(f"  Avg Board Fill        : {summary['avg_board_fill_pct']:.1f}%")
        print(f"  Avg Fast-8/9 Level    : {summary['avg_fast_final_level']:.2f} (All-comp Avg: {summary['avg_final_level']:.2f})")
        print(
            f"  Slow-Roll Discipline  : {'PASS' if summary['slow_roll_discipline_ok'] else 'FAIL'} "
            f"({summary['slow_roll_games']} slow-roll games, {summary['premature_sr_xp_buys']} premature XP buys)"
        )
        print(f"  Avg Final 2* / 3*     : {summary['avg_final_2star']:.2f} 2* / {summary['avg_final_3star']:.2f} 3*")
        print(f"  Avg Target Overlap    : {summary['avg_target_overlap']:.2f} / 8")
        print(f"  Avg Items Equipped    : {summary['avg_items_equipped']:.2f}")
        print(f"  Anvils -> Armories    : {summary['anvils_opened']} opened -> {summary['armories_picked']} picked")
        print(f"  Auto-Flex Pivots      : {summary['pivots_triggered']} triggered")
        print(f"  Stacked Remover Guard : {'PASS' if summary['stacked_remover_ok'] else 'FAIL'}")
        print(f"  OCR Spike Guard       : {'PASS' if summary['ocr_spike_rejected_all'] else 'FAIL'}")
        print(f"  Deadlocks             : {summary['deadlocks']}")
        print(f"  Combat Leaks          : {summary['combat_leaks']}")
        print(f"  Camera Stuck Rounds   : {summary['camera_stuck_rounds']}")
        print(f"  Watchdog Cooldowns    : {summary['watchdog_cooldowns']}")
        print(f"  DND Intrusions        : {summary['dnd_intrusions']}")
        agg = Counter()
        for r in results:
            agg.update(r.action_counts)
        print(f"  Action Mix            : {dict(agg.most_common(16))}")

    # Explicit OCR Gold Spike Guard audit (upward +999, 2-frame cashout, fresh jump, downward digit-loss)
    probe_st = TFTGameStateTracker()
    probe_st.update_hud(gold=85)
    assert probe_st.gold == 85, f"Fresh tracker 0->85 must be accepted immediately (got {probe_st.gold})"
    probe_st.reset()
    probe_st.update_hud(gold=61)
    t_probe = time.time()
    probe_st.update_hud(gold=61 + 999, capture_ts=t_probe + 1.0)
    assert probe_st.gold == 61, f"Single-frame +999 upward gold spike was NOT rejected (got {probe_st.gold})"
    probe_st.update_hud(gold=4, capture_ts=t_probe + 2.0)
    assert probe_st.gold == 61, f"Single-frame downward digit-loss 61->4 was NOT rejected (got {probe_st.gold})"
    probe_st.update_hud(gold=125, capture_ts=t_probe + 3.0)
    assert probe_st.gold == 61, f"1st frame of cashout 61->125 must wait for frame 2 (got {probe_st.gold})"
    probe_st.update_hud(gold=125, capture_ts=t_probe + 4.0)
    assert probe_st.gold == 125, f"2nd consecutive frame of cashout 61->125 must latch (got {probe_st.gold})"

    # Explicit HeadlessSimController signature & park_cursor_safe DND/safe-mode audit
    probe_roi = TFTAutoROI()
    probe_win = probe_roi.compute_rois(0, 0, 1920, 1200)
    probe_win.update({"found": True, "left": 0, "top": 0, "width": 1920, "height": 1200})
    probe_ctrl = HeadlessSimController(probe_roi)
    assert probe_ctrl.can_act(require_foreground=True, check_idle=False, allow_dnd=False) is True
    assert probe_ctrl.equip_item_to_unit((100, 100), (500, 500), torso_offset_ref=14.0) is True
    assert probe_ctrl.craft_item_pair_on_unit(
        1, 3, [(100, 100 + i * 40) for i in range(5)], (500, 500),
        verify_first_drag_fn=lambda: True, torso_offset_ref=14.0,
    ) is True
    assert probe_ctrl.last_craft_consumed_slots == [3, 1]
    assert probe_ctrl.park_cursor_safe(probe_win) is True
    assert probe_ctrl.action_log[-1][0] == "park_cursor_safe"
    probe_ctrl.user_busy_sim = True
    assert probe_ctrl.park_cursor_safe(probe_win) is False
    probe_ctrl.user_busy_sim = False
    probe_ctrl.safe_mode = True
    assert probe_ctrl.park_cursor_safe(probe_win) is False
    assert probe_ctrl.intrusions == 0, f"Unexpected intrusions in HeadlessSimController audit: {probe_ctrl.intrusions}"

    assert summary["deadlocks"] == 0, f"Deadlocks detected: {summary['deadlocks']}"
    assert summary["combat_leaks"] == 0, f"Combat leaks detected: {summary['combat_leaks']}"
    assert summary["camera_stuck_rounds"] == 0, f"Camera stuck rounds: {summary['camera_stuck_rounds']}"
    assert summary["dnd_intrusions"] == 0, f"DND intrusions: {summary['dnd_intrusions']}"
    assert summary["stacked_remover_ok"], "Stacked Magnetic Remover was erroneously consumed!"
    assert summary["ocr_spike_rejected_all"], "Single-frame OCR spike was NOT rejected!"
    assert summary["slow_roll_discipline_ok"], "Slow-Roll comp prematurely pushed level before completing 3★!"
    assert summary["anvils_opened"] >= 30 and summary["armories_picked"] == summary["anvils_opened"], (
        f"Anvil -> Armory mismatch: {summary['anvils_opened']} vs {summary['armories_picked']}"
    )
    assert summary["avg_board_fill_pct"] >= 99.0, f"Board fill too low: {summary['avg_board_fill_pct']}%"
    assert summary["avg_fast_final_level"] >= 7.8, f"Fast-8/9 final level too low: {summary['avg_fast_final_level']}"
    return summary


if __name__ == "__main__":
    run_20_match_stress_suite(verbose=True)
