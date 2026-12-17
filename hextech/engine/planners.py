"""Tactical & Strategic Planners: Augments, Directives, Leveling, Items, Armory, Duplicator, Roll, Carousel, Scout7, Flex Comp, Artifacts, MetaTFT Positioning."""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..data.game_constants import (
    BASE_COMPONENTS_VI,
    CONSUMABLE_KEYS,
    CRAFT_RECIPES,
    ITEM_ROLE_MAP,
    ITEM_TO_RECIPE,
    ITEM_VI_NAMES,
    ORNN_ARTIFACTS,
    normalize_champ_key,
    normalize_item_key,
    strip_accents,
)
from ..data.metatft_sync import AugmentInfo, MetaComp, MetaTFTDatabase, assign_unique_board_slots


def parse_stage(stage_str: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$", str(stage_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def clean_ocr_vi(raw: str) -> str:
    """Normalize Vietnamese OCR text and fix common digit-for-letter errors ('3'->'a', '0'->'o', '1'->'i')."""
    s = (raw or "").strip()
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])3(?=[A-Za-zÀ-ỹ\s]|$)", "a", s)
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])0(?=[A-Za-zÀ-ỹ\s]|$)", "o", s)
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])1(?=[A-Za-zÀ-ỹ\s]|$)", "i", s)
    return strip_accents(s).lower()


def breaks_interest(gold: int, spend: int, cap: int = 50) -> bool:
    """Return True if spending `spend` gold drops below a 10g interest threshold (up to `cap`)."""
    if cap <= 0 or spend <= 0:
        return False
    cur_bracket = min(cap, max(0, int(gold))) // 10
    after_bracket = min(cap, max(0, int(gold) - int(spend))) // 10
    return after_bracket < cur_bracket


def is_board_stabilized(
    state_dict: Dict[str, Any],
    target_comp: Optional[MetaComp],
    db: MetaTFTDatabase,
    overall_win_chance: float = 50.0,
) -> bool:
    """Detect whether the current board has stabilized enough to stop rolling and push the next level."""
    if target_comp is None or not state_dict:
        return False
    board = state_dict.get("board") or {}
    bench = state_dict.get("bench") or {}
    if not board:
        return False

    level = max(1, int(state_dict.get("level") or 1))
    hp = int(state_dict.get("hp") or 100)
    ps = (target_comp.play_style or "Fast 8").lower()

    def _cost(ck: str) -> int:
        ch = db.champions.get(ck)
        return int(ch.cost) if ch else 1

    # Collect max star per unit across board (and bench for slow-roll 3★ check)
    board_units = list(board.values())
    board_max_star: Dict[str, int] = {}
    for u in board_units:
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            board_max_star[uk] = max(board_max_star.get(uk, 0), int(u.get("star", 1)))

    all_max_star = dict(board_max_star)
    for u in bench.values():
        uk = normalize_champ_key(u.get("key", ""))
        if uk and uk != "unknown":
            all_max_star[uk] = max(all_max_star.get(uk, 0), int(u.get("star", 1)))

    # Slow-roll comps (lvl 5 / 6 / 7): stabilized iff primary <=3g target carries reached 3★
    is_slow_roll = any(f"lvl {tl}" in ps or f"lv{tl}" in ps for tl in (5, 6, 7))
    if is_slow_roll:
        primary_carries: List[str] = [
            normalize_champ_key(c)
            for c in (target_comp.stars or [])
            if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
        ][:2]
        if not primary_carries:
            item_carries = [
                normalize_champ_key(k)
                for k in (target_comp.items or {}).keys()
                if normalize_champ_key(k) and _cost(normalize_champ_key(k)) <= 3
            ]
            primary_carries = item_carries[:2]
        if not primary_carries:
            low_champs = [
                normalize_champ_key(c)
                for c in (target_comp.champs or [])
                if normalize_champ_key(c) and _cost(normalize_champ_key(c)) <= 3
            ]
            low_champs.sort(key=_cost, reverse=True)
            primary_carries = low_champs[:2]
        if not primary_carries:
            return False
        return all(all_max_star.get(ck, 0) >= 3 for ck in primary_carries)

    # Fast 8 / Fast 9 / Standard comps: stabilized only at Lv8+
    if level < 8:
        return False

    item_carry_keys: List[str] = []
    for k in (target_comp.items or {}).keys():
        nk = normalize_champ_key(k)
        if nk and nk not in item_carry_keys:
            item_carry_keys.append(nk)
    item_carry_keys.sort(key=_cost, reverse=True)
    core_carries: List[str] = item_carry_keys[:2]
    if len(core_carries) < 2:
        cand_le4 = [
            normalize_champ_key(c)
            for c in (target_comp.champs or [])
            if normalize_champ_key(c) and normalize_champ_key(c) not in core_carries and _cost(normalize_champ_key(c)) <= 4
        ]
        cand_le4.sort(key=_cost, reverse=True)
        for ck in cand_le4:
            core_carries.append(ck)
            if len(core_carries) >= 2:
                break
    if not core_carries:
        all_c = [normalize_champ_key(c) for c in (target_comp.champs or []) if normalize_champ_key(c)]
        all_c.sort(key=_cost, reverse=True)
        core_carries = all_c[:2]

    carries_2star = sum(1 for ck in core_carries if board_max_star.get(ck, 0) >= 2)
    board_2star_ratio = sum(1 for u in board_units if int(u.get("star", 1)) >= 2) / float(max(1, len(board_units)))
    target_set = {normalize_champ_key(c) for c in (target_comp.champs or []) if c}
    on_board_targets = len(set(board_max_star.keys()) & target_set)
    target_cov = on_board_targets / float(max(1, min(len(target_set), level)))

    hp_ok = (hp >= 42) or (hp >= 30 and float(overall_win_chance) >= 56.0)
    power_ok = (
        (carries_2star >= 2 and board_2star_ratio >= 0.625)
        or (carries_2star >= 1 and board_2star_ratio >= 0.625 and target_cov >= 0.70)
    )
    return bool(hp_ok and power_ok)


# ---------------------------------------------------------------------------
# 1. Augment Directives (translates picked augments into active play rules)
# ---------------------------------------------------------------------------
@dataclass
class AugmentDirectives:
    interest_cap: int = 50
    bench_mode: str = "normal"  # 'normal' | 'clear' (Thông Thoáng) | 'cluttered' (Bừa Bộn)
    fast_level: bool = False
    free_roll_each_round: bool = False
    lower_roll_floor: bool = False
    pandora_items: bool = False
    lucky_gloves: bool = False
    bonus_team_size: int = 0

    @classmethod
    def from_augments(
        cls,
        picked: List[str],
        equipped_items: Optional[Any] = None,
    ) -> "AugmentDirectives":
        d = cls()
        joined = " | ".join(strip_accents(a).lower() for a in picked)
        if any(k in joined for k in ("quy phong ho", "hedge fund")):
            d.interest_cap = 100
        elif any(k in joined for k in ("tang von", "chien thuat dau tu", "rich get richer", "invested")):
            d.interest_cap = 70
        elif any(k in joined for k in ("song voi", "thich mo rong", "hustler", "going long")):
            d.interest_cap = 0

        if any(k in joined for k in ("thong thoang", "clear mind")):
            d.bench_mode = "clear"
        elif any(k in joined for k in ("bua bon", "cluttered mind")):
            d.bench_mode = "cluttered"

        if any(k in joined for k in ("thang cap", "kien nhan hoc tap", "level up", "patient study")):
            d.fast_level = True
        if any(k in joined for k in ("khu giao dich", "trade sector", "prismatic ticket", "ve kim cuong")):
            d.free_roll_each_round = True
        if any(k in joined for k in ("tin do mua sam", "ve kim cuong", "shopping spree", "golden ticket")):
            d.lower_roll_floor = True
        if any(k in joined for k in ("trang bi pandora", "pandora's items", "pandoras items")):
            d.pandora_items = True
        if any(k in joined for k in ("do ni dong giay", "lucky gloves", "bang trom")):
            d.lucky_gloves = True
        if any(k in joined for k in ("vuong mien hac hoa", "cursed crown")):
            d.bonus_team_size += 2
        # Narrow match so Tactician's Kitchen never triggers +1 team size
        if any(k in joined for k in ("tan binh", "new recruit")):
            d.bonus_team_size += 1
        if any(k in joined for k in ("tactician's crown", "tacticians crown", "vuong mien chien thuat")):
            d.bonus_team_size += 1

        # Count equipped Tactician's Crown / Cape / Shield (+1 team size each)
        tactician_keys = {"tacticianscrown", "tacticianscape", "tacticiansshield"}
        if isinstance(equipped_items, dict):
            for k, cnt in equipped_items.items():
                if normalize_item_key(str(k)) in tactician_keys:
                    d.bonus_team_size += max(0, int(cnt or 0))
        elif equipped_items:
            for item in equipped_items:
                if normalize_item_key(str(item)) in tactician_keys:
                    d.bonus_team_size += 1
        return d


# ---------------------------------------------------------------------------
# 2. Augment Advisor (matches & scores 373 Set 19 augments)
# ---------------------------------------------------------------------------
class AugmentAdvisor:
    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self._norm_index: List[Tuple[str, str, AugmentInfo]] = []
        self.rebuild_index()

    def rebuild_index(self) -> None:
        self._norm_index = [
            (strip_accents(a.name).lower(), strip_accents(a.en_name).lower(), a)
            for a in self.db.augments
        ]

    def match_augment(self, raw_ocr: str) -> Tuple[Optional[AugmentInfo], float]:
        q = clean_ocr_vi(raw_ocr)
        if not q or len(q) < 3 or not self._norm_index:
            return None, 0.0
        best_aug: Optional[AugmentInfo] = None
        best_score = 0.0
        for vi_n, en_n, aug in self._norm_index:
            s1 = difflib.SequenceMatcher(None, q, vi_n).ratio()
            s2 = difflib.SequenceMatcher(None, q, en_n).ratio()
            sc = max(s1, s2)
            if q in vi_n or q in en_n:
                sc = max(sc, 0.86)
            if sc > best_score:
                best_score = sc
                best_aug = aug
        return (best_aug, round(best_score, 3)) if best_score >= 0.48 else (None, 0.0)

    def score_choices(
        self,
        raw_titles: List[str],
        target_comp: Optional[MetaComp],
        stage: str = "2-1",
    ) -> Dict[str, Any]:
        comp_traits = set(strip_accents(t).lower() for t in (target_comp.traits if target_comp else []))
        play_style = (target_comp.play_style if target_comp else "Fast 8").lower()
        st = parse_stage(stage) or (2, 1)
        is_early = st[0] <= 2
        is_late = st[0] >= 4

        choices: List[Dict[str, Any]] = []
        for idx, raw in enumerate(raw_titles[:3]):
            aug, conf = self.match_augment(raw)
            score = 64.0
            reason = "Lõi đa dụng cân bằng"
            if aug is not None:
                aug_traits = {strip_accents(t).lower() for t in aug.traits}
                dl = strip_accents(f"{aug.name} {aug.en_name} {aug.desc}").lower()

                if aug_traits:
                    if aug_traits & comp_traits:
                        score += 26.0
                        reason = f"Đúng hệ bài ({', '.join(aug.traits)})"
                    else:
                        score -= 18.0
                        reason = "Khác tộc/hệ bài mục tiêu"
                elif any(k in dl for k in ("an ", "emblem", "vuong mien", "crest", "crown")):
                    score += 12.0
                    reason = "Lõi Ấn tộc/hệ"

                if any(k in dl for k in ("vang", "gold", "loi tuc", "interest", "xp", "kinh nghiem")):
                    if is_early:
                        score += 16.0 if ("fast" in play_style) else 10.0
                        reason = "Hợp lối chơi Fast 8/9" if "fast" in play_style else "Lõi kinh tế mạnh đầu trận"
                    elif is_late:
                        score -= 6.0

                if any(k in dl for k in ("doi lai", "reroll", "mien phi", "ticket")):
                    if "lvl" in play_style:
                        score += 18.0
                        reason = "Hợp lối chơi Slow Roll"
                    else:
                        score += 6.0
                        reason = "Roll tiết kiệm vàng"

                if any(k in dl for k in ("sat thuong", "giap", "khang phep", "hoi mau", "hut mau", "toc do danh", "la chan")):
                    score += 15.0 if is_late else 9.0
                    reason = "Lõi giao tranh cuối trận" if is_late else "Tăng sức mạnh giao tranh"

                if any(k in dl for k in ("trang bi", "manh", "tao tac", "anh sang", "pandora", "gang dao tac")):
                    score += 11.0
                    reason = "Bổ sung nhiều trang bị"

            score = max(25.0, min(99.0, round(score, 1)))
            if score >= 85:
                tier, badge = "S", "★ NÊN LẤY"
            elif score >= 72:
                tier, badge = "A", "✓ LẤY ĐƯỢC"
            elif score >= 60:
                tier, badge = "B", "△ TẠM ĐƯỢC"
            else:
                tier, badge = "C", "↻ NÊN ĐỔI LÕI NÀY"

            choices.append({
                "index": idx,
                "raw": raw,
                "name": aug.name if aug else raw,
                "en_name": aug.en_name if aug else raw,
                "score": score,
                "tier": tier,
                "badge": badge,
                "reason": reason,
                "confidence": conf,
            })

        best = max(choices, key=lambda c: c["score"]) if choices else None
        return {
            "best_idx": best["index"] if best else 0,
            "best_name": best["name"] if best else "",
            "best_reason": best["reason"] if best else "",
            "choices": choices,
        }


# ---------------------------------------------------------------------------
# 3. Leveling & Roll Planners
# ---------------------------------------------------------------------------
class LevelingPlanner:
    """Decides optimal XP purchase ('F') timing respecting play style, stage, HP, gold, XP progress, and AugmentDirectives."""

    @staticmethod
    def should_buy_xp(
        stage: str,
        level: int,
        gold: int,
        hp: int,
        play_style: str = "Fast 8",
        directives: Optional[AugmentDirectives] = None,
        cur_xp: int = 0,
        max_xp: int = 0,
        board_stabilized: bool = False,
        streak: int = 0,
    ) -> Tuple[bool, str]:
        d = directives or AugmentDirectives()
        if (max_xp == 0 and cur_xp == 0 and level >= 10) or level >= 10 or gold < 4:
            return False, ""
        s_num, r_num = parse_stage(stage) or (2, 1)
        ps = (play_style or "Fast 8").lower()
        cap = d.interest_cap

        # No-interest augments (Hustler / Going Long) -> pump XP aggressively until Lv8 or stabilized
        if cap == 0 and gold >= 4 and (level < 8 or board_stabilized):
            return True, f"Lõi không lợi tức ({gold}g) -> đẩy XP lên Lv{level + 1}"

        # Slow Roll comps: protect interest floor at target reroll level, push next level once stabilized or at Stage 5+
        for target_lvl in (5, 6, 7):
            if f"lvl {target_lvl}" in ps or f"lv{target_lvl}" in ps:
                if board_stabilized and level < 9 and gold >= cap + 4:
                    return True, f"Đội hình Lv{level} đã ổn định (2★ carry) → đẩy Cấp {level + 1}!"
                if level < target_lvl and gold >= cap + 4:
                    return True, f"Dư lãi ({gold}g) -> đẩy lên mốc Slow Roll Lv{target_lvl}"
                if s_num >= 5 and gold >= cap + 4:
                    return True, f"Cuối trận (Vòng {s_num}+) dư lãi ({gold}g) -> đẩy XP lên Lv{level + 1}"
                return False, ""

        # Pre-level 2-3 (4 XP away from Lv5, preserving interest; skip on >=3 loss streak to maximize 50g eco!)
        if (
            (s_num, r_num) == (2, 3)
            and level == 4
            and 0 < (max_xp - cur_xp) <= 4
            and gold >= 14
            and streak > -3
            and not breaks_interest(gold, 4, cap)
        ):
            return True, "Pre-level 2-3 đón shop Lv5"

        # Win-Streak Tempo Push (streak >= 3): aggressively push Lv5 at 2-5 or Lv6 at 3-1 to protect win streak gold!
        if streak >= 3 and hp >= 75:
            if (s_num, r_num) == (2, 5) and level < 5 and gold >= 12:
                return True, f"Chuỗi thắng +{streak} -> đẩy Cấp 5 giữ chuỗi!"
            if (s_num, r_num) == (3, 1) and level < 6 and gold >= 24:
                return True, f"Chuỗi thắng +{streak} -> đẩy sớm Cấp 6 (3-1) bảo vệ chuỗi!"

        # Zero-waste partial-XP guard: never break interest on partial XP that cannot reach the next level (unless low HP)
        if max_xp > 0 and (max_xp - cur_xp) > 4:
            gold_to_lvl = ((max_xp - cur_xp + 3) // 4) * 4
            if gold < gold_to_lvl and breaks_interest(gold, 4, cap) and hp > 40 and cap > 0:
                return False, ""

        # Stabilized board Lv8 (or lower) -> push next level cleanly with excess interest gold
        if board_stabilized and level < 9 and gold >= cap + 4:
            return True, f"Đội hình Lv{level} đã ổn định (2★ carry) → đẩy Cấp {level + 1}!"

        # Standard / Fast 8 / Fast 9 breakpoints
        if (s_num, r_num) >= (2, 1) and level < 4 and gold >= 8:
            return True, "Lộ trình chuẩn 2-1 -> lên Cấp 4"
        if (s_num, r_num) >= (2, 5) and level < 5 and gold >= 12:
            return True, "Lộ trình chuẩn 2-5 -> lên Cấp 5"
        if (s_num, r_num) >= (3, 2) and level < 6 and gold >= 24:
            return True, "Lộ trình chuẩn 3-2 -> lên Cấp 6"
        if (s_num, r_num) >= (4, 1) and level < 7 and gold >= 28:
            return True, "Lộ trình Fast 8 -> lên Cấp 7"
        if (s_num, r_num) >= (4, 2) and level < 8 and gold >= 32:
            return True, "Lộ trình Fast 8 (4-2) -> lên Cấp 8 xả bài"
        if cap > 0 and gold >= cap + (4 if not d.fast_level else 0) and level < (9 if "9" in ps else 8):
            return True, f"Dư lãi ({gold}g > {cap}g) -> mua XP lên Lv{level + 1}"
        if hp <= 30 and level == 7 and gold >= 24:
            return True, "Máu thấp -> đẩy Cấp 8 ổn định sân"
        return False, ""


class RollPlanner:
    """Decides when to roll ('D') or all-in roll-down respecting eco, stage, HP, stabilization, and AugmentDirectives."""

    @staticmethod
    def should_roll(
        stage: str,
        level: int,
        gold: int,
        hp: int,
        play_style: str = "Fast 8",
        has_unbought_target_in_shop: bool = False,
        directives: Optional[AugmentDirectives] = None,
        bench_full: bool = False,
        board_stabilized: bool = False,
    ) -> Tuple[bool, str]:
        if has_unbought_target_in_shop or gold < 2:
            return False, ""
        # Prevent wasteful rolling onto a full 9/9 bench unless emergency all-in
        if bench_full and hp > 25:
            return False, ""
        d = directives or AugmentDirectives()
        s_num, r_num = parse_stage(stage) or (2, 1)
        ps = (play_style or "Fast 8").lower()
        floor = 0 if d.interest_cap == 0 else max(20, d.interest_cap - (10 if d.lower_roll_floor else 0))

        # Stabilized board below Lv9 -> stop rolling so eco pushes Lv9!
        if board_stabilized and level < 9 and hp > 32:
            return False, ""

        # Emergency All-In
        if (s_num >= 4 and hp <= 30) or (s_num >= 3 and hp <= 15):
            if gold >= 4:
                return True, f"Xả vàng All-in cứu máu (HP {hp})"

        # Slow Roll comps
        for target_lvl in (5, 6, 7):
            if f"lvl {target_lvl}" in ps and level == target_lvl and gold >= floor + 2:
                return True, f"Slow Roll giữ lãi {floor}g ở Lv{target_lvl}"

        # Fast 8 Roll-Down
        if level == 8 and ((s_num, r_num) >= (4, 2) or hp <= 45) and gold >= 22:
            return True, "Fast 8 Roll-Down tìm Carry 4-5v 2★"
        if level >= 9:
            if board_stabilized and hp >= 45 and s_num < 6:
                if gold >= floor + 2:
                    return True, f"Roll dư lãi nâng Carry 5v ở Lv{level}"
                return False, ""
            if gold >= 20:
                return True, f"Roll nâng Carry 5v ở Lv{level}"
        if level >= 8 and gold >= floor + 2:
            return True, f"Roll giữ lãi ở Lv{level}"
        return False, ""


# ---------------------------------------------------------------------------
# 4. Item Craft, Armory, Carousel & Artifact Planners
# ---------------------------------------------------------------------------
class ItemCraftPlanner:
    """Recommends & plans BIS item crafting and tempo slamming (zero-duplicate equipped subtraction)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def get_item_craft_advice(
        self,
        item_bench: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        owned_board_champs: Optional[List[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Return structured item craft recommendations for the Liquid Glass top-left HUD."""
        equipped = Counter(equipped_counts or {})
        comp_items = target_comp.items if target_comp else {}
        owned_set = set(owned_board_champs or [])

        # Gather available components & completed items on bench
        bench_comps: List[str] = []
        bench_completed: List[str] = []
        for it in item_bench:
            k = normalize_item_key(it.get("key", ""))
            if not k or k in CONSUMABLE_KEYS:
                continue
            if k in BASE_COMPONENTS_VI:
                bench_comps.append(k)
            else:
                bench_completed.append(k)

        advice: List[Dict[str, Any]] = []
        used_comp_indices: set[int] = set()
        used_completed_indices: set[int] = set()

        # 1) Already completed BIS items on bench -> suggest equipping immediately
        for ci, ik in enumerate(bench_completed):
            for ck, bis_list in comp_items.items():
                if ik in [normalize_item_key(x) for x in bis_list]:
                    if equipped[ik] < 2:
                        equipped[ik] += 1
                        used_completed_indices.add(ci)
                        ch = self.db.champions.get(ck)
                        cname = ch.name if ch else ck.title()
                        tag = "BIS" if ck in owned_set else "TẠM GIỮ"
                        advice.append({
                            "champ_key": ck,
                            "champ_name": cname,
                            "item_key": ik,
                            "item_name": ITEM_VI_NAMES.get(ik, ik),
                            "components": [],
                            "tag": tag,
                            "priority": 100,
                        })
                        break

        # 2) Craftable BIS items from pairs of components on bench
        for ck, bis_list in comp_items.items():
            for raw_item in bis_list:
                ik = normalize_item_key(raw_item)
                if equipped[ik] >= 2:
                    continue
                recipe = ITEM_TO_RECIPE.get(ik)
                if not recipe:
                    continue
                c1, c2 = recipe
                idx1 = next((i for i, k in enumerate(bench_comps) if k == c1 and i not in used_comp_indices), None)
                if idx1 is None:
                    continue
                idx2 = next((i for i, k in enumerate(bench_comps) if k == c2 and i != idx1 and i not in used_comp_indices), None)
                if idx2 is None:
                    continue
                used_comp_indices.add(idx1)
                used_comp_indices.add(idx2)
                equipped[ik] += 1
                ch = self.db.champions.get(ck)
                cname = ch.name if ch else ck.title()
                advice.append({
                    "champ_key": ck,
                    "champ_name": cname,
                    "item_key": ik,
                    "item_name": ITEM_VI_NAMES.get(ik, ik),
                    "components": [c1, c2],
                    "tag": "GHÉP BIS" if ck in owned_set else "GIỮ ĐỒ",
                    "priority": 90,
                })

        # 2b) Unmapped completed items on bench (e.g. Carousel / Anvil / Orbs) -> equip on best role-matching board unit
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}
        skip_equip_keys = {"tacticianscrown", "tacticianscape", "tacticiansshield"}
        comp_champ_set = set(target_comp.champs) if target_comp else set()
        known_board = [ck for ck in (owned_board_champs or []) if ck and ck != "unknown"]
        for ci, ik in enumerate(bench_completed):
            if ci in used_completed_indices:
                continue
            if ik in skip_equip_keys or "anvil" in ik or "tomeoftraits" in ik:
                continue
            role = ITEM_ROLE_MAP.get(ik) or artifact_roles.get(ik) or "flex"
            best_ck = ""
            best_score = -1
            for ck in known_board:
                ch = self.db.champions.get(ck)
                u_role = ch.role if ch else "ad"
                cost = int(ch.cost) if ch else 1
                sc = cost * 3 + (20 if ck in comp_champ_set else 0)
                if role == "tank":
                    sc += 30 if u_role == "tank" else (15 if u_role == "bruiser" else 0)
                elif role == "ap":
                    sc += 30 if u_role == "ap" else 0
                elif role == "ad":
                    sc += 30 if u_role == "ad" else (15 if u_role == "bruiser" else 0)
                elif role == "bruiser":
                    sc += 30 if u_role == "bruiser" else (15 if u_role in ("tank", "ad") else 0)
                else:
                    sc += 10
                if sc > best_score:
                    best_score = sc
                    best_ck = ck
            if best_ck:
                ch = self.db.champions.get(best_ck)
                cname = ch.name if ch else best_ck.title()
            else:
                cname = {"tank": "Tank trên sân", "ap": "Carry Phép trên sân", "ad": "Carry STVL trên sân", "bruiser": "Đấu Sĩ trên sân"}.get(role, "Tướng trên sân")
            equipped[ik] += 1
            advice.append({
                "champ_key": best_ck,
                "champ_name": cname,
                "item_key": ik,
                "item_name": ITEM_VI_NAMES.get(ik, ik),
                "components": [],
                "tag": "LẮP ĐỒ",
                "priority": 74,
            })

        # 3) Role-based Tempo Slam fallback if >= 2 unused components remain
        rem_comps = [k for i, k in enumerate(bench_comps) if i not in used_comp_indices]
        used_rem: set[int] = set()
        if len(rem_comps) >= 2 and len(advice) < 3:
            for i in range(len(rem_comps)):
                if i in used_rem:
                    continue
                for j in range(i + 1, len(rem_comps)):
                    if j in used_rem:
                        continue
                    pair = tuple(sorted((rem_comps[i], rem_comps[j])))
                    rec = CRAFT_RECIPES.get(pair)
                    if not rec:
                        continue
                    ik, vi_name, role = rec
                    if equipped[ik] >= 2:
                        continue
                    used_rem.add(i)
                    used_rem.add(j)
                    equipped[ik] += 1
                    role_label = {"tank": "Tank trên sân", "ap": "Carry Phép tạm", "ad": "Carry STVL tạm"}.get(role, "Tướng giữ đồ")
                    advice.append({
                        "champ_key": "",
                        "champ_name": role_label,
                        "item_key": ik,
                        "item_name": vi_name,
                        "components": [pair[0], pair[1]],
                        "tag": "GIỮ MÁU",
                        "priority": 65,
                    })
                    break
                if len(advice) >= 3:
                    break

        advice.sort(key=lambda a: a["priority"], reverse=True)
        return advice[:4]

    def score_armory_choices(
        self,
        armory_items: List[Dict[str, Any]],
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Score 3-5 Armory options ('★ CHỌN MÓN NÀY' / '✓ DÙNG TỐT' / '✕ BỎ QUA'), preserving slot_idx/rect/click_pt."""
        equipped = Counter(equipped_counts or {})
        bis_counter: Counter[str] = Counter()
        needed_comps: Counter[str] = Counter()
        comp_trait_tokens: set[str] = set()
        comp_traits_lower: set[str] = set()
        top_carry_roles: set[str] = set()
        artifact_roles = {normalize_item_key(a["key"]): a["role"] for a in ORNN_ARTIFACTS}

        if target_comp:
            for items in target_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if equipped[ik] > 0:
                        continue
                    bis_counter[ik] += 1
                    rec = ITEM_TO_RECIPE.get(ik)
                    if rec:
                        needed_comps[rec[0]] += 1
                        needed_comps[rec[1]] += 1

            # Build normalized trait tokens (both VI display names & EN/API names) for Emblem matching
            for t in (target_comp.traits or []):
                tl = strip_accents(str(t)).lower().strip()
                if tl:
                    comp_traits_lower.add(tl)
                    tok = re.sub(r"[^a-z0-9]", "", tl)
                    if len(tok) >= 3:
                        comp_trait_tokens.add(tok)
            for api_t, disp_t in (getattr(self.db, "traits_map", None) or {}).items():
                if strip_accents(str(disp_t)).lower().strip() in comp_traits_lower:
                    api_clean = re.sub(r"^(?:da_|tft\d*_)", "", str(api_t).lower())
                    api_clean = re.sub(r"\d+$", "", api_clean)
                    api_tok = re.sub(r"[^a-z0-9]", "", strip_accents(api_clean).lower())
                    if len(api_tok) >= 3:
                        comp_trait_tokens.add(api_tok)

            # Determine top carry roles for Ornn Artifact matching
            carry_keys = [normalize_champ_key(k) for k in (target_comp.items or {}).keys() if k][:2]
            if not carry_keys:
                sorted_c = sorted(
                    [normalize_champ_key(c) for c in (target_comp.champs or []) if c],
                    key=lambda k: self.db.champions[k].cost if k in self.db.champions else 1,
                    reverse=True,
                )
                carry_keys = sorted_c[:2]
            for ck in carry_keys:
                ch = self.db.champions.get(ck)
                if ch and ch.role:
                    top_carry_roles.add(ch.role)

        def _matches_emblem_trait(ik: str, entry: Dict[str, Any]) -> bool:
            if not comp_trait_tokens and not comp_traits_lower:
                return False
            db_it = (getattr(self.db, "items_map", None) or {}).get(ik) or {}
            haystacks = [
                ik,
                re.sub(r"[^a-z0-9]", "", strip_accents(str(entry.get("name", ""))).lower()),
                re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("name", ""))).lower()),
                re.sub(r"[^a-z0-9]", "", strip_accents(str(db_it.get("en_name", ""))).lower()),
            ]
            for tok in comp_trait_tokens:
                if any(tok in h for h in haystacks if h):
                    return True
            raw_names = [
                strip_accents(str(entry.get("name", ""))).lower(),
                strip_accents(str(db_it.get("name", ""))).lower(),
                strip_accents(str(db_it.get("en_name", ""))).lower(),
            ]
            return any(t in rn for t in comp_traits_lower if len(t) >= 3 for rn in raw_names if rn)

        bench_set = set(bench_components)
        scored: List[Dict[str, Any]] = []
        for idx, entry in enumerate(armory_items):
            ik = normalize_item_key(entry.get("key", ""))
            score = 50.0
            reason = "Đồ phụ ít khớp bài"
            if ik in bis_counter:
                score = 94.0
                reason = "Chuẩn BIS đội hình"
            elif "emblem" in ik and target_comp is not None and _matches_emblem_trait(ik, entry):
                score = 93.0
                reason = "Ấn tộc/hệ chuẩn đội hình!"
            elif ik in artifact_roles and target_comp is not None and artifact_roles[ik] in top_carry_roles:
                score = 88.0
                reason = f"Tạo Tác Ornn hợp Carry ({artifact_roles[ik].upper()})"
            elif ik in BASE_COMPONENTS_VI:
                # Check if crafts an immediate BIS with a bench component
                immediate = False
                for bc in bench_set:
                    pair = tuple(sorted((ik, bc)))
                    rec = CRAFT_RECIPES.get(pair)
                    if rec and rec[0] in bis_counter:
                        immediate = True
                        score = 92.0
                        reason = f"Ghép ngay {rec[1]}"
                        break
                if not immediate and needed_comps[ik] > 0:
                    score = 72.0 + min(15.0, needed_comps[ik] * 5.0)
                    reason = "Mảnh BIS còn thiếu"
            elif equipped[ik] > 0:
                score = 32.0
                reason = f"Đã có trên sân (x{equipped[ik]})"
            elif ik in artifact_roles:
                score = 70.0
                reason = "Tạo Tác Ornn đa dụng mạnh"
            elif ik in ITEM_ROLE_MAP:
                score = 68.0
                reason = "Đồ hoàn chỉnh đa dụng mạnh"

            badge = "★ CHỌN MÓN NÀY" if score >= 85 else ("✓ DÙNG TỐT" if score >= 65 else "✕ BỎ QUA")
            out_entry: Dict[str, Any] = {
                **entry,
                "slot_idx": int(entry.get("slot_idx", entry.get("index", idx))),
                "score": round(score, 1),
                "badge": badge,
                "reason": reason,
            }
            if "rect" in entry:
                out_entry["rect"] = entry["rect"]
            if "click_pt" in entry:
                out_entry["click_pt"] = entry["click_pt"]
            scored.append(out_entry)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def rank_carousel_priorities(
        self,
        target_comp: Optional[MetaComp],
        bench_components: List[str],
        equipped_counts: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank TOP 4 base components to prioritize on Carousel."""
        equipped = Counter(equipped_counts or {})
        bis_items: List[str] = []
        if target_comp:
            for items in target_comp.items.values():
                for raw_it in items:
                    ik = normalize_item_key(raw_it)
                    if equipped[ik] == 0:
                        bis_items.append(ik)

        bench_set = set(bench_components)
        flex_weights = {
            "bfsword": 12, "recurvebow": 13, "needlesslylargerod": 11,
            "tearofthegoddess": 10, "giantsbelt": 10, "chainvest": 9,
            "negatroncloak": 8, "sparringgloves": 11, "spatula": 14,
        }
        rows: List[Dict[str, Any]] = []
        for ck, vi_name in BASE_COMPONENTS_VI.items():
            if ck == "fryingpan":
                continue
            score = float(flex_weights.get(ck, 6))
            tag = "ĐA DỤNG"
            reason = "Mảnh mở đầu đa dụng"
            # Immediate BIS craft check
            for bc in bench_set:
                pair = tuple(sorted((ck, bc)))
                rec = CRAFT_RECIPES.get(pair)
                if rec and rec[0] in bis_items:
                    score += 95.0
                    tag = "GHÉP NGAY"
                    reason = f"Ghép ngay thành {rec[1]}"
                    break
            # Count occurrences across missing BIS recipes
            hits = sum(1 for bi in bis_items if ck in (ITEM_TO_RECIPE.get(bi) or ()))
            if hits > 0:
                score += hits * 42.0
                if tag != "GHÉP NGAY":
                    tag = "ƯU TIÊN"
                    reason = f"Dùng trong {hits} món BIS còn thiếu"
            rows.append({
                "key": ck,
                "name": vi_name,
                "score": round(score, 1),
                "tag": tag,
                "reason": reason,
            })

        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:4]


class ArtifactAdvisor:
    """Recommends optimal Ornn Artifacts for the active team composition."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def recommend(self, target_champs: List[str]) -> List[Dict[str, Any]]:
        if not target_champs:
            return []
        role_champs: Dict[str, List[str]] = {"ad": [], "ap": [], "bruiser": [], "tank": []}
        # Sort carries by cost descending so 4-5 cost carries appear first
        sorted_keys = sorted(
            target_champs,
            key=lambda k: self.db.champions[k].cost if k in self.db.champions else 1,
            reverse=True,
        )
        for ck in sorted_keys:
            ch = self.db.champions.get(ck)
            if not ch:
                continue
            role_champs.setdefault(ch.role, []).append(ch.name)

        results: List[Dict[str, Any]] = []
        for art in ORNN_ARTIFACTS:
            holders = role_champs.get(art["role"], [])
            if not holders:
                continue
            results.append({
                "key": art["key"],
                "name": art["name"],
                "role": art["role"].upper(),
                "desc": art["desc"],
                "holders": holders[:3],
                "score": len(holders) * 10 + (15 if art["role"] in ("ad", "ap") else 8),
            })
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:8]


# ---------------------------------------------------------------------------
# 5. Scout 7 Houses & Dynamic Comp Selector + MetaTFT Positioning Counter
# ---------------------------------------------------------------------------
class Scout7Analyzer:
    """Analyzes lobby contested traits, open S-Tier comps, and enemy carry side counter."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def analyze_from_live_pool(
        self,
        live_players: List[Any],
        target_comp: Optional[MetaComp],
        enemy_carry_side: str = "center",
    ) -> Dict[str, Any]:
        alive_enemies = [p for p in live_players if getattr(p, "alive", False) and not getattr(p, "is_me", False)]
        trait_counts: Counter[str] = Counter()
        contested_count = 0
        target_set = set(target_comp.champs if target_comp else [])

        for p in alive_enemies:
            p_champs = [u["key"] for u in getattr(p, "units", [])]
            if target_set and len(set(p_champs) & target_set) >= 2:
                contested_count += 1
            p_traits: Counter[str] = Counter()
            for ck in set(p_champs):
                ch = self.db.champions.get(ck)
                if ch:
                    for t in ch.traits:
                        p_traits[t] += 1
            for t, cnt in p_traits.items():
                if cnt >= 2:
                    trait_counts[t] += 1

        # Find open S-Tier comps (avg <= 4.25, count >= 15000, not Heartsteel, 0 contesters)
        open_s_tier: List[MetaComp] = []
        for comp in self.db.comps:
            if comp.avg_num > 4.25 or (comp.count > 0 and comp.count < 15000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            comp_contesters = sum(
                1 for p in alive_enemies
                if len({u["key"] for u in getattr(p, "units", [])} & set(comp.champs)) >= 2
            )
            if comp_contesters == 0:
                open_s_tier.append(comp)
            if len(open_s_tier) >= 3:
                break

        if enemy_carry_side == "left":
            side_advice = "Địch dồn cánh TRÁI (đáp góc PHẢI sân bạn) → an toàn ở cánh TRÁI"
        elif enemy_carry_side == "right":
            side_advice = "Địch dồn cánh PHẢI (đáp góc TRÁI sân bạn) → an toàn ở cánh PHẢI"
        else:
            side_advice = "Lobby xếp rải đều 2 cánh — giữ nguyên đội hình"

        return {
            "contested_count": contested_count,
            "trait_counts": dict(trait_counts.most_common(6)),
            "open_s_tier": open_s_tier,
            "enemy_side": enemy_carry_side,
            "side_advice": side_advice,
        }


class DynamicCompSelector:
    """Suggests TOP 3 S-Tier comps matching current items/augments/units/contesters (1-click Overlay switch & Auto Flex)."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db

    def _count_live_contesters(self, comp: MetaComp, live_players: Optional[List[Any]]) -> int:
        if not live_players:
            return 0
        comp_set = set(comp.champs)
        if not comp_set:
            return 0
        cnt = 0
        for p in live_players:
            if not getattr(p, "alive", False) or getattr(p, "is_me", False):
                continue
            p_keys = {
                normalize_champ_key(u.get("key", ""))
                for u in (getattr(p, "units", None) or [])
                if isinstance(u, dict) and u.get("key")
            }
            if len(p_keys & comp_set) >= 2:
                cnt += 1
        return cnt

    def _score_comp(
        self,
        comp: MetaComp,
        bench_components: List[str],
        owned_champs: List[str],
        contested_titles: Optional[set[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        picked_augments: Optional[List[str]] = None,
        live_players: Optional[List[Any]] = None,
    ) -> Tuple[float, str, int]:
        owned_set = {normalize_champ_key(c) for c in owned_champs if c}
        norm_bench = [normalize_item_key(c) for c in bench_components if normalize_item_key(c)]
        bench_set = set(norm_bench)
        contested = contested_titles or set()

        score = (4.50 - comp.avg_num) * 40.0
        contesters = self._count_live_contesters(comp, live_players)
        if contesters > 0:
            score -= contesters * 30.0
        elif comp.title in contested:
            score -= 22.0

        overlap_units = len(owned_set & set(comp.champs))
        score += overlap_units * 14.0

        # Equipped BIS hits (+28) + Craftable BIS (+16) + Partial component match (+7)
        eq_rem: Counter[str] = Counter(
            {normalize_item_key(k): max(0, int(v)) for k, v in (equipped_counts or {}).items() if v}
        )
        comp_bis: List[str] = []
        for items in comp.items.values():
            for raw_it in items:
                ik = normalize_item_key(raw_it)
                if ik:
                    comp_bis.append(ik)

        equipped_bis_hits = 0
        remaining_bis: List[str] = []
        for ik in comp_bis:
            if eq_rem[ik] > 0:
                equipped_bis_hits += 1
                eq_rem[ik] -= 1
            else:
                remaining_bis.append(ik)
        score += equipped_bis_hits * 28.0

        bench_rem: Counter[str] = Counter(norm_bench)
        craftable_bis_hits = 0
        partial_hits = 0
        for ik in remaining_bis:
            rec = ITEM_TO_RECIPE.get(ik)
            if not rec:
                continue
            c1, c2 = rec
            can_craft = (c1 == c2 and bench_rem[c1] >= 2) or (c1 != c2 and bench_rem[c1] >= 1 and bench_rem[c2] >= 1)
            if can_craft:
                craftable_bis_hits += 1
                bench_rem[c1] -= 1
                bench_rem[c2] -= 1
            elif c1 in bench_set or c2 in bench_set:
                partial_hits += 1
        score += craftable_bis_hits * 16.0 + partial_hits * 7.0

        # Augment trait synergy (+24 per matching augment)
        aug_synergy_hits = 0
        if picked_augments and comp.traits:
            comp_traits_norm = {strip_accents(t).lower().strip() for t in comp.traits if t}
            comp_trait_api_tokens: set[str] = set()
            for t_norm in comp_traits_norm:
                tok = re.sub(r"[^a-z0-9]", "", t_norm)
                if len(tok) >= 3:
                    comp_trait_api_tokens.add(tok)
            for api_t, disp_t in (getattr(self.db, "traits_map", None) or {}).items():
                if strip_accents(str(disp_t)).lower().strip() in comp_traits_norm:
                    api_c = re.sub(r"^(?:da_|tft\d*_)", "", str(api_t).lower())
                    api_c = re.sub(r"\d+$", "", api_c)
                    api_tok = re.sub(r"[^a-z0-9]", "", strip_accents(api_c).lower())
                    if len(api_tok) >= 3:
                        comp_trait_api_tokens.add(api_tok)

            for raw_aug in picked_augments:
                pa_l = strip_accents(str(raw_aug or "")).lower().strip()
                if not pa_l:
                    continue
                pa_tok = re.sub(r"[^a-z0-9]", "", pa_l)
                matched_aug_trait = False
                for aug_info in (getattr(self.db, "augments", None) or []):
                    if (
                        pa_l == strip_accents(aug_info.name).lower().strip()
                        or pa_l == strip_accents(aug_info.en_name).lower().strip()
                        or pa_l == strip_accents(aug_info.api_name).lower().strip()
                    ):
                        aug_tr = {strip_accents(t).lower().strip() for t in (aug_info.traits or []) if t}
                        if aug_tr & comp_traits_norm:
                            matched_aug_trait = True
                        break
                if not matched_aug_trait:
                    matched_aug_trait = any(tok in pa_tok for tok in comp_trait_api_tokens)
                if matched_aug_trait:
                    aug_synergy_hits += 1
        score += aug_synergy_hits * 24.0

        parts = [f"Hạng TB {comp.avg_place}"]
        if equipped_bis_hits:
            parts.append(f"{equipped_bis_hits} BIS")
        if craftable_bis_hits:
            parts.append(f"Ghép {craftable_bis_hits} BIS")
        elif partial_hits:
            parts.append(f"Khớp {partial_hits} mảnh")
        if aug_synergy_hits:
            parts.append(f"Hợp {aug_synergy_hits} Lõi")
        if contesters:
            parts.append(f"Tranh {contesters} nhà")
        return round(score, 1), " • ".join(parts), contesters

    def suggest_top_s_tier(
        self,
        bench_components: List[str],
        owned_champs: List[str],
        contested_titles: Optional[set[str]] = None,
        equipped_counts: Optional[Dict[str, int]] = None,
        picked_augments: Optional[List[str]] = None,
        live_players: Optional[List[Any]] = None,
    ) -> List[Tuple[MetaComp, float, str]]:
        scored: List[Tuple[MetaComp, float, str]] = []
        for comp in self.db.comps:
            if comp.avg_num > 4.28 or (comp.count > 0 and comp.count < 12000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            sc, reason, _cnt = self._score_comp(
                comp,
                bench_components=bench_components,
                owned_champs=owned_champs,
                contested_titles=contested_titles,
                equipped_counts=equipped_counts,
                picked_augments=picked_augments,
                live_players=live_players,
            )
            scored.append((comp, sc, reason))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:3]

    def find_auto_pivot(
        self,
        current_comp: Optional[MetaComp],
        live_players: List[Any],
        state_dict: Dict[str, Any],
        stage: str,
        pivots_used: int = 0,
    ) -> Optional[Tuple[MetaComp, str]]:
        """Recommend an automatic pivot to an uncontested S-Tier comp when heavily contested early-mid game."""
        if current_comp is None or int(pivots_used) >= 2:
            return None
        st = parse_stage(stage) or (2, 1)
        if st > (3, 5):
            return None

        current_contesters = self._count_live_contesters(current_comp, live_players)
        if current_contesters < 2:
            return None

        # Commitment check: never pivot if >= 2 equipped BIS match current_comp OR own a 2★ 4-cost carry of current_comp
        board_vals = list((state_dict.get("board") or {}).values())
        bench_vals = list((state_dict.get("bench") or {}).values())
        all_units = board_vals + bench_vals
        cur_comp_set = set(current_comp.champs)
        equipped_counts: Counter[str] = Counter()
        owned_champs: List[str] = []

        for u in all_units:
            uk = normalize_champ_key(u.get("key", ""))
            if uk and uk != "unknown":
                owned_champs.append(uk)
                star = int(u.get("star", 1))
                ch = self.db.champions.get(uk)
                cost = int(ch.cost) if ch else 1
                if uk in cur_comp_set and star >= 2 and cost >= 4:
                    return None  # Committed to 2★ 4-cost carry!
            for raw_it in (u.get("items") or []):
                ik = normalize_item_key(raw_it)
                if ik:
                    equipped_counts[ik] += 1

        cur_bis_rem = Counter(equipped_counts)
        cur_equipped_bis = 0
        for items in current_comp.items.values():
            for raw_it in items:
                ik = normalize_item_key(raw_it)
                if ik and cur_bis_rem[ik] > 0:
                    cur_equipped_bis += 1
                    cur_bis_rem[ik] -= 1
        if cur_equipped_bis >= 2:
            return None  # Already committed with >=2 BIS items!

        bench_comps = [
            normalize_item_key(it.get("key", ""))
            for it in (state_dict.get("item_bench") or [])
            if normalize_item_key(it.get("key", "")) in BASE_COMPONENTS_VI
        ]
        picked_augs = list(state_dict.get("augments") or [])

        cur_score, _, _ = self._score_comp(
            current_comp,
            bench_components=bench_comps,
            owned_champs=owned_champs,
            equipped_counts=dict(equipped_counts),
            picked_augments=picked_augs,
            live_players=live_players,
        )

        best_cand: Optional[MetaComp] = None
        best_score = cur_score + 18.0 - 1e-9
        best_reason = ""
        for comp in self.db.comps:
            if comp.title == current_comp.title:
                continue
            if comp.avg_num > 4.28 or (comp.count > 0 and comp.count < 12000):
                continue
            if "heartsteel" in comp.title.lower():
                continue
            sc, rsn, cnt = self._score_comp(
                comp,
                bench_components=bench_comps,
                owned_champs=owned_champs,
                equipped_counts=dict(equipped_counts),
                picked_augments=picked_augs,
                live_players=live_players,
            )
            if cnt == 0 and sc >= best_score:
                best_score = sc
                best_cand = comp
                best_reason = rsn

        if best_cand is not None:
            delta = best_score - cur_score
            return (
                best_cand,
                f"Tránh tranh bài ({current_contesters} nhà tranh {current_comp.title}) → xoay sang {best_cand.title} (+{delta:.0f}đ • {best_reason})",
            )
        return None


def build_counter_positioning(
    comp: MetaComp,
    db: MetaTFTDatabase,
    mirror_side: bool = False,
    enemy_side: str = "center",
    anti_aoe_spread: bool = True,
) -> Dict[Tuple[int, int], str]:
    """Build MetaTFT tactical board map {(row, col): champ_key} with mirror flip & anti-AoE spread."""
    if comp.positioning:
        board = assign_unique_board_slots(comp.positioning, comp.champs, mirror_side=mirror_side)
    else:
        # Role-based default layout: tanks row 0, bruisers row 1, ranged carries row 3
        board = {}
        tanks, bruisers, carries = [], [], []
        for ck in comp.champs:
            ch = db.champions.get(ck)
            role = ch.role if ch else "ad"
            if role == "tank":
                tanks.append(ck)
            elif role == "bruiser":
                bruisers.append(ck)
            else:
                carries.append(ck)
        front_cols = [3, 2, 4, 1, 5, 0, 6]
        back_cols = [6, 0, 5, 1, 4, 2, 3] if mirror_side else [0, 6, 1, 5, 2, 4, 3]
        for idx, ck in enumerate(tanks[:7]):
            board[(0, front_cols[idx])] = ck
        for idx, ck in enumerate(bruisers[:7]):
            board[(1, front_cols[idx])] = ck
        for idx, ck in enumerate(carries[:7]):
            board[(3, back_cols[idx])] = ck

    # Optional anti-AoE spread if 2 backline carries sit directly adjacent
    if anti_aoe_spread:
        back_units = [(rc, ck) for rc, ck in board.items() if rc[0] == 3]
        if len(back_units) >= 2:
            back_units.sort(key=lambda x: x[0][1])
            (r1, c1), _ = back_units[0]
            (r2, c2), ck2 = back_units[1]
            if abs(c1 - c2) <= 1:
                alt_col = 6 - c2
                if (3, alt_col) not in board:
                    del board[(r2, c2)]
                    board[(3, alt_col)] = ck2

    # Slight frontline tank shift toward enemy carry side if slot available
    if enemy_side in ("left", "right"):
        pref_col = 2 if enemy_side == "left" else 4
        if (0, pref_col) not in board:
            front = [(rc, ck) for rc, ck in board.items() if rc[0] == 0]
            if front:
                old_rc, ck = front[0]
                del board[old_rc]
                board[(0, pref_col)] = ck

    return board


def plan_carousel_orbit(
    tactician_xy: Tuple[int, int],
    target_xy: Tuple[int, int],
    center_xy: Tuple[int, int],
    obstacles_xy: List[Tuple[int, int]],
    scale: float = 1.0,
    apply_lead: bool = True,
) -> Tuple[str, Tuple[int, int]]:
    """2-phase collision-avoidance Carousel navigator ('orbit' outer ring vs direct 'grab' with CCW motion-lead)."""
    cx, cy = center_xy
    tx, ty = tactician_xy
    gx, gy = target_xy
    rx_safe = 348.0 * scale
    ry_safe = 248.0 * scale

    ang_t = math.atan2((ty - cy) / max(1.0, ry_safe), (tx - cx) / max(1.0, rx_safe))
    ang_g = math.atan2((gy - cy) / max(1.0, ry_safe), (gx - cx) / max(1.0, rx_safe))
    diff = (ang_g - ang_t + math.pi) % (2 * math.pi) - math.pi

    # Check if any obstacle unit lies within 76*scale px of straight path
    blocked = False
    dx, dy = gx - tx, gy - ty
    seg_len_sq = max(1.0, float(dx * dx + dy * dy))
    for ox, oy in obstacles_xy:
        t = max(0.0, min(1.0, ((ox - tx) * dx + (oy - ty) * dy) / seg_len_sq))
        px, py = tx + t * dx, ty + t * dy
        if math.hypot(ox - px, oy - py) < 76.0 * scale:
            blocked = True
            break

    if abs(diff) > 0.85 or blocked:
        step_ang = ang_t + (0.45 if diff >= 0 else -0.45)
        wp = (int(cx + math.cos(step_ang) * rx_safe), int(cy + math.sin(step_ang) * ry_safe))
        return "orbit", wp
    if apply_lead:
        # Apply -0.18 rad perspective-elliptical CCW motion-lead around carousel center to stay on the oval ring
        theta = -0.18
        c, s = math.cos(theta), math.sin(theta)
        aspect = 172.0 / 245.0
        vx, vy = float(gx - cx), float(gy - cy)
        lx = vx * c - (vy / aspect) * s
        ly = (vx * aspect) * s + vy * c
        lead_xy = (
            int(round(cx + lx)),
            int(round(cy + ly)),
        )
        return "grab", lead_xy
    return "grab", target_xy
