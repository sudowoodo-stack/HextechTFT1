"""Thread-safe TFTGameStateTracker: tracks full match state, 3x star merges, JSON snapshots & JSONL dataset."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import DATASET_DIR, ensure_dirs
from ..data.game_constants import ITEM_VI_NAMES, normalize_champ_key


@dataclass
class TrackedUnit:
    key: str
    star: int = 1
    items: List[str] = field(default_factory=list)
    missing_ticks: int = 0


class TFTGameStateTracker:
    """Thread-safe central match memory (Stage, HP, Gold, Level, XP, Streak, Shop, 9 Bench, 28 Board, 10 Items, 3 Augments)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.stage: str = "1-1"
        self.hp: int = 100
        self.gold: int = 0
        self.level: int = 1
        self.cur_xp: int = 0
        self.max_xp: int = 2
        self.streak: int = 0
        self.in_combat: bool = False
        self.target_comp_title: str = ""
        self.target_champs: List[str] = []

        self.shop: List[Optional[str]] = [None] * 5
        self.bench: Dict[int, TrackedUnit] = {}  # 0..8
        self.board: Dict[Tuple[int, int], TrackedUnit] = {}  # (0..3, 0..6)
        self.item_bench: List[Dict[str, Any]] = []  # up to 10 slots
        self.augments_picked: List[str] = []
        self.equipped_counts: Dict[str, int] = {}

    def reset(self) -> None:
        with self._lock:
            self.stage = "1-1"
            self.hp = 100
            self.gold = 0
            self.level = 1
            self.cur_xp = 0
            self.max_xp = 2
            self.streak = 0
            self.in_combat = False
            self.shop = [None] * 5
            self.bench.clear()
            self.board.clear()
            self.item_bench.clear()
            self.augments_picked.clear()
            self.equipped_counts.clear()

    def update_hud(
        self,
        stage: Optional[str] = None,
        hp: Optional[int] = None,
        gold: Optional[int] = None,
        level: Optional[int] = None,
        cur_xp: Optional[int] = None,
        max_xp: Optional[int] = None,
        streak: Optional[int] = None,
        in_combat: Optional[bool] = None,
        shop: Optional[List[Optional[str]]] = None,
        item_bench: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Selectively update non-None HUD fields."""
        with self._lock:
            if stage is not None:
                self.stage = stage
            if hp is not None:
                self.hp = hp
            if gold is not None:
                self.gold = gold
            if level is not None:
                self.level = level
            if cur_xp is not None:
                self.cur_xp = cur_xp
            if max_xp is not None:
                self.max_xp = max_xp
            if streak is not None:
                self.streak = streak
            if in_combat is not None:
                self.in_combat = in_combat
            if shop is not None:
                self.shop = list(shop[:5]) + [None] * max(0, 5 - len(shop))
            if item_bench is not None:
                self.item_bench = list(item_bench)

    def _check_star_merge(self, ck: str) -> bool:
        """Automatically merge 3 identical-star units (1★->2★->3★) prioritizing units on board."""
        merged_any = False
        for star in (1, 2):
            board_locs = [rc for rc, u in self.board.items() if u.key == ck and u.star == star]
            bench_locs = [idx for idx, u in self.bench.items() if u.key == ck and u.star == star]
            total = len(board_locs) + len(bench_locs)
            while total >= 3:
                all_items: List[str] = []
                removed = 0
                keeper_loc: Optional[Tuple[str, Any]] = None
                if board_locs:
                    rc0 = board_locs.pop(0)
                    keeper_loc = ("board", rc0)
                    all_items.extend(self.board[rc0].items)
                    removed += 1
                else:
                    b0 = bench_locs.pop(0)
                    keeper_loc = ("bench", b0)
                    all_items.extend(self.bench[b0].items)
                    removed += 1

                # Consume remaining 2 copies (prefer consuming from bench first)
                while removed < 3 and bench_locs:
                    bi = bench_locs.pop(0)
                    all_items.extend(self.bench[bi].items)
                    del self.bench[bi]
                    removed += 1
                while removed < 3 and board_locs:
                    rc = board_locs.pop(0)
                    all_items.extend(self.board[rc].items)
                    del self.board[rc]
                    removed += 1

                if keeper_loc[0] == "board":
                    u = self.board[keeper_loc[1]]
                else:
                    u = self.bench[keeper_loc[1]]
                u.star = star + 1
                u.items = all_items[:3]
                merged_any = True
                board_locs = [rc for rc, unit in self.board.items() if unit.key == ck and unit.star == star]
                bench_locs = [idx for idx, unit in self.bench.items() if unit.key == ck and unit.star == star]
                total = len(board_locs) + len(bench_locs)
        return merged_any

    def record_buy(self, champ_key: str) -> Optional[int]:
        """Record a champion purchase into the first free bench slot and run star-merge check."""
        ck = normalize_champ_key(champ_key)
        if not ck:
            return None
        with self._lock:
            slot = next((i for i in range(9) if i not in self.bench), None)
            if slot is not None:
                self.bench[slot] = TrackedUnit(key=ck, star=1)
            self._check_star_merge(ck)
            return slot

    def set_board_unit(self, row: int, col: int, champ_key: str, star: int = 1, items: Optional[List[str]] = None) -> None:
        ck = normalize_champ_key(champ_key)
        with self._lock:
            self.board[(row, col)] = TrackedUnit(key=ck, star=star, items=list(items or []))
            self._recount_equipped()

    def set_bench_unit(self, slot: int, champ_key: str, star: int = 1, items: Optional[List[str]] = None) -> None:
        ck = normalize_champ_key(champ_key)
        with self._lock:
            if 0 <= slot < 9:
                self.bench[slot] = TrackedUnit(key=ck, star=star, items=list(items or []))
                self._recount_equipped()

    def move_unit(self, src: Tuple[str, Any], dst: Tuple[str, Any]) -> None:
        """Record drag/swap between ('bench', idx) and ('board', (r, c))."""
        with self._lock:
            src_map = self.bench if src[0] == "bench" else self.board
            dst_map = self.bench if dst[0] == "bench" else self.board
            u_src = src_map.pop(src[1], None)
            u_dst = dst_map.pop(dst[1], None)
            if u_src is not None:
                dst_map[dst[1]] = u_src
            if u_dst is not None:
                src_map[src[1]] = u_dst
            self._recount_equipped()

    def clear_unit_items(self, zone: str, loc: Any) -> None:
        with self._lock:
            target = self.board.get(loc) if zone == "board" else self.bench.get(loc)
            if target is not None:
                target.items.clear()
                self._recount_equipped()

    def reconcile_vision_board(self, visible_hexes: List[Tuple[int, int]]) -> None:
        """During planning phase, clear tracked board units absent for 2 consecutive vision ticks."""
        with self._lock:
            if self.in_combat:
                return
            vis = set(visible_hexes)
            to_remove = []
            for rc, unit in self.board.items():
                if rc in vis:
                    unit.missing_ticks = 0
                else:
                    unit.missing_ticks += 1
                    if unit.missing_ticks >= 2:
                        to_remove.append(rc)
            for rc in to_remove:
                del self.board[rc]
            if to_remove:
                self._recount_equipped()

    def sync_live_board_and_bench(
        self,
        occupied_hexes: List[Tuple[int, int]],
        eog_units: List[Dict[str, Any]],
        occupied_bench_slots: List[int],
        champ_roles: Optional[Dict[str, str]] = None,
    ) -> None:
        """Reconcile live vision HP-bar hexes/bench slots with TFTEoGStats.json boardPieces so FSM Planner sees real units."""
        with self._lock:
            if self.in_combat:
                return
            roles = champ_roles or {}

            # 1) Sync Bench slots from bench_scan_rect green HP bars
            vis_bench = set(occupied_bench_slots)
            for idx in list(self.bench.keys()):
                if idx in vis_bench:
                    self.bench[idx].missing_ticks = 0
                else:
                    self.bench[idx].missing_ticks += 1
                    if self.bench[idx].missing_ticks >= 2:
                        del self.bench[idx]
            for idx in occupied_bench_slots:
                if idx not in self.bench:
                    self.bench[idx] = TrackedUnit(key="unknown", star=1, items=[])

            # 2) Sync Board hexes from board_scan_rect green HP bars + TFTEoGStats.json units
            if occupied_hexes:
                self.reconcile_vision_board(occupied_hexes)
                unmapped_hexes = [rc for rc in occupied_hexes if rc not in self.board]
                # Match remaining eog_units not already tracked on board
                tracked_keys = [u.key for u in self.board.values() if u.key != "unknown"]
                rem_eog: List[Dict[str, Any]] = []
                used_counts: Dict[str, int] = {}
                for tk in tracked_keys:
                    used_counts[tk] = used_counts.get(tk, 0) + 1
                for eu in eog_units:
                    ek = normalize_champ_key(eu.get("key", ""))
                    if not ek:
                        continue
                    if used_counts.get(ek, 0) > 0:
                        used_counts[ek] -= 1
                        continue
                    rem_eog.append({
                        "key": ek,
                        "star": int(eu.get("tier") or eu.get("star") or 1),
                        "items": list(eu.get("items") or []),
                    })

                # Also refresh any 'unknown' hexes if we have real EoG units
                for rc, u in list(self.board.items()):
                    if u.key == "unknown" and rem_eog:
                        pick_i = 0
                        for idx_e, eu in enumerate(rem_eog):
                            is_front = roles.get(eu["key"], "ad") in ("tank", "bruiser")
                            if (rc[0] <= 1 and is_front) or (rc[0] >= 2 and not is_front):
                                pick_i = idx_e
                                break
                        eu = rem_eog.pop(pick_i)
                        self.board[rc] = TrackedUnit(key=eu["key"], star=eu["star"], items=eu["items"])

                for rc in unmapped_hexes:
                    if rem_eog:
                        pick_i = 0
                        for idx_e, eu in enumerate(rem_eog):
                            is_front = roles.get(eu["key"], "ad") in ("tank", "bruiser")
                            if (rc[0] <= 1 and is_front) or (rc[0] >= 2 and not is_front):
                                pick_i = idx_e
                                break
                        eu = rem_eog.pop(pick_i)
                        self.board[rc] = TrackedUnit(key=eu["key"], star=eu["star"], items=eu["items"])
                    else:
                        self.board[rc] = TrackedUnit(key="unknown", star=1, items=[])
                self._recount_equipped()

    def _recount_equipped(self) -> None:
        counts: Dict[str, int] = {}
        for u in list(self.board.values()) + list(self.bench.values()):
            for it in u.items:
                counts[it] = counts.get(it, 0) + 1
        self.equipped_counts = counts

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ts": round(time.time(), 2),
                "stage": self.stage,
                "hp": self.hp,
                "gold": self.gold,
                "level": self.level,
                "xp": f"{self.cur_xp}/{self.max_xp}",
                "streak": self.streak,
                "in_combat": self.in_combat,
                "target_comp": self.target_comp_title,
                "target_champs": list(self.target_champs),
                "shop": list(self.shop),
                "board": {f"{r},{c}": asdict(u) for (r, c), u in self.board.items()},
                "bench": {str(i): asdict(u) for i, u in self.bench.items()},
                "item_bench": list(self.item_bench),
                "augments": list(self.augments_picked),
            }

    def build_vietnamese_round_prompt(self) -> str:
        """Format current state as a Vietnamese Round Plan prompt compatible with Qwen3-0.6B / LLM_TFT."""
        with self._lock:
            board_str = ", ".join(
                f"{u.key}({u.star}★{':' + '+'.join(u.items) if u.items else ''})@({r},{c})"
                for (r, c), u in sorted(self.board.items())
            ) or "trống"
            bench_str = ", ".join(
                f"{u.key}({u.star}★)#{i}" for i, u in sorted(self.bench.items())
            ) or "trống"
            shop_str = ", ".join(s or "_" for s in self.shop)
            items_str = ", ".join(
                ITEM_VI_NAMES.get(it.get("key", ""), it.get("key", ""))
                for it in self.item_bench
            ) or "trống"
            augs_str = ", ".join(self.augments_picked) or "chưa có"
            return (
                f"Vòng {self.stage} | HP {self.hp} | Vàng {self.gold} | Cấp {self.level} "
                f"(XP {self.cur_xp}/{self.max_xp}, ra sân tối đa {self.level}) | Chuỗi {self.streak}\n"
                f"Đội meta: {self.target_comp_title or 'chưa rõ'} ({', '.join(self.target_champs)})\n"
                f"Shop: [{shop_str}]\n"
                f"Trên sàn: {board_str}\n"
                f"Hàng chờ: {bench_str}\n"
                f"Đồ chờ: {items_str}\n"
                f"Lõi đã chọn: {augs_str}\n"
                'Kế hoạch vòng chuẩn bị: tiết kiệm/lên cấp/roll, mua tướng nào trong shop, bán tướng nào ở hàng chờ, '
                'tướng nào vào sân (in), tướng nào ra hàng chờ (out), ai là carry, ghép đồ gì cho ai (items), '
                'mirror_side (true/false). Trả duy nhất JSON hợp lệ.'
            )

    def write_snapshot_atomic(self, path: Optional[Path] = None) -> Path:
        ensure_dirs()
        target = path or (DATASET_DIR / "live_state.json")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    def append_jsonl_record(self, action_obj: Dict[str, Any], path: Optional[Path] = None) -> None:
        ensure_dirs()
        target = path or (DATASET_DIR / "tft_round_dataset.jsonl")
        rec = {
            "state": self.to_dict(),
            "prompt": self.build_vietnamese_round_prompt(),
            "action": action_obj,
        }
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
