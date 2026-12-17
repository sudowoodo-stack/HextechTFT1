"""Live 8-player Pool Tracker, Matchmaking 33% Predictor, Win Chance %, and Real-Time AI Coach.

Reads official TFT Standalone UE 5.7 logs (zero memory reading, zero injection):
  - %LOCALAPPDATA%\\TFT\\Saved\\Logs\\TFTEoGStats.json
  - %LOCALAPPDATA%\\TFT\\Saved\\Logs\\TFT.log (incremental byte-offset tailing <0.2ms)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..data.game_constants import (
    POOL_SIZES,
    calc_roll_odds,
    classify_item_power,
    normalize_champ_key,
    normalize_item_key,
    win_chance_logistic,
)
from ..data.metatft_sync import MetaComp, MetaTFTDatabase
from ..data.riot_client import find_eog_stats_path, find_tft_log_path


@dataclass
class LobbyPlayer:
    name: str
    puuid: str = ""
    hp: int = 100
    level: int = 1
    alive: bool = True
    is_me: bool = False
    is_afk: bool = False
    units: List[Dict[str, Any]] = field(default_factory=list)  # [{key, tier, items}]
    power: float = 10.0
    win_chance: float = 50.0
    contested_units: List[str] = field(default_factory=list)
    next_opp_prob: int = 0  # 0, 33, 50, 100
    comp_label: str = ""


class TFTLivePoolTracker:
    """Tracks live 8-player pool remaining, win chances, matchmaking odds, and real-time AI coaching."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self.local_riot_id: str = ""
        self.local_puuid: str = ""
        self.phase: str = "unknown"  # planning | combat | carousel | unknown
        self.match_id: str = ""
        self.game_length_s: int = 0
        self.local_augments: List[str] = []
        self.afk_players: Set[str] = set()

        self._log_offset: int = 0
        self._eog_mtime: float = 0.0
        self._last_hp_map: Dict[str, int] = {}
        self._recent_opponents: List[str] = []

        self.players: List[LobbyPlayer] = []
        self.live_own_board_copies: Counter[str] = Counter()
        self.live_enemy_copies: Counter[str] = Counter()
        self.enemy_holders: Dict[str, List[Tuple[str, int]]] = {}  # champ_key -> [(player_name, copies)]
        self.midround_delta: Counter[str] = Counter()  # instant +1 buy / -1..-9 sell delta
        self.bought_copies: Counter[str] = Counter()

    def reset_match(self) -> None:
        self.players.clear()
        self.live_own_board_copies.clear()
        self.live_enemy_copies.clear()
        self.enemy_holders.clear()
        self.midround_delta.clear()
        self.bought_copies.clear()
        self._last_hp_map.clear()
        self._recent_opponents.clear()
        self.afk_players.clear()

    def record_midround_buy(self, champ_key: str) -> Dict[str, Any]:
        ck = normalize_champ_key(champ_key)
        self.midround_delta[ck] += 1
        self.bought_copies[ck] += 1
        info = self.get_pool_info(ck)
        return {
            "key": ck,
            "display_name": self.db.champions[ck].name if ck in self.db.champions else ck.title(),
            "bought": info["own_copies"],
            "reached_2star": info["own_copies"] == 3,
            "reached_3star": info["own_copies"] >= 9,
            "remaining": info["remaining"],
            "pool_total": info["total"],
        }

    def record_midround_sell(self, champ_key: str, copies: int = 1) -> None:
        ck = normalize_champ_key(champ_key)
        self.midround_delta[ck] -= max(1, copies)

    def _detect_local_identity_from_log(self, log_p: Path) -> None:
        if self.local_riot_id and self.local_puuid:
            return
        try:
            head = log_p.read_text(encoding="utf-8", errors="ignore")[:300000]
            m = re.search(r'"game_name"\s*:\s*"([^"]+)"[^}]*"tag_line"\s*:\s*"([^"]+)"', head)
            if m:
                self.local_riot_id = f"{m.group(1)}#{m.group(2)}"
            mp = re.search(r'"puuid"\s*:\s*"([a-zA-Z0-9_-]{20,})"', head)
            if mp:
                self.local_puuid = mp.group(1)
        except Exception:
            pass

    def _tail_tft_log(self) -> None:
        log_p = find_tft_log_path()
        if not log_p:
            return
        self._detect_local_identity_from_log(log_p)
        try:
            size = log_p.stat().st_size
            if size < self._log_offset:
                self._log_offset = 0
            if self._log_offset == 0:
                self._log_offset = max(0, size - 32768)
            if size == self._log_offset:
                return
            with log_p.open("rb") as f:
                f.seek(self._log_offset)
                chunk = f.read().decode("utf-8", errors="ignore")
                self._log_offset = f.tell()

            for line in chunk.splitlines():
                ll = line.lower()
                if "planning" in ll and ("phase" in ll or "round" in ll):
                    self.phase = "planning"
                elif "combat" in ll and ("phase" in ll or "round" in ll):
                    self.phase = "combat"
                elif "carousel" in ll and ("phase" in ll or "round" in ll):
                    self.phase = "carousel"
                m_mid = re.search(r"MatchId[:=\s]+([A-Za-z0-9_-]{8,})", line)
                if m_mid and m_mid.group(1) != self.match_id:
                    self.match_id = m_mid.group(1)
                    self.reset_match()
                if "afk" in ll and "player" in ll:
                    m_afk = re.search(r"player\s+([^\s,]+)", line, flags=re.I)
                    if m_afk:
                        self.afk_players.add(m_afk.group(1))
        except Exception:
            pass

    def poll(self, target_champs: Optional[List[str]] = None) -> bool:
        """Poll TFT.log + TFTEoGStats.json; returns True if lobby state updated."""
        self._tail_tft_log()
        eog_p = find_eog_stats_path()
        if not eog_p or not eog_p.exists():
            return False
        try:
            mtime = eog_p.stat().st_mtime
            if mtime == self._eog_mtime:
                return False
            self._eog_mtime = mtime
            raw = json.loads(eog_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return False

        self._parse_eog_stats(raw, target_champs or [])
        return True

    def _score_board_power(self, units: List[Dict[str, Any]], level: int) -> float:
        power = level * 4.5
        star_mult = {1: 1.0, 2: 2.35, 3: 5.4, 4: 10.5}
        for u in units:
            ck = u["key"]
            tier = int(u.get("tier") or 1)
            cost = self.db.champions[ck].cost if ck in self.db.champions else 2
            unit_base = (cost ** 1.32) * 5.2 * star_mult.get(tier, 1.0)
            item_pts = sum(classify_item_power(it) for it in (u.get("items") or []))
            power += unit_base + item_pts
        return round(power, 1)

    def _parse_eog_stats(self, raw: Dict[str, Any], target_champs: List[str]) -> None:
        stats_block = raw.get("statsBlock") if isinstance(raw.get("statsBlock"), dict) else raw
        participants = (
            stats_block.get("players")
            or raw.get("participants")
            or raw.get("players")
            or []
        )
        if not isinstance(participants, list) or not participants:
            return

        self.game_length_s = int(stats_block.get("gameLengthSeconds") or 0)
        gid = str(raw.get("gameId") or "")
        if gid and gid != self.match_id:
            self.match_id = gid

        # Reset mid-round deltas on fresh round snapshot
        self.midround_delta.clear()
        self.live_own_board_copies.clear()
        self.live_enemy_copies.clear()
        self.enemy_holders.clear()

        target_set = set(target_champs)
        parsed_players: List[LobbyPlayer] = []
        newly_dead = False
        zero_puuid = "00000000-0000-0000-0000-000000000000"

        for p in participants:
            name = str(p.get("riotIdGameName") or p.get("summonerName") or p.get("name") or "Player")
            tag = str(p.get("riotIdTagLine") or p.get("riotIdTagline") or "")
            full_name = f"{name}#{tag}" if tag else name
            puuid = str(p.get("PUUID") or p.get("puuid") or "")
            hp = int(p.get("health") if p.get("health") is not None else p.get("hp", 100))
            raw_units = p.get("boardPieces") or p.get("units") or []
            level = max(int(p.get("level") or 0), len(raw_units), 1)
            alive = hp > 0 and not bool(p.get("eliminated", False))
            is_me = (
                bool(p.get("isLocalPlayer"))
                or bool(p.get("isInteractable"))
                or (bool(puuid) and puuid != zero_puuid and (not self.local_puuid or puuid == self.local_puuid))
                or (bool(self.local_riot_id) and full_name.lower() == self.local_riot_id.lower())
            )
            if is_me:
                if full_name:
                    self.local_riot_id = full_name
                if puuid and puuid != zero_puuid:
                    self.local_puuid = puuid
                augs = p.get("augments") or []
                if isinstance(augs, list):
                    self.local_augments = [str(a) for a in augs if a]

            prev_hp = self._last_hp_map.get(full_name)
            if prev_hp is not None and prev_hp > 0 and hp <= 0:
                newly_dead = True
            self._last_hp_map[full_name] = hp

            units_clean: List[Dict[str, Any]] = []
            for u in raw_units:
                ck = normalize_champ_key(
                    u.get("championName")
                    or u.get("character_id")
                    or u.get("characterId")
                    or u.get("name")
                    or ""
                )
                if not ck:
                    continue
                tier = int(u.get("starLevel") or u.get("tier") or 1)
                copies = {1: 1, 2: 3, 3: 9}.get(tier, 1)
                items = list(u.get("itemNames") or u.get("items") or [])
                units_clean.append({"key": ck, "tier": tier, "items": items})
                if alive:
                    if is_me:
                        self.live_own_board_copies[ck] += copies
                    else:
                        self.live_enemy_copies[ck] += copies
                        self.enemy_holders.setdefault(ck, []).append((name, copies))

            power = self._score_board_power(units_clean, level)
            contested = sorted({u["key"] for u in units_clean if u["key"] in target_set}) if not is_me and alive else []
            comp_match = self.db.match_closest_meta_comp([u["key"] for u in units_clean])
            parsed_players.append(
                LobbyPlayer(
                    name=name,
                    puuid=puuid,
                    hp=hp,
                    level=level,
                    alive=alive,
                    is_me=is_me,
                    is_afk=(name in self.afk_players or full_name in self.afk_players),
                    units=units_clean,
                    power=power,
                    contested_units=contested,
                    comp_label=comp_match.title if comp_match else "",
                )
            )

        if newly_dead:
            self._recent_opponents.clear()

        me = next((pl for pl in parsed_players if pl.is_me), None)
        my_power = me.power if me else 25.0

        alive_enemies = [pl for pl in parsed_players if pl.alive and not pl.is_me]
        eligible = [pl for pl in alive_enemies if pl.name not in self._recent_opponents[-4:]]
        if not eligible:
            eligible = alive_enemies
        opp_prob = int(round(100 / max(1, len(eligible)))) if eligible else 0
        eligible_names = {pl.name for pl in eligible}

        for pl in parsed_players:
            if not pl.is_me and pl.alive:
                pl.win_chance = win_chance_logistic(my_power, pl.power)
                pl.next_opp_prob = opp_prob if pl.name in eligible_names else 0
            elif pl.is_me:
                pl.win_chance = 100.0
            else:
                pl.win_chance = 0.0

        # Sort like TFT right HP column: alive descending HP, then eliminated
        parsed_players.sort(key=lambda pl: (not pl.alive, -pl.hp, pl.name))
        self.players = parsed_players

    def get_pool_info(self, champ_key: str) -> Dict[str, Any]:
        """Return exact live pool metrics for a single champion."""
        ck = normalize_champ_key(champ_key)
        ch = self.db.champions.get(ck)
        cost = ch.cost if ch else 1
        total = ch.pool_size if ch else POOL_SIZES.get(cost, 10)
        own = max(0, self.live_own_board_copies[ck] + self.midround_delta[ck])
        enemy = max(0, self.live_enemy_copies[ck])
        taken = min(total, own + enemy)
        remaining = max(0, total - taken)
        holders = self.enemy_holders.get(ck, [])
        return {
            "key": ck,
            "cost": cost,
            "total": total,
            "remaining": remaining,
            "taken": taken,
            "own_copies": own,
            "enemy_copies": enemy,
            "contesters": len(holders),
            "holders": holders,
        }

    def get_three_star_warnings(self) -> List[str]:
        """Alert if any alive opponent holds >= 6 copies (or 3★) of a >= 2-cost unit."""
        warnings: List[str] = []
        for ck, holders in self.enemy_holders.items():
            ch = self.db.champions.get(ck)
            if not ch or ch.cost < 2:
                continue
            for pname, copies in holders:
                if copies >= 9:
                    warnings.append(f"⚠️ [Soi Bể Live] Nhà [{pname}] ĐÃ LÊN 3★ {ch.name} ({ch.cost}v)!")
                elif copies >= 6:
                    warnings.append(f"⚠️ CẢNH BÁO: Nhà [{pname}] đang có {copies}/9 {ch.name} ({ch.cost}v — Sắp 3★), hãy ôm/né bài!")
        return warnings

    def get_live_summary(self, level: int, gold: int, hp: int, target_comp: Optional[MetaComp]) -> Dict[str, Any]:
        """Generate live Win Chance %, Contested report, Roll Odds, and AI Coach action directive."""
        alive_enemies = [p for p in self.players if p.alive and not p.is_me]
        next_pool = [p for p in alive_enemies if p.next_opp_prob > 0] or alive_enemies
        overall_win = (
            round(sum(p.win_chance for p in next_pool) / len(next_pool), 1)
            if next_pool
            else 50.0
        )
        contesters = [p for p in alive_enemies if len(p.contested_units) >= 2]
        my_player = next((p for p in self.players if p.is_me), None)
        my_hp = my_player.hp if my_player else hp

        if overall_win >= 62.0:
            strength = "Sân mạnh"
        elif overall_win >= 44.0:
            strength = "Sân ổn"
        else:
            strength = "Sân yếu"

        play_style = target_comp.play_style if target_comp else "Fast 8"
        comp_name = target_comp.title if target_comp else "Đội hình Flex"

        # Generate concise NoxuTFT-style AI Coach action call
        if my_hp <= 22:
            coach = f"Máu thấp ({my_hp} HP) — Xả hết {gold}v ổn định sân ngay!"
        elif my_hp <= 38 and overall_win < 48:
            coach = f"Máu thấp ({my_hp} HP) — Dồn đồ & xả tiền cứu top!"
        elif len(contesters) >= 2 and level <= 7:
            coach = f"⚠️ {len(contesters)} nhà tranh bài — Cân nhắc xoay sang bài S-Tier trống!"
        elif "lvl 5" in play_style or "lvl 6" in play_style or "lvl 7" in play_style:
            target_lvl = 5 if "5" in play_style else (6 if "6" in play_style else 7)
            if level < target_lvl:
                coach = f"Tích tiền lên 50v · Hướng Cấp {target_lvl} Slow Roll"
            elif gold >= 52:
                coach = f"Slow Roll tiền thừa trên 50v tại Cấp {target_lvl} tìm 3★"
            else:
                coach = f"Giữ tiền tích lại mốc 50v (+{max(0, 50 - gold)}v) trước khi roll"
        else:
            if level < 8:
                if gold >= 54:
                    coach = f"Mua XP bằng tiền thừa trên 50v → Cấp 8 ({strength})"
                else:
                    coach = f"Tích vàng mốc 50v (+{max(0, 50 - gold)}v) — Chuẩn bị lên Cấp 8"
            elif gold >= 30 and overall_win < 55:
                coach = f"Xả tiền xuống 20v tìm Carry 4v 2★ hoàn thiện form"
            else:
                coach = f"{strength} ({overall_win:.0f}%) — Giữ lợi tức đẩy Cấp 9 chốt form cuối"

        return {
            "overall_win_chance": overall_win,
            "strength_label": strength,
            "contester_count": len(contesters),
            "contester_names": [p.name for p in contesters],
            "coach_action": coach,
            "comp_name": comp_name,
            "phase": self.phase,
            "players": self.players,
        }

    def calc_targets_roll_odds(self, level: int, target_keys: List[str]) -> Dict[str, Any]:
        """Calculate combined 5-slot roll odds across all selected target champions."""
        if not target_keys:
            return {"hit_any_pct": 0.0, "per_champ": {}, "zero_odds_champs": []}
        lvl = max(1, min(11, level))
        # Estimate total pool per cost tier from DB
        cost_totals: Counter[int] = Counter()
        for ch in self.db.champions.values():
            tier = 5 if ch.cost >= 5 else ch.cost
            cost_totals[tier] += ch.pool_size

        per_champ: Dict[str, float] = {}
        zero_champs: List[str] = []
        p_miss_all_single = 1.0

        for ck in target_keys:
            pinfo = self.get_pool_info(ck)
            cost = pinfo["cost"]
            tier = 5 if cost >= 5 else cost
            rem = pinfo["remaining"]
            total_tier_pool = max(1, cost_totals[tier] - sum(self.live_enemy_copies[k] + self.live_own_board_copies[k] for k, c in self.db.champions.items() if (5 if c.cost >= 5 else c.cost) == tier))
            odds = calc_roll_odds(lvl, cost, rem, total_tier_pool, slots=5)
            per_champ[ck] = odds
            if odds <= 0.0:
                zero_champs.append(ck)
            else:
                # Approximate single-slot hit prob for union
                tier_p = calc_roll_odds(lvl, cost, rem, total_tier_pool, slots=1) / 100.0
                p_miss_all_single *= max(0.0, 1.0 - tier_p)

        hit_any = round((1.0 - (p_miss_all_single ** 5)) * 100.0, 1)
        return {
            "hit_any_pct": hit_any,
            "per_champ": per_champ,
            "zero_odds_champs": zero_champs,
        }
