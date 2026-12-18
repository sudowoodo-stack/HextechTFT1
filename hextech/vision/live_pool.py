"""Live 8-player Pool Tracker, Matchmaking 33% Predictor, Win Chance %, and Real-Time AI Coach.

Reads official TFT Standalone UE 5.7 logs (zero memory reading, zero injection):
  - %LOCALAPPDATA%\\TFT\\Saved\\Logs\\TFTEoGStats.json
  - %LOCALAPPDATA%\\TFT\\Saved\\Logs\\TFT.log (incremental byte-offset tailing <0.2ms)
"""

from __future__ import annotations

import json
import re
import threading
import time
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
    placement: int = 0  # 1..8 from TFTEoGStats.json ffaStanding


class TFTLivePoolTracker:
    """Tracks live 8-player pool remaining, win chances, matchmaking odds, and real-time AI coaching."""

    def __init__(self, db: MetaTFTDatabase) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self.local_riot_id: str = ""
        self.local_puuid: str = ""
        self.phase: str = "unknown"  # planning | combat | carousel | unknown
        self.match_id: str = ""
        self._log_match_uuid: str = ""
        self._eog_game_id: str = ""
        self.is_match_finished: bool = False
        self.game_length_s: int = 0
        self.local_augments: List[str] = []
        self.afk_players: Set[str] = set()

        self._log_offset: int = 0
        self._log_file_id: Optional[Tuple[str, int, int]] = None
        self._eog_mtime: float = 0.0
        self._eog_sig: Tuple[int, int] = (0, 0)
        self._last_id_scan_ts: float = 0.0
        self._last_hp_map: Dict[str, int] = {}
        self._recent_opponents: List[str] = []
        self.current_stage: str = ""

        self.players: List[LobbyPlayer] = []
        self.live_own_board_copies: Counter[str] = Counter()
        self._own_bench_copies: Counter[str] = Counter()
        self._own_bench_synced: bool = False
        self.live_enemy_copies: Counter[str] = Counter()
        self.enemy_holders: Dict[str, List[Tuple[str, int]]] = {}  # champ_key -> [(player_name, copies)]
        self.midround_delta: Counter[str] = Counter()  # instant +1 buy / -1..-9 sell delta
        self.bought_copies: Counter[str] = Counter()

    def reset_match(self) -> None:
        with self._lock:
            self.players.clear()
            self.live_own_board_copies.clear()
            self._own_bench_copies.clear()
            self._own_bench_synced = False
            self.live_enemy_copies.clear()
            self.enemy_holders.clear()
            self.midround_delta.clear()
            self.bought_copies.clear()
            self._last_hp_map.clear()
            self._recent_opponents.clear()
            self.afk_players.clear()
            self.local_augments.clear()
            self.game_length_s = 0
            self._eog_game_id = ""
            self._eog_mtime = 0.0
            self._eog_sig = (0, 0)
            self.phase = "unknown"
            self.current_stage = ""
            self.is_match_finished = False

    def set_current_stage(self, stage: str) -> None:
        """Sync live HUD/round stage ('1-2', '2-7', '4-2', etc.) so PvE rounds skip opponent HP-delta recording."""
        s = str(stage or "").strip()
        if not s:
            with self._lock:
                self.current_stage = ""
        elif re.match(r"^[1-8]-[1-7]$", s):
            with self._lock:
                self.current_stage = s

    def _is_pve_stage(self, stage: str = "") -> bool:
        s = str(stage or self.current_stage or "").strip()
        return bool(s) and (s.startswith("1-") or s.endswith("-7"))

    @staticmethod
    def _safe_hp(p: Dict[str, Any], default: int = 100) -> int:
        raw_hp = p.get("health")
        if raw_hp is None:
            raw_hp = p.get("hp")
        if raw_hp is None:
            return default
        try:
            return int(raw_hp)
        except (ValueError, TypeError):
            return default

    def set_local_identity(self, riot_id: str = "", puuid: str = "") -> None:
        """Seed local player's Riot ID and/or PUUID explicitly (thread-safe; ignores empty & zero PUUID)."""
        zero_puuid = "00000000-0000-0000-0000-000000000000"
        rid = str(riot_id or "").strip()
        pid = str(puuid or "").strip()
        with self._lock:
            if rid and rid != zero_puuid:
                self.local_riot_id = rid
            if pid and pid != zero_puuid:
                self.local_puuid = pid

    def set_own_bench_copies(self, bench_copies: Dict[str, int]) -> None:
        """Store normalized live copy counts for champions currently on our own bench (thread-safe)."""
        norm: Counter[str] = Counter()
        if isinstance(bench_copies, dict):
            for raw_k, raw_cnt in bench_copies.items():
                ck = normalize_champ_key(str(raw_k or ""))
                if not ck:
                    continue
                try:
                    cnt = int(raw_cnt)
                except (TypeError, ValueError):
                    continue
                if cnt > 0:
                    norm[ck] += cnt
        with self._lock:
            prev_bench = self._own_bench_copies
            # Authoritative bench sync: reset any leftover positive midround_delta[ck] to 0 because all
            # prior completed buys are now already reflected in live_own_board_copies (merged) or norm (bench),
            # preventing phantom 9/9 reached_3star when holding 2★ board (3) + 2★ bench (3) = 6 copies.
            # Preserve negative midround_delta for board-unit sells while reconciling bench-unit sells.
            for ck in list(self.midround_delta.keys()):
                delta = self.midround_delta[ck]
                if delta >= 0:
                    del self.midround_delta[ck]
                    continue
                bench_diff = norm.get(ck, 0) - prev_bench.get(ck, 0)
                if bench_diff < 0:
                    delta -= max(delta, bench_diff)
                if delta == 0:
                    del self.midround_delta[ck]
                else:
                    self.midround_delta[ck] = delta
            self._own_bench_copies = norm
            self._own_bench_synced = True

    def _effective_own_copies_locked(self, ck: str) -> int:
        board_cnt = max(0, self.live_own_board_copies[ck])
        bench_cnt = max(0, self._own_bench_copies.get(ck, 0))
        delta = self.midround_delta[ck]
        return max(0, board_cnt + bench_cnt + delta)

    def get_own_board_keys(self) -> List[str]:
        """Return a thread-safe snapshot of champion keys currently on our own board."""
        with self._lock:
            if self.is_match_finished:
                return []
            return list(self.live_own_board_copies.keys())

    def get_players_snapshot(self) -> List[LobbyPlayer]:
        """Return a thread-safe shallow copy of the current lobby players list."""
        with self._lock:
            return list(self.players)

    def record_midround_buy(self, champ_key: str) -> Dict[str, Any]:
        with self._lock:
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
        with self._lock:
            ck = normalize_champ_key(champ_key)
            self.midround_delta[ck] -= max(1, copies)

    def record_fought_opponent(self, opponent_name: str) -> None:
        """Record a recently fought opponent for TFT matchmaking prediction (keeps up to 6 recent, thread-safe)."""
        raw = str(opponent_name or "").strip()
        if not raw:
            return
        name = raw.split("#", 1)[0].strip() or raw
        with self._lock:
            if name in self._recent_opponents:
                self._recent_opponents.remove(name)
            self._recent_opponents.append(name)
            if len(self._recent_opponents) > 6:
                self._recent_opponents = self._recent_opponents[-6:]

    def _recompute_next_opp_probs_locked(self) -> None:
        """Update next_opp_prob in-place across self.players based on alive count & _recent_opponents."""
        alive_count = sum(1 for pl in self.players if pl.alive)
        alive_enemies = [pl for pl in self.players if pl.alive and not pl.is_me]
        if alive_count >= 5:
            exclude_k = alive_count - 4
        elif alive_count == 4:
            exclude_k = 1
        else:
            exclude_k = 0
        if exclude_k > 0 and self._recent_opponents:
            alive_names = {
                nm
                for pl in alive_enemies
                for nm in (pl.name, pl.name.split("#", 1)[0].strip())
                if nm
            }
            alive_recent = [
                r
                for r in self._recent_opponents
                if r in alive_names or r.split("#", 1)[0].strip() in alive_names
            ]
            excluded_recent = {
                nm
                for r in alive_recent[-exclude_k:]
                for nm in (r, r.split("#", 1)[0].strip())
                if nm
            }
            eligible = [
                pl
                for pl in alive_enemies
                if pl.name not in excluded_recent
                and pl.name.split("#", 1)[0].strip() not in excluded_recent
            ]
        else:
            eligible = list(alive_enemies)
        if not eligible:
            eligible = alive_enemies
        opp_prob = int(round(100 / max(1, len(eligible)))) if eligible else 0
        eligible_names = {pl.name for pl in eligible}
        for pl in self.players:
            if not pl.is_me and pl.alive:
                pl.next_opp_prob = opp_prob if pl.name in eligible_names else 0
            else:
                pl.next_opp_prob = 0

    def identify_opponent_from_spells(
        self,
        spell_champs: Set[str],
        own_champs: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Identify current combat opponent from unit spell VO events and immediately refresh next_opp_prob."""
        with self._lock:
            own_norm = {normalize_champ_key(c) for c in (own_champs or set()) if c} | set(
                self.live_own_board_copies.keys()
            )
            enemy_spells = {normalize_champ_key(c) for c in (spell_champs or set()) if c} - own_norm
            enemy_spells.discard("")
            if not enemy_spells:
                return None

            alive_enemies = [pl for pl in self.players if pl.alive and not pl.is_me]
            if not alive_enemies:
                return None

            scored: List[Tuple[int, LobbyPlayer]] = []
            for pl in alive_enemies:
                p_units = {normalize_champ_key(u["key"]) for u in pl.units if u.get("key")}
                overlap = len(enemy_spells & p_units)
                scored.append((overlap, pl))

            scored.sort(key=lambda item: item[0], reverse=True)
            best_overlap, best_pl = scored[0]
            second_overlap = scored[1][0] if len(scored) > 1 else 0

            if (best_overlap >= 2 and best_overlap > second_overlap) or (
                best_overlap == 1 and second_overlap == 0
            ):
                self.record_fought_opponent(best_pl.name)
                self._recompute_next_opp_probs_locked()
                return best_pl.name
            return None

    def _detect_local_identity_from_log(self, log_p: Path) -> None:
        with self._lock:
            if self.local_riot_id and self.local_puuid:
                return
            now = time.monotonic()
            if (now - self._last_id_scan_ts) < 30.0:
                return
            self._last_id_scan_ts = now
            need_rid = not self.local_riot_id
            need_puuid = not self.local_puuid
        zero_puuid = "00000000-0000-0000-0000-000000000000"
        found_rid = ""
        found_puuid = ""

        def _scan_chunk_text(raw_chunk: str) -> None:
            nonlocal found_rid, found_puuid
            if not raw_chunk:
                return
            norm_chunk = raw_chunk.replace('\\"', '"')

            # 1) Exact UE 5.7 champ-select / match-start localPlayerCellId -> matching cellId entry
            if (need_rid and not found_rid) or (need_puuid and not found_puuid):
                cell_matches = list(re.finditer(r'"localPlayerCellId"\s*:\s*(\d+)', norm_chunk))
                for cm in reversed(cell_matches):
                    cid = cm.group(1)
                    win_s = max(0, cm.start() - 8192)
                    win_e = min(len(norm_chunk), cm.end() + 512)
                    sub = norm_chunk[win_s:win_e]
                    m_cell = re.search(
                        rf'\{{\s*[^{{}}]*?"cellId"\s*:\s*{re.escape(cid)}\b[^{{}}]*?\}}',
                        sub,
                    )
                    if not m_cell:
                        continue
                    cell_obj = m_cell.group(0)
                    if need_rid and not found_rid:
                        m_gn = re.search(
                            r'"gameName"\s*:\s*"([^"]+)"[^}]{0,120}"tagLine"\s*:\s*"([^"]+)"',
                            cell_obj,
                        )
                        if m_gn:
                            found_rid = f"{m_gn.group(1).strip()}#{m_gn.group(2).strip()}"
                    if need_puuid and not found_puuid:
                        m_cp = re.search(r'"puuid"\s*:\s*"([a-zA-Z0-9_-]{20,})"', cell_obj)
                        if m_cp and m_cp.group(1) != zero_puuid:
                            found_puuid = m_cp.group(1)
                    if (not need_rid or found_rid) and (not need_puuid or found_puuid):
                        return

            # 2) Explicit local-player Riot ID markers
            if need_rid and not found_rid:
                m = re.search(r'"game_name"\s*:\s*"([^"]+)"[^}]{0,120}"tag_line"\s*:\s*"([^"]+)"', norm_chunk)
                if m:
                    found_rid = f"{m.group(1).strip()}#{m.group(2).strip()}"
                else:
                    m_dn = re.search(r"Player display name update received:\s*([^\r\n]+)", raw_chunk)
                    if m_dn:
                        cand_dn = m_dn.group(1).strip()
                        if cand_dn and cand_dn != zero_puuid:
                            found_rid = cand_dn

            # 3) Explicit local-player PUUID markers (Parties / RMS / Presence) + safe non-team fallback
            if need_puuid and not found_puuid:
                for p_pat in (
                    r'"player"\s*:\s*\{[^}]{0,160}"puuid"\s*:\s*"([a-zA-Z0-9_-]{20,})"',
                    r"notifying REST of presence UPDATE for ([a-zA-Z0-9_-]{20,})@",
                ):
                    mp_loc = re.search(p_pat, norm_chunk)
                    if mp_loc and mp_loc.group(1) != zero_puuid:
                        found_puuid = mp_loc.group(1)
                        break
                if not found_puuid:
                    for line in norm_chunk.splitlines():
                        if '"cellId"' in line or '"myTeam"' in line:
                            continue
                        mp = re.search(r'"puuid"\s*:\s*"([a-zA-Z0-9_-]{20,})"', line)
                        if mp and mp.group(1) != zero_puuid:
                            found_puuid = mp.group(1)
                            break

        try:
            with log_p.open("rb") as f:
                head_bytes = f.read(65536)
                _scan_chunk_text(head_bytes.decode("utf-8", "ignore"))

                if (need_rid and not found_rid) or (need_puuid and not found_puuid):
                    f.seek(0, 2)
                    fsize = int(f.tell())
                    if fsize > 65536:
                        # Scan last 256KB tail first
                        tail_start = max(0, fsize - 262144)
                        f.seek(tail_start)
                        tail_bytes = f.read(262144)
                        _scan_chunk_text(tail_bytes.decode("utf-8", "ignore"))

                    # If mid-match log grew >256KB past match start, scan backwards for match-start / identity anchors
                    # and inspect 256KB windows around them (up to 16MB cap -> <2ms on disk cache).
                    if ((need_rid and not found_rid) or (need_puuid and not found_puuid)) and fsize > 262144:
                        markers = (
                            b"localPlayerCellId",
                            b"MatchId[",
                            b"Player display name update received:",
                            b'"game_name"',
                        )
                        step = 262144
                        overlap = 1024
                        cursor_end = max(0, fsize - 262144 + overlap)
                        min_pos = max(0, fsize - 16 * 1024 * 1024)
                        checked_starts: Set[int] = set()
                        while cursor_end > min_pos and ((need_rid and not found_rid) or (need_puuid and not found_puuid)):
                            blk_start = max(min_pos, cursor_end - step)
                            f.seek(blk_start)
                            blk = f.read(cursor_end - blk_start)
                            for mk in markers:
                                idx_m = blk.rfind(mk)
                                if idx_m >= 0:
                                    abs_pos = blk_start + idx_m
                                    win_start = max(0, abs_pos - 229376)
                                    if win_start not in checked_starts:
                                        checked_starts.add(win_start)
                                        f.seek(win_start)
                                        win_bytes = f.read(262144)
                                        _scan_chunk_text(win_bytes.decode("utf-8", "ignore"))
                                    if (not need_rid or found_rid) and (not need_puuid or found_puuid):
                                        break
                            if blk_start <= min_pos:
                                break
                            cursor_end = blk_start + overlap
        except Exception:
            return
        if found_rid or found_puuid:
            with self._lock:
                if found_rid and not self.local_riot_id:
                    self.local_riot_id = found_rid
                if found_puuid and not self.local_puuid:
                    self.local_puuid = found_puuid

    def _tail_tft_log(self) -> None:
        with self._io_lock:
            log_p = find_tft_log_path()
            if not log_p:
                return
            self._detect_local_identity_from_log(log_p)
            try:
                st = log_p.stat()
                size = int(st.st_size)
                file_id = (str(log_p), int(getattr(st, "st_dev", 0)), int(getattr(st, "st_ino", 0)))
            except Exception:
                return

            with self._lock:
                if self._log_file_id is not None and self._log_file_id != file_id:
                    read_offset = 0
                else:
                    read_offset = self._log_offset
                if size < read_offset:
                    read_offset = 0
                if read_offset == 0:
                    read_offset = max(0, size - 32768)
                elif (size - read_offset) > 4 * 1024 * 1024:
                    read_offset = max(0, size - 524288)
                if size == read_offset:
                    self._log_file_id = file_id
                    self._log_offset = read_offset
                    return

            # Perform blocking file reads & line parsing completely OUTSIDE self._lock
            events: List[Tuple[str, Any]] = []
            new_offset = read_offset
            try:
                buf_parts: List[bytes] = []
                with log_p.open("rb") as f:
                    f.seek(read_offset)
                    while True:
                        block = f.read(65536)
                        if not block:
                            break
                        buf_parts.append(block)
                    new_offset = f.tell()
                chunk = b"".join(buf_parts).decode("utf-8", errors="ignore")
                for line in chunk.splitlines():
                    if "ETFTPhaseType::PlanningDeparture" in line:
                        events.append(("phase", "combat"))
                    elif (
                        "ETFTPhaseType::CombatDeparture" in line
                        or "ETFTPhaseType::DraftDeparture" in line
                        or "Stop music [MS_Music_Set19_Carousel]" in line
                    ):
                        events.append(("phase", "planning"))
                    elif (
                        "ETFTPhaseType::DraftArrival" in line
                        or "Switched to music [MS_Music_Set19_Carousel]" in line
                        or "Play started Sound[MS_Music_Set19_Carousel]" in line
                        or "leaf-most node [WB_Carousel_FG" in line
                    ):
                        events.append(("phase", "carousel"))

                    m_mid = re.search(r"MatchId\[([A-Za-z0-9_-]{8,})\]", line)
                    if m_mid:
                        events.append(("match_id", m_mid.group(1)))

                    m_afk = re.search(r"PlayerName\[([^\]]+)\]\s+bNewIsAFK\[([01])\]", line)
                    if m_afk:
                        pname = m_afk.group(1).strip()
                        if pname:
                            events.append(("afk", (pname, m_afk.group(2) == "1")))
            except Exception:
                return

            with self._lock:
                self._log_file_id = file_id
                self._log_offset = new_offset
                for ev_kind, ev_val in events:
                    if ev_kind == "phase":
                        self.phase = str(ev_val)
                    elif ev_kind == "match_id":
                        new_uuid = str(ev_val)
                        if new_uuid != self._log_match_uuid:
                            had_prev_uuid = bool(self._log_match_uuid)
                            self._log_match_uuid = new_uuid
                            self.match_id = new_uuid
                            if had_prev_uuid:
                                self.reset_match()
                    elif ev_kind == "afk":
                        pname, is_afk = ev_val
                        if is_afk:
                            self.afk_players.add(pname)
                        else:
                            self.afk_players.discard(pname)

    def apply_log_phase(self, phase: str) -> None:
        if phase in ("planning", "combat", "carousel"):
            with self._lock:
                self.phase = phase

    def apply_afk_event(self, player_name: str, is_afk: bool) -> None:
        pname = (player_name or "").strip()
        if not pname:
            return
        with self._lock:
            if is_afk:
                self.afk_players.add(pname)
            else:
                self.afk_players.discard(pname)

    def poll(self, target_champs: Optional[List[str]] = None, current_stage: str = "") -> bool:
        """Poll TFT.log + TFTEoGStats.json without holding self._lock during disk I/O; returns True if lobby updated."""
        if current_stage:
            self.set_current_stage(current_stage)
        self._tail_tft_log()

        with self._io_lock:
            eog_p = find_eog_stats_path()
            if not eog_p or not eog_p.exists():
                return False
            try:
                st = eog_p.stat()
                sig = (st.st_mtime_ns, st.st_size)
                with self._lock:
                    if sig == self._eog_sig:
                        return False
                parts: List[bytes] = []
                with eog_p.open("rb") as f:
                    while True:
                        blk = f.read(65536)
                        if not blk:
                            break
                        parts.append(blk)
                raw = json.loads(b"".join(parts).decode("utf-8", errors="ignore"))
            except Exception:
                return False

        if not isinstance(raw, dict):
            return False
        with self._lock:
            if sig == self._eog_sig:
                return False
            if not self._parse_eog_stats(raw, target_champs or [], current_stage=current_stage):
                return False
            self._eog_sig = sig
            self._eog_mtime = st.st_mtime
            return True

    def _score_board_power(
        self,
        units: List[Dict[str, Any]],
        level: int,
        augments: Optional[List[str]] = None,
    ) -> float:
        power = level * 4.5
        star_mult = {1: 1.0, 2: 2.35, 3: 5.4, 4: 10.5}
        unique_champs: Set[str] = set()
        for u in units:
            ck = u["key"]
            unique_champs.add(ck)
            tier = int(u.get("tier") or 1)
            cost = self.db.champions[ck].cost if ck in self.db.champions else 2
            unit_base = (cost ** 1.32) * 5.2 * star_mult.get(tier, 1.0)
            item_pts = sum(classify_item_power(it) for it in (u.get("items") or []))
            power += unit_base + item_pts

        # 1) Active trait synergy breakpoints (unique champions per trait; highest reached breakpoint)
        trait_counts: Counter[str] = Counter()
        for ck in unique_champs:
            ch = self.db.champions.get(ck)
            if ch and ch.traits:
                for tr in set(ch.traits):
                    if tr:
                        trait_counts[tr] += 1
        trait_bps_map = getattr(self.db, "trait_breakpoints", None) or {}
        for tr, cnt in trait_counts.items():
            bps = trait_bps_map.get(tr)
            if not bps:
                continue
            reached = [int(bp) for bp in bps if cnt >= int(bp)]
            if not reached:
                continue
            highest_bp = max(reached)
            if highest_bp >= 7:
                power += 24.0
            elif highest_bp >= 5:
                power += 15.0
            elif highest_bp >= 3:
                power += 8.5
            elif highest_bp >= 2:
                power += 4.5

        # 2) Combat / Sustain / Hero Augment power bonus (Silver +6, Gold +11, Prismatic +18)
        if isinstance(augments, (list, tuple, set)) and augments and callable(getattr(self.db, "resolve_augment", None)):
            aug_tier_pts = {"silver": 6.0, "gold": 11.0, "prismatic": 18.0}
            seen_augs: Set[str] = set()
            for raw_aug in augments:
                if not raw_aug:
                    continue
                aug_info = self.db.resolve_augment(str(raw_aug))
                if aug_info is None:
                    continue
                aug_key = (aug_info.api_name or aug_info.uid or aug_info.name or str(raw_aug)).lower()
                if aug_key in seen_augs:
                    continue
                seen_augs.add(aug_key)
                archs = {str(x).lower() for x in (getattr(aug_info, "archetypes", None) or ())}
                mtags = {str(x).lower() for x in (getattr(aug_info, "manual_tags", None) or ())}
                is_combat_aug = (
                    bool(getattr(aug_info, "is_sustain_combat", False))
                    or bool(getattr(aug_info, "is_hero", False))
                    or bool(archs & {"combat", "sustain", "hero"})
                    or bool(mtags & {"combat", "sustain", "hero"})
                )
                if is_combat_aug:
                    tier_low = str(getattr(aug_info, "tier", "") or "gold").strip().lower()
                    power += aug_tier_pts.get(tier_low, 11.0)

        return round(power, 1)

    def _parse_eog_stats(self, raw: Dict[str, Any], target_champs: List[str], current_stage: str = "") -> bool:
        with self._lock:
            if current_stage:
                self.set_current_stage(current_stage)
            stats_block = raw.get("statsBlock") if isinstance(raw.get("statsBlock"), dict) else raw
            participants = (
                stats_block.get("players")
                or raw.get("participants")
                or raw.get("players")
                or []
            )
            if not isinstance(participants, list) or not participants:
                return False

            gid = str(raw.get("gameId") or "")
            if gid and gid != self._eog_game_id:
                if self._eog_game_id:
                    saved_mtime = self._eog_mtime
                    saved_sig = self._eog_sig
                    saved_stage = self.current_stage
                    self.reset_match()
                    self._eog_mtime = saved_mtime
                    self._eog_sig = saved_sig
                    self.current_stage = saved_stage
                self._eog_game_id = gid
                self.match_id = gid

            self.game_length_s = int(stats_block.get("gameLengthSeconds") or 0)

            # Reset mid-round deltas on fresh round snapshot
            self.midround_delta.clear()
            self.live_own_board_copies.clear()
            self.live_enemy_copies.clear()
            self.enemy_holders.clear()

            target_set = {normalize_champ_key(c) for c in (target_champs or []) if c}
            target_set.discard("")
            parsed_players: List[LobbyPlayer] = []
            enemy_holder_counts: Dict[str, Counter[str]] = {}
            newly_dead = False
            zero_puuid = "00000000-0000-0000-0000-000000000000"
            prev_hp_map = dict(self._last_hp_map)
            my_prev_hp: Optional[int] = None
            my_cur_hp: Optional[int] = None
            enemy_hp_changes: List[Tuple[str, Optional[int], int, bool]] = []

            # Robust local-player detection in strictly separate priority passes:
            # (0) isLocalPlayer -> (1) non-zero PUUID exact -> (2) exact Name#Tag -> (3) game_name base
            # -> fallback (4) disambiguated isInteractable (NEVER overwrites local_riot_id/local_puuid!)
            # -> fallback (5) sole non-zero PUUID
            local_rid_low = self.local_riot_id.strip().lower()
            local_base = (local_rid_low.split("#", 1)[0].strip() if local_rid_low else "")
            me_indices: Set[int] = set()
            matched_by_interactable_fallback = False

            for idx, p in enumerate(participants):
                if bool(p.get("isLocalPlayer")):
                    me_indices.add(idx)
                    break

            # Pass 1: exact non-zero PUUID match
            if not me_indices and self.local_puuid and self.local_puuid != zero_puuid:
                for idx, p in enumerate(participants):
                    puuid_i = str(p.get("PUUID") or p.get("puuid") or "").strip()
                    if puuid_i and puuid_i != zero_puuid and puuid_i == self.local_puuid:
                        me_indices.add(idx)
                        break

            # Pass 2: exact Name#Tag match
            if not me_indices and local_rid_low and "#" in local_rid_low:
                for idx, p in enumerate(participants):
                    name_i = str(p.get("riotIdGameName") or p.get("summonerName") or p.get("name") or "").strip()
                    tag_i = str(p.get("riotIdTagLine") or p.get("riotIdTagline") or "").strip()
                    full_i = f"{name_i}#{tag_i}" if tag_i else name_i
                    if full_i.lower() == local_rid_low:
                        me_indices.add(idx)
                        break

            # Pass 3: game_name base match
            if not me_indices and local_base:
                for idx, p in enumerate(participants):
                    name_i = str(p.get("riotIdGameName") or p.get("summonerName") or p.get("name") or "").strip()
                    if name_i.lower() == local_base:
                        me_indices.add(idx)
                        break

            if not me_indices:
                inter_indices = [idx for idx, p in enumerate(participants) if bool(p.get("isInteractable"))]
                if len(inter_indices) == 1:
                    me_indices.add(inter_indices[0])
                    matched_by_interactable_fallback = True
                elif len(inter_indices) > 1:
                    # Prefer valid PUUID -> non-AFK player -> non-surrendered (hp > -90) -> best standing
                    def _inter_sort_key(i: int) -> Tuple[int, int, int, int]:
                        pi = participants[i]
                        puuid_i = str(pi.get("PUUID") or pi.get("puuid") or "").strip()
                        name_i = str(pi.get("riotIdGameName") or pi.get("summonerName") or pi.get("name") or "").strip()
                        tag_i = str(pi.get("riotIdTagLine") or pi.get("riotIdTagline") or "").strip()
                        full_i = f"{name_i}#{tag_i}" if tag_i else name_i
                        hp_i = self._safe_hp(pi, 0)
                        return (
                            0 if (puuid_i and puuid_i != zero_puuid) else 1,
                            0 if (name_i not in self.afk_players and full_i not in self.afk_players) else 1,
                            0 if hp_i > -90 else 1,
                            int(pi.get("ffaStanding") or 99),
                        )

                    inter_indices.sort(key=_inter_sort_key)
                    me_indices.add(inter_indices[0])
                    matched_by_interactable_fallback = True
            if not me_indices:
                nonzero_puuid_indices = [
                    idx for idx, p in enumerate(participants)
                    if str(p.get("PUUID") or p.get("puuid") or "") not in ("", zero_puuid)
                ]
                if len(nonzero_puuid_indices) == 1:
                    me_indices.add(nonzero_puuid_indices[0])

            for idx, p in enumerate(participants):
                name = str(p.get("riotIdGameName") or p.get("summonerName") or p.get("name") or "Player")
                tag = str(p.get("riotIdTagLine") or p.get("riotIdTagline") or "")
                full_name = f"{name}#{tag}" if tag else name
                puuid = str(p.get("PUUID") or p.get("puuid") or "")
                hp = self._safe_hp(p, 100)
                raw_units = p.get("boardPieces") or p.get("units") or []
                level = max(int(p.get("level") or 0), len(raw_units), 1)
                alive = hp > 0 and not bool(p.get("eliminated", False))
                is_me = idx in me_indices
                if is_me:
                    if not matched_by_interactable_fallback:
                        if full_name:
                            self.local_riot_id = full_name
                        if puuid and puuid != zero_puuid:
                            self.local_puuid = puuid
                    augs = p.get("augments") or []
                    if isinstance(augs, list):
                        self.local_augments = [str(a) for a in augs if a]

                prev_hp = prev_hp_map.get(full_name)
                if prev_hp is not None and prev_hp > 0 and hp <= 0:
                    newly_dead = True
                self._last_hp_map[full_name] = hp
                if is_me:
                    my_prev_hp = prev_hp
                    my_cur_hp = hp
                else:
                    enemy_hp_changes.append((name, prev_hp, hp, alive))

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
                    copies = {1: 1, 2: 3, 3: 9, 4: 27}.get(tier, 1)
                    items = [
                        ik
                        for ik in (normalize_item_key(x) for x in (u.get("itemNames") or u.get("items") or []))
                        if ik
                    ]
                    units_clean.append({"key": ck, "tier": tier, "items": items})
                    if alive:
                        if is_me:
                            self.live_own_board_copies[ck] += copies
                        else:
                            self.live_enemy_copies[ck] += copies
                            enemy_holder_counts.setdefault(ck, Counter())[name] += copies

                power = self._score_board_power(units_clean, level, augments=p.get("augments"))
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
                        placement=int(p.get("ffaStanding") or p.get("placement") or 0),
                    )
                )

            self.enemy_holders = {
                ck: list(holder_cnt.items())
                for ck, holder_cnt in enemy_holder_counts.items()
            }

            alive_count = sum(1 for pl in parsed_players if pl.alive)
            self.is_match_finished = len(parsed_players) >= 2 and alive_count <= 1

            is_pve = self._is_pve_stage(current_stage)
            if newly_dead:
                self._recent_opponents.clear()
            elif (
                not is_pve
                and alive_count % 2 == 0
                and my_prev_hp is not None
                and my_prev_hp > 0
                and my_cur_hp is not None
                and my_cur_hp > 0
            ):
                if my_cur_hp >= my_prev_hp:
                    lost_enemies = [
                        ename
                        for ename, e_prev, e_cur, _e_alive in enemy_hp_changes
                        if e_prev is not None and e_prev > 0 and e_cur < e_prev
                    ]
                    if len(lost_enemies) == 1:
                        self.record_fought_opponent(lost_enemies[0])
                else:
                    held_enemies = [
                        ename
                        for ename, e_prev, e_cur, e_alive in enemy_hp_changes
                        if e_alive and e_prev is not None and e_prev > 0 and e_cur >= e_prev
                    ]
                    if len(held_enemies) == 1:
                        self.record_fought_opponent(held_enemies[0])

            me = next((pl for pl in parsed_players if pl.is_me), None)
            my_power = me.power if me else None

            alive_enemies = [pl for pl in parsed_players if pl.alive and not pl.is_me]
            if alive_count >= 5:
                exclude_k = alive_count - 4
            elif alive_count == 4:
                exclude_k = 1
            else:
                exclude_k = 0
            if exclude_k > 0 and self._recent_opponents:
                alive_names = {
                    nm
                    for pl in alive_enemies
                    for nm in (pl.name, pl.name.split("#", 1)[0].strip())
                    if nm
                }
                alive_recent = [
                    r
                    for r in self._recent_opponents
                    if r in alive_names or r.split("#", 1)[0].strip() in alive_names
                ]
                excluded_recent = {
                    nm
                    for r in alive_recent[-exclude_k:]
                    for nm in (r, r.split("#", 1)[0].strip())
                    if nm
                }
                eligible = [
                    pl
                    for pl in alive_enemies
                    if pl.name not in excluded_recent
                    and pl.name.split("#", 1)[0].strip() not in excluded_recent
                ]
            else:
                eligible = list(alive_enemies)
            if not eligible:
                eligible = alive_enemies
            opp_prob = int(round(100 / max(1, len(eligible)))) if eligible else 0
            eligible_names = {pl.name for pl in eligible}

            for pl in parsed_players:
                if not pl.is_me and pl.alive:
                    pl.win_chance = win_chance_logistic(my_power, pl.power) if my_power is not None else 50.0
                    pl.next_opp_prob = opp_prob if pl.name in eligible_names else 0
                elif pl.is_me:
                    pl.win_chance = 100.0
                else:
                    pl.win_chance = 0.0

            # Sort like TFT right HP column: alive descending HP, then eliminated
            parsed_players.sort(key=lambda pl: (not pl.alive, -pl.hp, pl.name))
            self.players = parsed_players
            return True

    def get_pool_info(self, champ_key: str) -> Dict[str, Any]:
        """Return exact live pool metrics for a single champion."""
        with self._lock:
            ck = normalize_champ_key(champ_key)
            ch = self.db.champions.get(ck)
            cost = ch.cost if ch else 1
            total = ch.pool_size if ch else POOL_SIZES.get(cost, 10)
            own = self._effective_own_copies_locked(ck)
            enemy = max(0, self.live_enemy_copies[ck])
            taken = min(total, own + enemy)
            remaining = max(0, total - taken)
            holders = list(self.enemy_holders.get(ck, []))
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
        with self._lock:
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
        with self._lock:
            my_player = next((p for p in self.players if p.is_me), None)
            alive_enemies = [p for p in self.players if p.alive and not p.is_me]
            next_pool = [p for p in alive_enemies if p.next_opp_prob > 0] or alive_enemies
            overall_win = (
                round(sum(p.win_chance for p in next_pool) / len(next_pool), 1)
                if (my_player is not None and next_pool)
                else 50.0
            )
            contesters = [p for p in alive_enemies if len(p.contested_units) >= 2]
            my_hp = my_player.hp if my_player else hp

            if overall_win >= 62.0:
                strength = "Sân mạnh"
            elif overall_win >= 44.0:
                strength = "Sân ổn"
            else:
                strength = "Sân yếu"

            play_style = target_comp.play_style if target_comp else "Fast 8"
            play_style_low = (play_style or "").lower()
            comp_name = target_comp.title if target_comp else "Đội hình Flex"

            # Generate concise NoxuTFT-style AI Coach action call
            if my_hp <= 22:
                coach = f"Máu thấp ({my_hp} HP) — Xả hết {gold}v ổn định sân ngay!"
            elif my_hp <= 38 and overall_win < 48:
                coach = f"Máu thấp ({my_hp} HP) — Dồn đồ & xả tiền cứu top!"
            elif len(contesters) >= 2 and level <= 7:
                coach = f"⚠️ {len(contesters)} nhà tranh bài — Cân nhắc xoay sang bài S-Tier trống!"
            elif "lvl 5" in play_style_low or "lvl 6" in play_style_low or "lvl 7" in play_style_low:
                target_lvl = 5 if "5" in play_style_low else (6 if "6" in play_style_low else 7)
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
                "is_match_finished": self.is_match_finished,
                "players": list(self.players),
            }

    def calc_targets_roll_odds(self, level: int, target_keys: List[str]) -> Dict[str, Any]:
        """Calculate combined 5-slot roll odds across all selected target champions."""
        with self._lock:
            if not target_keys:
                return {"hit_any_pct": 0.0, "per_champ": {}, "zero_odds_champs": []}
            lvl = max(1, min(11, level))
            # Estimate total remaining pool per exact cost tier from DB (keep Set 19 7-cost unlockables
            # in their own cost_totals[7] bucket so 5-cost roll odds aren't underestimated by ~18-22%).
            cost_totals: Counter[int] = Counter()
            tier_taken: Counter[int] = Counter()
            for k, ch in self.db.champions.items():
                tier = int(ch.cost)
                cost_totals[tier] += ch.pool_size
                own_k = self._effective_own_copies_locked(k)
                enemy_k = max(0, self.live_enemy_copies[k])
                tier_taken[tier] += min(ch.pool_size, own_k + enemy_k)

            per_champ: Dict[str, float] = {}
            zero_champs: List[str] = []
            single_slot_union = 0.0
            seen_keys: Set[str] = set()

            for raw_ck in target_keys:
                ck = normalize_champ_key(raw_ck)
                if not ck or ck in seen_keys:
                    continue
                seen_keys.add(ck)
                pinfo = self.get_pool_info(ck)
                cost = int(pinfo["cost"])
                tier = cost if cost_totals.get(cost, 0) > 0 else (5 if cost >= 5 else max(1, min(5, cost)))
                rem = pinfo["remaining"]
                total_tier_pool = max(1, cost_totals[tier] - tier_taken[tier])
                odds = calc_roll_odds(lvl, cost, rem, total_tier_pool, slots=5)
                per_champ[ck] = odds
                if odds <= 0.0:
                    zero_champs.append(ck)
                else:
                    # Targets are mutually exclusive within a single shop slot -> exact union is sum(p_i)
                    single_slot_p = calc_roll_odds(lvl, cost, rem, total_tier_pool, slots=1) / 100.0
                    single_slot_union += max(0.0, single_slot_p)

            p_hit_single = min(1.0, single_slot_union)
            hit_any = round((1.0 - ((1.0 - p_hit_single) ** 5)) * 100.0, 1)
            return {
                "hit_any_pct": hit_any,
                "per_champ": per_champ,
                "zero_odds_champs": zero_champs,
            }
