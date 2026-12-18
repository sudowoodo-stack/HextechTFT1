"""Real-Time Incremental UE 5.7 TFT.log Event Stream (100% read-only, <0.2ms/poll).

Parses official UE 5.7 client log events verified across full live Set 19 matches:
  - Exact Carousel Start (`MS_Music_Set19_Carousel` / `WB_Carousel_FG`) & End (`Stop music` / `DraftDeparture`)
  - Exact Phase Transitions (`PlanningDeparture` -> combat, `CombatDeparture`/`DraftDeparture` -> planning)
  - Local Unit Purchases (`Audio.Event.VO.Unit.Purchase` — both Trigger & InterruptChannel-blocked!)
  - Local 2★ & 3★ Star-Ups (`Audio.Event.VO.Unit.StarUp.2Star` / `.3Star`)
  - Round Combat Victories (`Audio.Event.VO.Army.Round.UnitCombatVictory`) -> live Win/Loss Streak
  - Live Cursor Drag State (`ETFTCursorStyle::Drag` / `ETFTCursorStyle::Default`)
  - Set 19 Opening Encounters (`MS_VO_<Champ>_Encounter`), Champion Unlocks (`A_VO_<Champ>_Unlock_Cue`), & Lobby AFK
  - Exact UE 5.7 Augment Modal Lifecycle (`TFTLoadingSubsystem` Load completed Assets[1..4] -> `augment_open`, Unload -> `augment_close`)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .game_constants import normalize_champ_key
from .riot_client import find_tft_log_path


@dataclass
class TFTGameEvent:
    kind: str  # match_start, match_end, phase_change, unit_purchase, unit_star_up, combat_victory, combat_spell, item_obtain, armory_open, armory_close, cursor_drag, encounter, champ_unlock, player_afk, augment_open, augment_close
    ts_str: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


_RE_TS = re.compile(r"^\[(\d{4}\.\d{2}\.\d{2}-\d{2}\.\d{2}\.\d{2}:\d{3})\]")
_RE_ACTOR_CHAMP = re.compile(r"Actor\[TFTCharacter_(\d+)\s+\{([^}]+)\}\]")
_RE_ENCOUNTER = re.compile(r"Event\[MS_VO_([A-Za-z0-9_]+?)_Encounter\]", re.I)
_RE_UNLOCK = re.compile(r"Event\[A_VO_([A-Za-z0-9_]+?)_Unlock_Cue\]", re.I)
_RE_AFK = re.compile(r"Updated player AFK\s*-\s*PlayerState\[[^\]]+\]\s*PlayerName\[([^\]]+)\]\s*bNewIsAFK\[(\d)\]")
_RE_CURSOR = re.compile(r"Cursor style changed Style\[ETFTCursorStyle::([A-Za-z0-9_]+)\]")
_RE_AUG_LOAD_DONE = re.compile(
    r"TFTLoadingSubsystem_\d+:\s*Load completed RequestId\[(\d+)\]\s+Profile\[ETFTLoadingBundle::Match\]\s+Mode\[ETFTLoadingMode::Asset\]\s+Background\[1\]\s+Assets\[([1-4])\]"
)
_RE_AUG_UNLOAD = re.compile(r"TFTLoadingSubsystem_\d+:\s*Unload RequestId\[(\d+)\]")


CAROUSEL_RETURN_WINDOW_S: float = 3.2
CAROUSEL_MUSIC_STOP_MIN_REM_S: float = 2.0


def _parse_ue_ts_seconds(ts_str: str) -> Optional[float]:
    if not ts_str:
        return None
    try:
        dt = datetime.strptime(ts_str, "%Y.%m.%d-%H.%M.%S:%f").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _parse_stage_pair(stage_str: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*([1-8])\s*-\s*([1-7])\s*$", str(stage_str or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


class TFTLogEventStream:
    """Zero-overhead incremental byte-offset tailer for UE 5.7 `%LOCALAPPDATA%\\TFT\\Saved\\Logs\\TFT.log`."""

    def __init__(self, log_path: Optional[Path] = None, start_at_end: bool = True) -> None:
        self._explicit_path = log_path
        self._start_at_end = start_at_end
        self._offset: int = 0
        self._initialized: bool = False
        self._partial_bytes: bytes = b""
        self._saw_match_start: bool = False
        self._ended_until_next_match: bool = False

        # Live derived telemetry
        self.phase: str = "unknown"  # planning | combat | carousel | unknown
        self.in_match: bool = False
        self.cursor_dragging: bool = False
        self.last_drag_ts: float = 0.0
        self.opening_encounter: str = ""
        self.unlocked_champs: List[str] = []
        self.afk_players: set[str] = set()
        self.win_streak: int = 0  # positive = win streak, negative = loss streak
        self._won_current_combat: bool = False
        self._combat_rounds_seen: int = 0
        self._draft_departures_seen: int = 0
        self._combat_departures_seen: int = 0
        self.purchased_counts: Dict[str, int] = {}
        self._last_purchase_ts: Dict[Tuple[str, str], Tuple[bool, float]] = {}
        self.starred_3_champs: set[str] = set()
        self.last_star_up_ts: float = 0.0
        self.augment_modal_open: bool = False
        self.augment_request_id: Optional[int] = None
        self._augment_request_ids: set[int] = set()
        self.augment_open_ts: float = 0.0
        self.augment_rounds_seen: int = 0
        self._augment_rounds_seen: int = 0
        self._augment_open_log_ts: Optional[float] = None
        self.carousel_start_ts: float = 0.0
        self.carousel_depart_ts: float = 0.0
        self.carousel_music_stopped_ts: float = 0.0
        self.encounter_zoom_until: float = 0.0
        self.current_stage: str = ""
        self.armory_modal_open: bool = False
        self.armory_open_ts: float = 0.0
        self._combat_spell_seen: set[str] = set()
        self._last_item_obtain_ts: float = 0.0
        self._last_item_obtain_is_log: bool = False

    def reset_match_telemetry(self) -> None:
        self._saw_match_start = False
        self._ended_until_next_match = False
        self.phase = "unknown"
        self.cursor_dragging = False
        self.last_drag_ts = 0.0
        self.opening_encounter = ""
        self.unlocked_champs.clear()
        self.afk_players.clear()
        self.win_streak = 0
        self._won_current_combat = False
        self._combat_rounds_seen = 0
        self._draft_departures_seen = 0
        self._combat_departures_seen = 0
        self.purchased_counts.clear()
        self._last_purchase_ts.clear()
        self.starred_3_champs.clear()
        self.last_star_up_ts = 0.0
        self.augment_modal_open = False
        self.augment_request_id = None
        self._augment_request_ids.clear()
        self.augment_open_ts = 0.0
        self.augment_rounds_seen = 0
        self._augment_rounds_seen = 0
        self._augment_open_log_ts = None
        self.carousel_start_ts = 0.0
        self.carousel_depart_ts = 0.0
        self.carousel_music_stopped_ts = 0.0
        self.encounter_zoom_until = 0.0
        self.current_stage = ""
        self.armory_modal_open = False
        self.armory_open_ts = 0.0
        self._combat_spell_seen.clear()
        self._last_item_obtain_ts = 0.0
        self._last_item_obtain_is_log = False

    def reset(self) -> None:
        """Full telemetry reset alias (clears match counters, stage_floor & in_match flag)."""
        self.reset_match_telemetry()
        self.in_match = False

    def _compute_stage_floor(self) -> str:
        """Return deterministic minimum stage_floor guaranteed by TFT.log phase & augment milestones."""
        best_pair: Optional[Tuple[int, int]] = None
        best_str = ""

        def _consider(st_s: str) -> None:
            nonlocal best_pair, best_str
            p = _parse_stage_pair(st_s)
            if p is not None and (best_pair is None or p > best_pair):
                best_pair = p
                best_str = f"{p[0]}-{p[1]}"

        if self._draft_departures_seen >= 1:
            _consider("1-2")
        if self._combat_departures_seen == 1:
            _consider("1-3")
        elif self._combat_departures_seen == 2:
            _consider("1-4")
        elif self._combat_departures_seen >= 3:
            _consider("2-1")

        if self._augment_rounds_seen == 1:
            _consider("2-1")
        elif self._augment_rounds_seen == 2:
            _consider("3-2")
        elif self._augment_rounds_seen >= 3:
            _consider("4-2")
        return best_str

    @property
    def stage_floor(self) -> str:
        """Current deterministic minimum stage floor inferred from TFT.log departures & augment loads."""
        return self._compute_stage_floor()

    def _sync_stage_floor(self, explicit_floor: str = "") -> str:
        """Monotonically advance self.current_stage to at least deterministic stage_floor and return stage_floor."""
        sf = explicit_floor or self._compute_stage_floor()
        comp_sf = self._compute_stage_floor()
        sf_p = _parse_stage_pair(sf)
        comp_p = _parse_stage_pair(comp_sf)
        if comp_p is not None and (sf_p is None or comp_p > sf_p):
            sf_p = comp_p
            sf = comp_sf
        if sf_p is not None:
            cur_p = _parse_stage_pair(self.current_stage)
            if cur_p is None or cur_p < sf_p:
                self.current_stage = f"{sf_p[0]}-{sf_p[1]}"
            return f"{sf_p[0]}-{sf_p[1]}"
        return ""

    @property
    def is_carousel_returning(self) -> bool:
        """True during the full 3.2s camera return flight after Carousel departure back to home board."""
        if self.carousel_depart_ts <= 0.0:
            return False
        return (time.time() - self.carousel_depart_ts) < CAROUSEL_RETURN_WINDOW_S

    def set_current_stage(self, stage: str) -> None:
        """Sync live HUD/round stage ('1-2', '2-7', '4-2', etc.) clamped against deterministic stage_floor."""
        s = str(stage or "").strip()
        s_p = _parse_stage_pair(s)
        if s_p is not None:
            sf = self._compute_stage_floor()
            sf_p = _parse_stage_pair(sf)
            if sf_p is not None and s_p < sf_p:
                self.current_stage = f"{sf_p[0]}-{sf_p[1]}"
            else:
                self.current_stage = f"{s_p[0]}-{s_p[1]}"

    def _is_pve_round(self) -> bool:
        """Return True on Stage 1 minions or Stage X-7 PvE monster rounds (Krugs/Wolves/Raptors/Dragon)."""
        if self.current_stage:
            m = re.match(r"^(\d+)-(\d+)$", self.current_stage.strip())
            if m:
                stage_num, round_num = int(m.group(1)), int(m.group(2))
                if stage_num == 1:
                    return True
                if stage_num >= 2:
                    return round_num == 7
        return self._combat_rounds_seen < 4

    def _resolve_path(self) -> Optional[Path]:
        if self._explicit_path is not None:
            return self._explicit_path if self._explicit_path.exists() else None
        return find_tft_log_path()

    def _check_safety_ttls(self) -> List[TFTGameEvent]:
        """Auto-clear stuck Armory / cursor drag states on safety TTL expiration during live poll()."""
        out: List[TFTGameEvent] = []
        now = time.time()
        if self.armory_modal_open and (now - self.armory_open_ts) > 25.0:
            self.armory_modal_open = False
            self.armory_open_ts = 0.0
            out.append(TFTGameEvent("armory_close", "", {"reason": "ttl_expired"}))
        if self.cursor_dragging and (now - self.last_drag_ts) > 5.0:
            self.cursor_dragging = False
        return out

    def _bootstrap_from_match_tail(self, log_p: Path) -> None:
        """On first attach to an already-running log, seed current match state without emitting stale historical events."""
        try:
            size = log_p.stat().st_size
            tail_bytes = min(size, 4_000_000)
            seek_pos = size - tail_bytes
            with log_p.open("rb") as f:
                f.seek(seek_pos)
                raw = f.read()
        except OSError:
            # Keep _initialized = False so the next poll() retries bootstrap cleanly instead of replaying from byte 0
            self._initialized = False
            return

        self._offset = seek_pos + len(raw)
        self._initialized = True

        parts = raw.split(b"\n")
        self._partial_bytes = parts[-1]
        raw_lines = parts[:-1]
        if size > tail_bytes and raw_lines:
            # Drop potentially truncated first line when starting mid-file
            raw_lines = raw_lines[1:]

        lines = [bln.decode("utf-8", errors="replace").rstrip("\r") for bln in raw_lines]
        start_i = 0
        found_match_start = False
        for idx in range(len(lines) - 1, -1, -1):
            if "Entering LobbyState[ETFTLobbyState::InGame]" in lines[idx]:
                start_i = idx
                found_match_start = True
                break
        self._saw_match_start = found_match_start
        for ln in lines[start_i:]:
            self._parse_line_events(ln, emit_events=False)
        # Seed live safety-TTL timestamps if an Armory modal or cursor drag was already active at tail end
        # so _check_safety_ttls() never fires a spurious armory_close on the very first poll()!
        now_ts = time.time()
        if self.armory_modal_open and self.armory_open_ts <= 0.0:
            self.armory_open_ts = now_ts
        if self.cursor_dragging and self.last_drag_ts <= 0.0:
            self.last_drag_ts = now_ts

    def poll(self) -> List[TFTGameEvent]:
        """Read only newly appended bytes from TFT.log and return structured UE 5.7 game events."""
        log_p = self._resolve_path()
        if log_p is None:
            return self._check_safety_ttls() if self._initialized else []
        try:
            size = log_p.stat().st_size
        except OSError:
            return self._check_safety_ttls() if self._initialized else []

        if not self._initialized:
            if self._start_at_end:
                self._bootstrap_from_match_tail(log_p)
                return []
            self._offset = 0
            self._initialized = True

        # Handle log rotation / truncation on TFT client restart
        if size < self._offset:
            self._offset = 0
            self._partial_bytes = b""
            self.reset_match_telemetry()
            self.in_match = False

        if size == self._offset:
            return self._check_safety_ttls()

        try:
            with log_p.open("rb") as f:
                f.seek(self._offset)
                raw = f.read(size - self._offset)
            self._offset += len(raw)
        except OSError:
            return self._check_safety_ttls()

        data = self._partial_bytes + raw
        parts = data.split(b"\n")
        self._partial_bytes = parts[-1]
        raw_lines = parts[:-1]

        events: List[TFTGameEvent] = []
        for bln in raw_lines:
            ln = bln.decode("utf-8", errors="replace").rstrip("\r")
            events.extend(self._parse_line_events(ln, emit_events=True))
        events.extend(self._check_safety_ttls())
        return events

    def feed_lines(self, lines: List[str]) -> List[TFTGameEvent]:
        """Feed synthetic/replayed log lines directly (unit testing & offline full-match log replay)."""
        events: List[TFTGameEvent] = []
        for ln in lines:
            events.extend(self._parse_line_events(ln, emit_events=True))
        return events

    def _parse_line(self, ln: str, emit_events: bool) -> Optional[TFTGameEvent]:
        evs = self._parse_line_events(ln, emit_events=emit_events)
        return evs[0] if evs else None

    def _parse_line_events(self, ln: str, emit_events: bool) -> List[TFTGameEvent]:
        if not ln:
            return []
        m_ts = _RE_TS.match(ln)
        ts_str = m_ts.group(1) if m_ts else ""

        # 1) Match Lifecycle Start / End (emit match_end strictly ONCE on InGame -> Out transition!)
        if "Entering LobbyState[ETFTLobbyState::InGame]" in ln:
            self.reset_match_telemetry()
            self._saw_match_start = True
            self.in_match = True
            return [TFTGameEvent("match_start", ts_str, {})] if emit_events else []
        is_victory_widget = "leaf-most node [WB_Victory_C" in ln
        if (
            is_victory_widget
            or "Entering LobbyState[ETFTLobbyState::Frontend]" in ln
            or "Entering LobbyState[ETFTLobbyState::SoloMode]" in ln
            or "Exiting LobbyState[ETFTLobbyState::InGame]" in ln
            or "Entering LobbyState[ETFTLobbyState::EndOfGameInterstitial]" in ln
            or "Entering LobbyState[ETFTLobbyState::EndOfGameSummary]" in ln
        ):
            was_in_match = self.in_match
            self.in_match = False
            self._ended_until_next_match = True
            self.phase = "unknown"
            self.cursor_dragging = False
            self.augment_modal_open = False
            self.augment_request_id = None
            self._augment_request_ids.clear()
            self.augment_open_ts = 0.0
            self._augment_open_log_ts = None
            self.armory_modal_open = False
            self.armory_open_ts = 0.0
            self.carousel_start_ts = 0.0
            self.carousel_depart_ts = 0.0
            self.carousel_music_stopped_ts = 0.0
            self.encounter_zoom_until = 0.0
            self.last_star_up_ts = 0.0
            self._combat_spell_seen.clear()
            if emit_events and was_in_match:
                return [TFTGameEvent("match_end", ts_str, {"victory": is_victory_widget})]
            return []

        if self._ended_until_next_match:
            return []

        # 2) Exact Carousel Start, Departure, Music-Stop & Encounter Intro Zoom
        if "Encounter intro zoom override started" in ln:
            self.encounter_zoom_until = time.time() + 3.5
            return []
        if "Encounter intro zoom override has been cleared" in ln:
            self.encounter_zoom_until = 0.0
            return []

        if (
            "Switched to music [MS_Music_Set19_Carousel]" in ln
            or "Play started Sound[MS_Music_Set19_Carousel]" in ln
            or "leaf-most node [WB_Carousel_FG" in ln
            or "ETFTPhaseType::DraftArrival" in ln
        ):
            prev = self.phase
            self.phase = "carousel"
            self.cursor_dragging = False
            self.augment_modal_open = False
            self.augment_request_id = None
            self._augment_request_ids.clear()
            self.augment_open_ts = 0.0
            self._augment_open_log_ts = None
            self.armory_modal_open = False
            self.armory_open_ts = 0.0
            if prev != "carousel":
                self.carousel_start_ts = time.time()
                self.carousel_depart_ts = 0.0
                self.carousel_music_stopped_ts = 0.0
            if emit_events and prev != "carousel":
                ev_data_car: Dict[str, Any] = {"phase": "carousel", "prev": prev}
                sf_car = self._sync_stage_floor()
                if sf_car:
                    ev_data_car["stage_floor"] = sf_car
                return [TFTGameEvent("phase_change", ts_str, ev_data_car)]
            return []

        if "ChronoDef: CD_Carousel_TetherBeam" in ln or "ETFTPhaseType::DraftDeparture" in ln:
            prev = self.phase
            if not self._ended_until_next_match:
                self.in_match = True
            if emit_events:
                self.carousel_depart_ts = time.time()
            self.phase = "planning"
            prev_stage = self.current_stage
            rule_sf = ""
            if self._combat_departures_seen == 0:
                self._draft_departures_seen += 1
                rule_sf = "1-2"
            sf = self._sync_stage_floor(rule_sf)
            if emit_events and (prev != "planning" or (sf and self.current_stage != prev_stage)):
                ev_data_dd: Dict[str, Any] = {"phase": "planning", "prev": prev, "depart": True}
                if sf:
                    ev_data_dd["stage_floor"] = sf
                return [TFTGameEvent("phase_change", ts_str, ev_data_dd)]
            return []

        if "Stop music [MS_Music_Set19_Carousel]" in ln or "Switched to music [MS_Music19]" in ln:
            prev = self.phase
            now_ts = time.time()
            self.carousel_music_stopped_ts = now_ts
            # Keep is_carousel_returning active for the full 3.2s window after DraftDeparture;
            # if Stop music fires while carousel_depart_ts > 0, clamp remaining return time to >= 2.0s (never 0.0!).
            min_depart_for_2s = now_ts - (CAROUSEL_RETURN_WINDOW_S - CAROUSEL_MUSIC_STOP_MIN_REM_S)
            if emit_events:
                if self.carousel_depart_ts > 0.0 and (now_ts - self.carousel_depart_ts) < CAROUSEL_RETURN_WINDOW_S:
                    self.carousel_depart_ts = max(self.carousel_depart_ts, min_depart_for_2s)
                elif prev == "carousel" and self.carousel_depart_ts <= 0.0:
                    self.carousel_depart_ts = min_depart_for_2s
            if "Stop music [MS_Music_Set19_Carousel]" in ln or prev == "carousel":
                if not self._ended_until_next_match:
                    self.in_match = True
                self.phase = "planning"
                rule_sf_m = ""
                if prev == "carousel" and self._combat_departures_seen == 0:
                    self._draft_departures_seen = max(self._draft_departures_seen, 1)
                    rule_sf_m = "1-2"
                sf_m = self._sync_stage_floor(rule_sf_m)
                if emit_events and prev != "planning":
                    ev_data_m: Dict[str, Any] = {"phase": "planning", "prev": prev}
                    if sf_m:
                        ev_data_m["stage_floor"] = sf_m
                    return [TFTGameEvent("phase_change", ts_str, ev_data_m)]
            return []

        # 3) Exact Planning <-> Combat Phase Transitions + Loss Streak detection
        if "ETFTPhaseType::PlanningDeparture" in ln:
            prev = self.phase
            if not self._ended_until_next_match:
                self.in_match = True
            self.phase = "combat"
            self.carousel_depart_ts = 0.0
            self.cursor_dragging = False
            self._won_current_combat = False
            self._combat_rounds_seen += 1
            self._combat_spell_seen.clear()
            out_evs: List[TFTGameEvent] = []
            if self.armory_modal_open:
                self.armory_modal_open = False
                self.armory_open_ts = 0.0
                if emit_events:
                    out_evs.append(TFTGameEvent("armory_close", ts_str, {"reason": "planning_departure"}))
            if self.augment_modal_open:
                wall_elapsed = (time.time() - self.augment_open_ts) if self.augment_open_ts > 0.0 else 0.0
                cur_log_ts = _parse_ue_ts_seconds(ts_str)
                log_elapsed = (
                    (cur_log_ts - self._augment_open_log_ts)
                    if (cur_log_ts is not None and self._augment_open_log_ts is not None)
                    else 0.0
                )
                if max(wall_elapsed, log_elapsed) > 10.0:
                    closed_req = self.augment_request_id
                    self.augment_modal_open = False
                    self.augment_request_id = None
                    self._augment_request_ids.clear()
                    self.augment_open_ts = 0.0
                    self._augment_open_log_ts = None
                    if emit_events:
                        out_evs.append(
                            TFTGameEvent("augment_close", ts_str, {"request_id": closed_req, "reason": "planning_departure"})
                        )
            if emit_events and prev != "combat":
                ev_data_pd: Dict[str, Any] = {"phase": "combat", "prev": prev}
                sf_pd = self._sync_stage_floor()
                if sf_pd:
                    ev_data_pd["stage_floor"] = sf_pd
                out_evs.append(TFTGameEvent("phase_change", ts_str, ev_data_pd))
            return out_evs

        if "ETFTPhaseType::CombatDeparture" in ln:
            prev = self.phase
            if not self._ended_until_next_match:
                self.in_match = True
            self.phase = "planning"
            self.carousel_depart_ts = 0.0
            # Evaluate PvE/PvP loss against the stage of the combat round that JUST ended BEFORE advancing stage_floor!
            if prev == "combat" and not self._won_current_combat and not self._is_pve_round():
                self.win_streak = -1 if self.win_streak >= 0 else (self.win_streak - 1)
            self._won_current_combat = False
            prev_stage_cd = self.current_stage
            self._combat_departures_seen += 1
            cd_floor = {1: "1-3", 2: "1-4", 3: "2-1"}.get(self._combat_departures_seen, "")
            sf_cd = self._sync_stage_floor(cd_floor)
            if emit_events and (prev != "planning" or (sf_cd and self.current_stage != prev_stage_cd)):
                ev_data_cd: Dict[str, Any] = {"phase": "planning", "prev": prev, "streak": self.win_streak}
                if sf_cd:
                    ev_data_cd["stage_floor"] = sf_cd
                return [TFTGameEvent("phase_change", ts_str, ev_data_cd)]
            return []

        # 4) Exact Local Champion Purchase (Trigger OR InterruptChannel-blocked, deduplicated within <=0.18s)
        if "Audio.Event.VO.Unit.Purchase" in ln:
            if not self._ended_until_next_match:
                self.in_match = True
            m_ac = _RE_ACTOR_CHAMP.search(ln)
            if m_ac:
                actor_id = m_ac.group(1)
                ck = normalize_champ_key(m_ac.group(2))
                if ck:
                    log_ts = _parse_ue_ts_seconds(ts_str)
                    ts_is_log = log_ts is not None
                    cur_ts = log_ts if log_ts is not None else time.monotonic()
                    p_key = (actor_id, ck)
                    prev = self._last_purchase_ts.get(p_key)
                    if prev is not None and prev[0] == ts_is_log and abs(cur_ts - prev[1]) <= 0.18 + 1e-6:
                        return []
                    self._last_purchase_ts[p_key] = (ts_is_log, cur_ts)
                    self.purchased_counts[ck] = self.purchased_counts.get(ck, 0) + 1
                    if emit_events:
                        return [
                            TFTGameEvent(
                                "unit_purchase",
                                ts_str,
                                {"champ_key": ck, "actor_id": actor_id, "total_bought": self.purchased_counts[ck]},
                            )
                        ]
            return []

        # 5) Exact Local 2★ & 3★ Star-Ups
        if "Audio.Event.VO.Unit.StarUp.3Star" in ln or "Audio.Event.VO.Unit.StarUp.2Star" in ln:
            star = 3 if "StarUp.3Star" in ln else 2
            if emit_events:
                self.last_star_up_ts = time.time()
            m_ac = _RE_ACTOR_CHAMP.search(ln)
            if m_ac:
                actor_id = m_ac.group(1)
                ck = normalize_champ_key(m_ac.group(2))
                if ck:
                    if star == 3:
                        self.starred_3_champs.add(ck)
                    if emit_events:
                        return [
                            TFTGameEvent(
                                "unit_star_up",
                                ts_str,
                                {"champ_key": ck, "star": star, "actor_id": actor_id},
                            )
                        ]
            return []

        # 6) Exact Round Combat Victory -> Live Win Streak
        if "Audio.Event.VO.Army.Round.UnitCombatVictory" in ln:
            if not self._won_current_combat:
                self._won_current_combat = True
                if not self._is_pve_round():
                    self.win_streak = 1 if self.win_streak <= 0 else (self.win_streak + 1)
                m_ac = _RE_ACTOR_CHAMP.search(ln)
                ck = normalize_champ_key(m_ac.group(2)) if m_ac else ""
                if emit_events:
                    return [
                        TFTGameEvent(
                            "combat_victory",
                            ts_str,
                            {"champ_key": ck, "streak": self.win_streak},
                        )
                    ]
            return []

        # 6b) Combat Spell Cast VO -> Live Opponent Identification
        if "Audio.Event.VO.Unit.Spell" in ln:
            if self.phase == "combat":
                m_ac = _RE_ACTOR_CHAMP.search(ln)
                if m_ac:
                    actor_id = m_ac.group(1)
                    ck = normalize_champ_key(m_ac.group(2))
                    if ck and ck not in self._combat_spell_seen:
                        self._combat_spell_seen.add(ck)
                        if emit_events:
                            return [TFTGameEvent("combat_spell", ts_str, {"champ_key": ck, "actor_id": actor_id})]
            return []

        # 6c) Item Obtain / FlyToBench Audio Cue (debounced 0.45s)
        if "ItemFlyToBench_INST" in ln or "ItemObtain_INST" in ln:
            log_ts = _parse_ue_ts_seconds(ts_str)
            is_log = log_ts is not None
            cur_ts = log_ts if log_ts is not None else time.monotonic()
            if (
                self._last_item_obtain_ts > 0.0
                and self._last_item_obtain_is_log == is_log
                and abs(cur_ts - self._last_item_obtain_ts) <= 0.45 + 1e-6
            ):
                return []
            self._last_item_obtain_ts = cur_ts
            self._last_item_obtain_is_log = is_log
            if emit_events:
                return [TFTGameEvent("item_obtain", ts_str, {})]
            return []

        # 6d) UE 5.7 Armory / Anvil Modal Open & Close Lifecycle
        if "Applying input config for leaf-most node [" in ln:
            if "WB_Armory" in ln:
                if not self._ended_until_next_match:
                    self.in_match = True
                if not self.armory_modal_open:
                    self.armory_modal_open = True
                    if emit_events:
                        self.armory_open_ts = time.time()
                        return [TFTGameEvent("armory_open", ts_str, {})]
                elif emit_events:
                    self.armory_open_ts = time.time()
                return []
            if self.armory_modal_open and "Notification" not in ln and "Ceremon" not in ln:
                self.armory_modal_open = False
                self.armory_open_ts = 0.0
                if emit_events:
                    return [TFTGameEvent("armory_close", ts_str, {"reason": "focus_changed"})]
                return []

        if "/UI_Armory" in ln and "Cleaning audio component" in ln:
            if self.armory_modal_open:
                self.armory_modal_open = False
                self.armory_open_ts = 0.0
                if emit_events:
                    return [TFTGameEvent("armory_close", ts_str, {})]
            return []

        # 7) Live Cursor Drag State (ETFTCursorStyle::Drag / Default)
        if "TFTCursorSubsystem" in ln and "Cursor style changed" in ln:
            m_cur = _RE_CURSOR.search(ln)
            if m_cur:
                style = m_cur.group(1)
                is_drag = (style == "Drag")
                if is_drag and emit_events:
                    self.last_drag_ts = time.time()
                if is_drag != self.cursor_dragging:
                    self.cursor_dragging = is_drag
                    if emit_events:
                        return [TFTGameEvent("cursor_drag", ts_str, {"dragging": is_drag, "style": style})]
            return []

        # 8) Set 19 Opening Encounter
        if "_Encounter]" in ln and "TFTAudioEventSubsystem" in ln:
            m_enc = _RE_ENCOUNTER.search(ln)
            if m_enc:
                enc_raw = m_enc.group(1)
                enc_key = normalize_champ_key(enc_raw) or enc_raw.lower()
                if enc_key and enc_key != self.opening_encounter:
                    self.opening_encounter = enc_key
                    if emit_events:
                        return [TFTGameEvent("encounter", ts_str, {"encounter": enc_key, "raw": enc_raw})]
            return []

        # 9) Set 19 Unlockable Champion Ceremonies
        if "_Unlock_Cue]" in ln and "AC_VO_Unlock19" in ln:
            m_un = _RE_UNLOCK.search(ln)
            if m_un:
                ck = normalize_champ_key(m_un.group(1))
                if ck and ck not in self.unlocked_champs:
                    self.unlocked_champs.append(ck)
                    if emit_events:
                        return [TFTGameEvent("champ_unlock", ts_str, {"champ_key": ck})]
            return []

        # 10) Lobby Player AFK Updates
        if "TFTPlayerAFKSubsystem" in ln and "Updated player AFK" in ln:
            m_afk = _RE_AFK.search(ln)
            if m_afk:
                pname = m_afk.group(1).strip()
                is_afk = (m_afk.group(2) == "1")
                if is_afk:
                    self.afk_players.add(pname)
                else:
                    self.afk_players.discard(pname)
                if emit_events:
                    return [TFTGameEvent("player_afk", ts_str, {"player": pname, "is_afk": is_afk})]
            return []

        # 11) UE 5.7 Augment Selection Modal Lifecycle (Load completed Assets[1..4] -> Unload)
        if "TFTLoadingSubsystem_" in ln:
            if self.in_match and "Load completed" in ln:
                if self.phase not in ("planning", "unknown"):
                    return []
                m_aug_open = _RE_AUG_LOAD_DONE.search(ln)
                if m_aug_open:
                    req_id = int(m_aug_open.group(1))
                    n_assets = int(m_aug_open.group(2))
                    if self.augment_modal_open:
                        # Secondary asset load while modal is already open (e.g., per-slot card reroll):
                        # track req_id without overwriting primary id or re-emitting augment_open!
                        self._augment_request_ids.add(req_id)
                        return []
                    self.augment_modal_open = True
                    self.augment_request_id = req_id
                    self._augment_request_ids = {req_id}
                    if emit_events:
                        self.augment_open_ts = time.time()
                    self._augment_open_log_ts = _parse_ue_ts_seconds(ts_str)
                    self._augment_rounds_seen += 1
                    self.augment_rounds_seen = self._augment_rounds_seen
                    aug_floor = {1: "2-1", 2: "3-2", 3: "4-2"}.get(self._augment_rounds_seen, "")
                    sf_aug = self._sync_stage_floor(aug_floor)
                    if emit_events:
                        ev_data_aug: Dict[str, Any] = {
                            "request_id": req_id,
                            "asset_count": n_assets,
                            "round_idx": self._augment_rounds_seen,
                        }
                        if sf_aug:
                            ev_data_aug["stage_floor"] = sf_aug
                        return [TFTGameEvent("augment_open", ts_str, ev_data_aug)]
            elif self.augment_modal_open and "Unload RequestId[" in ln:
                m_aug_close = _RE_AUG_UNLOAD.search(ln)
                if m_aug_close:
                    req_id = int(m_aug_close.group(1))
                    if req_id == self.augment_request_id:
                        self.augment_modal_open = False
                        self.augment_request_id = None
                        self._augment_request_ids.clear()
                        self.augment_open_ts = 0.0
                        self._augment_open_log_ts = None
                        if emit_events:
                            return [TFTGameEvent("augment_close", ts_str, {"request_id": req_id})]
                    elif req_id in self._augment_request_ids:
                        self._augment_request_ids.discard(req_id)
            return []

        return []
