"""Riot Client / LCU & TFT Standalone (UE 5.7) integration: status, Team Planner sync, config, auto-accept."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import requests
import urllib3
import yaml

from .game_constants import normalize_champ_key
from .metatft_sync import MetaComp

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def find_tft_log_path() -> Optional[Path]:
    local_app = os.environ.get("LOCALAPPDATA", "")
    if not local_app:
        return None
    p = Path(local_app) / "TFT" / "Saved" / "Logs" / "TFT.log"
    return p if p.exists() else None


def find_eog_stats_path() -> Optional[Path]:
    local_app = os.environ.get("LOCALAPPDATA", "")
    if not local_app:
        return None
    p = Path(local_app) / "TFT" / "Saved" / "Logs" / "TFTEoGStats.json"
    return p if p.exists() else None


def is_tft_standalone_running() -> bool:
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in ("tftclient-win64-shipping.exe", "tftclient.exe"):
                return True
        except Exception:
            pass
    return False


def is_league_client_running() -> bool:
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in ("leagueclientux.exe", "leagueclient.exe"):
                return True
        except Exception:
            pass
    return False


class RiotClientBridge:
    """Connects to Riot Client / LCU local API and TFT Standalone logs/preferences."""

    def __init__(self) -> None:
        self._lcu_port: Optional[int] = None
        self._lcu_password: Optional[str] = None
        self._riot_port: Optional[int] = None
        self._riot_password: Optional[str] = None
        self.summoner_name: str = ""
        self.riot_id: str = ""
        self.last_phase: Optional[str] = None
        self._session = requests.Session()
        self._session.verify = False

    def _find_lockfiles(self) -> None:
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        riot_lock = local_app / "Riot Games" / "Riot Client" / "Config" / "lockfile"
        if riot_lock.exists():
            try:
                parts = riot_lock.read_text(encoding="utf-8", errors="ignore").strip().split(":")
                if len(parts) >= 4:
                    self._riot_port = int(parts[2])
                    self._riot_password = parts[3]
            except Exception:
                pass

        # Search common League install paths for LCU lockfile (only if LeagueClient is running)
        if is_league_client_running():
            candidates = [
                Path(r"C:\Riot Games\League of Legends\lockfile"),
                Path(r"D:\Riot Games\League of Legends\lockfile"),
                Path(r"E:\Riot Games\League of Legends\lockfile"),
            ]
            for c in candidates:
                if c.exists():
                    try:
                        parts = c.read_text(encoding="utf-8", errors="ignore").strip().split(":")
                        if len(parts) >= 4:
                            self._lcu_port = int(parts[2])
                            self._lcu_password = parts[3]
                            break
                    except Exception:
                        pass
        else:
            self._lcu_port = None
            self._lcu_password = None

    def _local_request(self, port: int, password: str, method: str, endpoint: str, timeout: float = 2.0) -> Optional[Any]:
        token = base64.b64encode(f"riot:{password}".encode()).decode()
        url = f"https://127.0.0.1:{port}{endpoint}"
        try:
            r = self._session.request(
                method,
                url,
                headers={"Authorization": f"Basic {token}"},
                timeout=timeout,
            )
            if r.status_code == 200:
                return r.json() if r.text else {}
        except Exception:
            pass
        return None

    def detect_standalone_season(self) -> Optional[str]:
        """Detect live TFT Standalone Set number from patchline_manifest.json if present."""
        for drive in ("C:", "D:", "E:", "F:"):
            p = Path(drive) / "Riot Games" / "Teamfight Tactics" / "Live" / "CoreSDK"
            if p.exists():
                for mf in p.rglob("patchline_manifest.json"):
                    try:
                        txt = mf.read_text(encoding="utf-8", errors="ignore")
                        m = re.search(r"Set(\d+)", txt)
                        if m:
                            return m.group(1)
                    except Exception:
                        pass
        return None

    def read_tft_log_phase(self) -> Optional[str]:
        """Parse tail of TFT Standalone TFT.log for live lobby/matchmaking/readycheck/in-progress phase."""
        if not is_tft_standalone_running():
            return None
        log_p = find_tft_log_path()
        if not log_p:
            return "Lobby"
        try:
            size = log_p.stat().st_size
            read_from = max(0, size - 65536)
            with log_p.open("rb") as f:
                f.seek(read_from)
                tail = f.read().decode("utf-8", errors="ignore")

            # Scan lines from bottom up for the most recent state transition
            for line in reversed(tail.splitlines()):
                ll = line.lower()
                if "match found, showing afk check modal" in ll or "afk check modal" in ll:
                    return "ReadyCheck"
                if "entering game" in ll or "gamephase: inprogress" in ll or "tft_round_planning" in ll or "tft_round_combat" in ll:
                    return "InProgress"
                if "waitingforstats" in ll or "endofgame" in ll or "eogstats" in ll:
                    return "WaitingForStats"
                if "matchmaking" in ll and "search" in ll:
                    return "Matchmaking"
                if "updated phase from" in ll and "to inprogress" in ll:
                    return "InProgress"
                if "updated phase from" in ll and "to idle" in ll:
                    return "Lobby"
            return "Lobby"
        except Exception:
            return "Lobby"

    def get_gameflow_phase(self) -> Optional[str]:
        """Return 'Lobby' | 'Matchmaking' | 'ReadyCheck' | 'ChampSelect' | 'InProgress' | 'WaitingForStats' | None."""
        self._find_lockfiles()
        if self._lcu_port and self._lcu_password:
            res = self._local_request(self._lcu_port, self._lcu_password, "GET", "/lol-gameflow/v1/gameflow-phase", 1.5)
            if isinstance(res, str):
                self.last_phase = res
                return res
        st_phase = self.read_tft_log_phase()
        self.last_phase = st_phase
        return st_phase

    def get_player_identity(self) -> Tuple[str, str]:
        """Return (riot_id, client_label)."""
        self._find_lockfiles()
        if self._riot_port and self._riot_password:
            info = self._local_request(self._riot_port, self._riot_password, "GET", "/riotclient/v1/userinfo", 1.5)
            if isinstance(info, dict):
                acct = info.get("acct") or {}
                gn = acct.get("game_name") or ""
                tl = acct.get("tag_line") or ""
                if gn:
                    self.riot_id = f"{gn}#{tl}" if tl else gn
        if not self.riot_id:
            # Try reading from TFT.log
            log_p = find_tft_log_path()
            if log_p:
                try:
                    txt = log_p.read_text(encoding="utf-8", errors="ignore")[:250000]
                    m = re.search(r'"game_name"\s*:\s*"([^"]+)"[^}]*"tag_line"\s*:\s*"([^"]+)"', txt)
                    if m:
                        self.riot_id = f"{m.group(1)}#{m.group(2)}"
                except Exception:
                    pass
        client = "TFT Standalone" if is_tft_standalone_running() else ("LMHT Client" if is_league_client_running() else "")
        return self.riot_id, client

    def accept_ready_check_lcu(self) -> bool:
        """Accept Ready Check via LCU local API."""
        self._find_lockfiles()
        if self._lcu_port and self._lcu_password:
            res = self._local_request(
                self._lcu_port,
                self._lcu_password,
                "POST",
                "/lol-matchmaking/v1/ready-check/accept",
                2.0,
            )
            return res is not None
        return False

    def sync_ingame_team_plans(self, custom_yaml_path: str = "") -> List[MetaComp]:
        """Read Team Planner comps from Riot Client local API or TFTTeamPlansPreferences.yaml."""
        teams: List[MetaComp] = []
        self._find_lockfiles()

        # 1) TFT Standalone Riot Client local player-preferences API
        if self._riot_port and self._riot_password:
            data = self._local_request(
                self._riot_port,
                self._riot_password,
                "GET",
                "/player-preferences/v1/data-json/TFTU.TeamPlannerPreferences",
                2.0,
            )
            if isinstance(data, dict):
                teams.extend(self._parse_team_planner_dict(data, source="riot_ingame"))

        # 2) Fallback: TFTTeamPlansPreferences.yaml / .json
        yaml_candidates: List[Path] = []
        if custom_yaml_path:
            yaml_candidates.append(Path(custom_yaml_path))
        for drive in ("C:", "D:", "E:"):
            yaml_candidates.append(Path(drive) / "Riot Games" / "League of Legends" / "Config" / "TFTTeamPlansPreferences.yaml")
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        yaml_candidates.append(local_app / "Riot Games" / "League of Legends" / "Config" / "TFTTeamPlansPreferences.yaml")

        for yp in yaml_candidates:
            if yp.exists():
                try:
                    raw = yaml.safe_load(yp.read_text(encoding="utf-8", errors="ignore"))
                    if isinstance(raw, dict):
                        teams.extend(self._parse_team_planner_dict(raw, source="yaml"))
                        break
                except Exception:
                    pass

        return teams

    def _parse_team_planner_dict(self, data: Dict[str, Any], source: str) -> List[MetaComp]:
        out: List[MetaComp] = []
        # Handle nested structures from Riot TeamPlannerPreferences
        plans: List[Dict[str, Any]] = []
        if "teams" in data and isinstance(data["teams"], list):
            plans = data["teams"]
        elif "data" in data and isinstance(data["data"], dict):
            for v in data["data"].values():
                if isinstance(v, list):
                    plans.extend(x for x in v if isinstance(x, dict))
                elif isinstance(v, dict) and "teams" in v and isinstance(v["teams"], list):
                    plans.extend(x for x in v["teams"] if isinstance(x, dict))

        for idx, p in enumerate(plans):
            title = str(p.get("name") or p.get("title") or f"Đội hình #{idx + 1}").strip()
            raw_units = p.get("units") or p.get("champions") or p.get("championIds") or []
            champs: List[str] = []
            for u in raw_units:
                if isinstance(u, dict):
                    uid = u.get("characterId") or u.get("championId") or u.get("id") or ""
                else:
                    uid = str(u)
                ck = normalize_champ_key(uid)
                if ck and ck not in champs:
                    champs.append(ck)
            if champs:
                out.append(
                    MetaComp(
                        title=f"[Trong game] {title}",
                        champs=champs,
                        play_style="Custom",
                        avg_place="—",
                        avg_num=4.20,
                        source=source,
                    )
                )
        return out

    def read_game_resolution(self) -> Optional[str]:
        """Read resolution from League/TFT game.cfg if available."""
        candidates = [
            Path(r"C:\Riot Games\League of Legends\Config\game.cfg"),
            Path(r"D:\Riot Games\League of Legends\Config\game.cfg"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "TFT" / "Saved" / "Config" / "WindowsClient" / "GameUserSettings.ini",
        ]
        for cfg in candidates:
            if not cfg.exists():
                continue
            try:
                txt = cfg.read_text(encoding="utf-8", errors="ignore")
                w = re.search(r"(?:Width|ResolutionSizeX)\s*=\s*(\d+)", txt)
                h = re.search(r"(?:Height|ResolutionSizeY)\s*=\s*(\d+)", txt)
                if w and h:
                    return f"{w.group(1)}x{h.group(1)}"
            except Exception:
                pass
        return None
