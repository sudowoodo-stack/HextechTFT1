"""Riot Client / LCU & TFT Standalone (UE 5.7) integration: Riot ID, Team Planner sync, Set detection, GameUserSettings & UIPI check."""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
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


def _init_win_apis() -> Tuple[Any, Any, Any, Any]:
    """Create private WinDLL handles with explicit Win64 argtypes/restype & use_last_error=True."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_uint32,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    adv.GetTokenInformation.restype = wintypes.BOOL

    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.PostMessageW.restype = wintypes.BOOL

    sh32 = ctypes.WinDLL("shell32", use_last_error=True)
    sh32.IsUserAnAdmin.argtypes = []
    sh32.IsUserAnAdmin.restype = wintypes.BOOL
    sh32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    sh32.ShellExecuteW.restype = ctypes.c_void_p
    return k32, adv, u32, sh32


_KERNEL32, _ADVAPI32, _USER32, _SHELL32 = _init_win_apis()
_ERROR_ACCESS_DENIED = 5


def is_current_process_admin() -> bool:
    try:
        return bool(_SHELL32.IsUserAnAdmin())
    except Exception:
        return False


def is_tft_process_elevated() -> Optional[bool]:
    """Check if the running TFT game process is elevated (Admin) to detect Windows UIPI input blocking."""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    TOKEN_QUERY = 0x0008
    TokenElevation = 20

    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name not in ("tftclient-win64-shipping.exe", "tftclient.exe", "league of legends.exe"):
                continue
            pid = int(proc.info["pid"])
            ctypes.set_last_error(0)
            h_proc = _KERNEL32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h_proc:
                # Do NOT assume elevated on generic OpenProcess failure / Vanguard PPL
                continue
            try:
                h_tok = wintypes.HANDLE()
                ctypes.set_last_error(0)
                if not _ADVAPI32.OpenProcessToken(h_proc, TOKEN_QUERY, ctypes.byref(h_tok)):
                    if ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
                        return True
                    continue
                try:
                    elev = ctypes.c_uint32(0)
                    ret_len = wintypes.DWORD(0)
                    ok = _ADVAPI32.GetTokenInformation(
                        h_tok, TokenElevation, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)
                    )
                    if ok:
                        return bool(elev.value)
                finally:
                    _KERNEL32.CloseHandle(h_tok)
            finally:
                _KERNEL32.CloseHandle(h_proc)
        except Exception:
            continue
    return None


def check_uipi_elevation_mismatch(tft_hwnd: int = 0, safe_mode: bool = False) -> Tuple[bool, str]:
    """Return (mismatch, message) if TFT runs elevated while our app does not."""
    if safe_mode:
        return False, "Safe Co-Pilot Mode (bỏ qua kiểm tra UIPI)"
    if is_current_process_admin():
        return False, ""
    if tft_hwnd:
        try:
            ctypes.set_last_error(0)
            ok = _USER32.PostMessageW(wintypes.HWND(int(tft_hwnd)), 0x0000, 0, 0)
            if not ok and ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
                return (
                    True,
                    "TFT đang chạy quyền Administrator (UIPI chặn gửi input) — cần mở lại tool bằng quyền Admin để chuột/phím hoạt động!",
                )
        except Exception:
            pass
    tft_elev = is_tft_process_elevated()
    if tft_elev is True:
        return True, "TFT đang chạy quyền Administrator — cần mở lại tool bằng quyền Admin để chuột/phím hoạt động!"
    return False, ""


def relaunch_as_admin() -> bool:
    """Relaunch the current Python application with Windows UAC elevation."""
    try:
        params = subprocess.list2cmdline(sys.argv)
        rc = _SHELL32.ShellExecuteW(None, "runas", sys.executable, params, os.getcwd(), 1)
        return bool(rc and int(rc) > 32)
    except Exception:
        return False


class RiotClientBridge:
    """Connects to Riot Client / LCU local API and TFT Standalone logs/preferences."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lcu_port: Optional[int] = None
        self._lcu_password: Optional[str] = None
        self._riot_port: Optional[int] = None
        self._riot_password: Optional[str] = None
        self.summoner_name: str = ""
        self.riot_id: str = ""
        self.puuid: str = ""
        self.last_phase: Optional[str] = None
        self._last_tp_save_line: str = ""
        self._last_id_log_scan_ts: float = 0.0
        self._last_readycheck_line: str = ""
        self._last_readycheck_seen_ts: float = 0.0
        self._session_lock = threading.Lock()
        self._session = requests.Session()
        self._session.verify = False

    def is_tft_standalone_running(self) -> bool:
        return is_tft_standalone_running()

    def check_uipi_elevation_mismatch(self, tft_hwnd: int = 0, safe_mode: bool = False) -> Tuple[bool, str]:
        return check_uipi_elevation_mismatch(tft_hwnd=tft_hwnd, safe_mode=safe_mode)

    def _find_lockfiles(self) -> None:
        with self._lock:
            local_app = Path(os.environ.get("LOCALAPPDATA", ""))
            riot_lock = local_app / "Riot Games" / "Riot Client" / "Config" / "lockfile"
            riot_port: Optional[int] = None
            riot_password: Optional[str] = None
            if riot_lock.exists():
                try:
                    parts = riot_lock.read_text(encoding="utf-8", errors="ignore").strip().split(":")
                    if len(parts) >= 4:
                        pid = int(parts[1])
                        if pid > 0 and psutil.pid_exists(pid):
                            riot_port = int(parts[2])
                            riot_password = parts[3]
                except Exception:
                    pass
            self._riot_port = riot_port
            self._riot_password = riot_password

            # Only read LCU lockfile if LeagueClient is actually running (avoid stale orphan lockfiles)
            lcu_port: Optional[int] = None
            lcu_password: Optional[str] = None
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
                                pid = int(parts[1])
                                if pid > 0 and psutil.pid_exists(pid):
                                    lcu_port = int(parts[2])
                                    lcu_password = parts[3]
                                    break
                        except Exception:
                            pass
            self._lcu_port = lcu_port
            self._lcu_password = lcu_password

    def _local_request(self, port: int, password: str, method: str, endpoint: str, timeout: float = 2.0) -> Optional[Any]:
        token = base64.b64encode(f"riot:{password}".encode()).decode()
        url = f"https://127.0.0.1:{port}{endpoint}"
        try:
            with self._session_lock:
                r = self._session.request(
                    method,
                    url,
                    headers={"Authorization": f"Basic {token}"},
                    timeout=timeout,
                )
                if 200 <= r.status_code < 300:
                    try:
                        return r.json() if r.text.strip() else {}
                    except ValueError:
                        return {}
        except Exception:
            pass
        return None

    def find_tft_install_dirs(self) -> List[Path]:
        """Locate TFT Standalone install folders from RiotClientInstalls.json and common drives."""
        dirs: List[Path] = []
        ri = Path(r"C:\ProgramData\Riot Games\RiotClientInstalls.json")
        if ri.exists():
            try:
                raw = json.loads(ri.read_text(encoding="utf-8", errors="ignore"))
                assoc = raw.get("associated_client") or {}
                for k in assoc.keys():
                    p = Path(k)
                    if "teamfight tactics" in str(p).lower() and p.exists():
                        dirs.append(p)
            except Exception:
                pass
        for drive in ("C:", "D:", "E:", "F:"):
            p = Path(drive) / "Riot Games" / "Teamfight Tactics" / "Live"
            if p.exists() and p not in dirs:
                dirs.append(p)
        return dirs

    def detect_standalone_season(self) -> Optional[str]:
        """Detect live TFT Standalone Set number from patchline_manifest.json or TFT.log."""
        for root in self.find_tft_install_dirs():
            sdk = root / "CoreSDK"
            if sdk.exists():
                for mf in sdk.rglob("patchline_manifest.json"):
                    try:
                        txt = mf.read_text(encoding="utf-8", errors="ignore")
                        m = re.search(r"\b(?:TFTSet|Set|rls-)(\d+)", txt, flags=re.I)
                        if m:
                            return m.group(1)
                    except Exception:
                        pass

        # Fallback: parse rls-19.x.x directly from bounded TFT.log header
        log_p = find_tft_log_path()
        if log_p:
            try:
                with log_p.open("rb") as f:
                    head = f.read(180000).decode("utf-8", errors="ignore")
                m = re.search(r"rls-(\d+)\.\d+\.\d+", head)
                if m:
                    return m.group(1)
            except Exception:
                pass
        return None

    @staticmethod
    def _parse_ue5_log_age_s(line: str) -> Optional[float]:
        """Parse UE 5.7 UTC log prefix '[YYYY.MM.DD-HH.MM.SS:mmm]' and return age in seconds."""
        m = re.match(r"^\[(\d{4})\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})\.(\d{2}):(\d{3})\]", line.strip())
        if not m:
            return None
        try:
            year, month, day, hour, minute, second, msec = (int(g) for g in m.groups())
            dt = datetime(year, month, day, hour, minute, second, msec * 1000, tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - dt).total_seconds()
        except Exception:
            return None

    def read_tft_log_phase(self) -> Optional[str]:
        """Parse tail of TFT Standalone TFT.log for live lobby/matchmaking/readycheck/in-progress phase."""
        if not self.is_tft_standalone_running():
            return None
        log_p = find_tft_log_path()
        if not log_p:
            return "InProgress" if self.last_phase == "InProgress" else "Lobby"
        try:
            size = log_p.stat().st_size
            read_from = max(0, size - 262144)
            with log_p.open("rb") as f:
                f.seek(read_from)
                tail = f.read().decode("utf-8", errors="ignore")

            lines = tail.splitlines()
            if read_from > 0 and lines:
                lines = lines[1:]

            saw_matchmaking = False
            for line in reversed(lines):
                if (
                    "Exiting LobbyState[ETFTLobbyState::EndOfGameSummary]" in line
                    or "Entering LobbyState[ETFTLobbyState::Frontend]" in line
                    or "Entering LobbyState[ETFTLobbyState::SoloMode]" in line
                    or "Exiting LobbyState[ETFTLobbyState::InGame]" in line
                    or "updated phase from Gameplay to Idle" in line
                ):
                    return "Matchmaking" if saw_matchmaking else "Lobby"
                if (
                    "Entering LobbyState[ETFTLobbyState::EndOfGameSummary]" in line
                    or "EndOfGameInterstitial" in line
                    or "GameState[TERMINATED]" in line
                    or "leaf-most node [WB_Victory_C" in line
                ):
                    return "Matchmaking" if saw_matchmaking else "WaitingForStats"
                if (
                    "updated phase from Idle to Gameplay" in line
                    or "Entering LobbyState[ETFTLobbyState::InGame]" in line
                    or "game-update/IN_PROGRESS" in line
                    or "ETFTPhaseType::" in line
                ):
                    return "Matchmaking" if saw_matchmaking else "InProgress"
                if "Accepted match" in line or "Joining game server" in line:
                    return "Matchmaking"
                if "Match found, showing AFK Check Modal" in line:
                    stripped = line.strip()
                    now_mono = time.monotonic()
                    if stripped != self._last_readycheck_line:
                        self._last_readycheck_line = stripped
                        self._last_readycheck_seen_ts = now_mono
                    age_s = self._parse_ue5_log_age_s(stripped)
                    if (age_s is not None and age_s > 15.0) or (
                        (now_mono - self._last_readycheck_seen_ts) > 15.0
                    ):
                        return "Matchmaking" if saw_matchmaking else "Lobby"
                    return "ReadyCheck"
                if (
                    "Entered matchmaking" in line
                    or "Entering LobbyState[ETFTLobbyState::Matchmaking]" in line
                    or "Player started matchmaking" in line
                ):
                    saw_matchmaking = True
            if saw_matchmaking:
                return "Matchmaking"
            return "InProgress" if self.last_phase == "InProgress" else "Lobby"
        except Exception:
            return "InProgress" if self.last_phase == "InProgress" else "Lobby"

    def read_armory_modal_hint(self, max_age_s: float = 25.0) -> Optional[bool]:
        """Lightweight UE 5.7 TFT.log hint for open/closed Armory choice modal (None if inconclusive)."""
        log_p = find_tft_log_path()
        if not log_p:
            return None
        try:
            size = log_p.stat().st_size
            with log_p.open("rb") as f:
                f.seek(max(0, size - 32768))
                tail = f.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                if "/UI_Armory" in line and "Cleaning audio component" in line:
                    return False
                if "Applying input config for leaf-most node [" in line:
                    if "WB_Armory" in line:
                        age_s = self._parse_ue5_log_age_s(line)
                        if age_s is not None and age_s > max_age_s:
                            return False
                        return True
                    # Ignore transient notification/ceremony popups that may fire while Armory is still open
                    if "Notification" in line or "Ceremon" in line:
                        continue
                    return False
        except Exception:
            pass
        return None

    def check_teamplanner_saved_event(self) -> bool:
        """Detect new 'Saved TeamPlanner PlayerPreferences' events in TFT.log for auto re-sync."""
        log_p = find_tft_log_path()
        if not log_p:
            return False
        try:
            size = log_p.stat().st_size
            with log_p.open("rb") as f:
                f.seek(max(0, size - 65536))
                tail = f.read().decode("utf-8", errors="ignore")
            latest_line = ""
            for line in reversed(tail.splitlines()):
                if "Saved TeamPlanner PlayerPreferences" in line:
                    latest_line = line.strip()
                    break
            if latest_line and latest_line != self._last_tp_save_line:
                self._last_tp_save_line = latest_line
                return True
        except Exception:
            pass
        return False

    def get_gameflow_phase(self) -> Optional[str]:
        """Return 'Lobby' | 'Matchmaking' | 'ReadyCheck' | 'ChampSelect' | 'InProgress' | 'WaitingForStats' | None."""
        self._find_lockfiles()
        st_phase: Optional[str] = None
        if self.is_tft_standalone_running():
            st_phase = self.read_tft_log_phase()
            if st_phase and st_phase not in ("None", "Lobby"):
                self.last_phase = st_phase
                return st_phase

        with self._lock:
            lcu_port, lcu_password = self._lcu_port, self._lcu_password
        lcu_phase: Optional[str] = None
        if lcu_port and lcu_password:
            res = self._local_request(lcu_port, lcu_password, "GET", "/lol-gameflow/v1/gameflow-phase", 1.5)
            if isinstance(res, str):
                lcu_phase = res

        if lcu_phase and lcu_phase not in ("None", "Lobby"):
            self.last_phase = lcu_phase
            return lcu_phase

        if st_phase is not None:
            self.last_phase = st_phase
            return st_phase

        self.last_phase = lcu_phase
        return lcu_phase

    def get_player_identity(self) -> Tuple[str, str]:
        """Read Riot ID (Name#Tag) & active client label reliably from Riot Client API + TFT.log."""
        self._find_lockfiles()
        with self._lock:
            riot_port, riot_password = self._riot_port, self._riot_password

        if self.is_tft_standalone_running():
            client = "TFT Standalone"
        elif is_league_client_running():
            client = "LMHT Client"
        elif riot_port:
            client = "Riot Client"
        else:
            client = ""

        if not client:
            self.riot_id = ""
            self.puuid = ""
            return "", ""

        if riot_port and riot_password:
            # 1) Verified active Riot Client alias endpoint
            alias = self._local_request(
                riot_port, riot_password, "GET", "/player-account/aliases/v1/active", 1.5
            )
            if isinstance(alias, dict) and alias.get("game_name"):
                gn = str(alias["game_name"]).strip()
                tl = str(alias.get("tag_line") or "").strip()
                self.riot_id = f"{gn}#{tl}" if tl else gn

            # 2) Verified RSO userinfo endpoint (provides both acct & PUUID)
            uinfo = self._local_request(
                riot_port, riot_password, "GET", "/rso-auth/v1/authorization/userinfo", 1.5
            )
            if isinstance(uinfo, dict):
                raw_inner = uinfo.get("userInfo")
                if isinstance(raw_inner, str):
                    try:
                        inner = json.loads(raw_inner)
                    except (ValueError, TypeError):
                        inner = {}
                else:
                    inner = raw_inner if isinstance(raw_inner, dict) else {}
                if isinstance(inner, dict):
                    if inner.get("sub"):
                        self.puuid = str(inner["sub"])
                    acct = inner.get("acct") or {}
                    if not self.riot_id and acct.get("game_name"):
                        gn = str(acct["game_name"]).strip()
                        tl = str(acct.get("tag_line") or "").strip()
                        self.riot_id = f"{gn}#{tl}" if tl else gn

        # 3) Fallback: parse Riot ID & PUUID from bounded TFT.log head with 20s cache backoff
        if not self.riot_id or not self.puuid:
            now = time.monotonic()
            if (now - self._last_id_log_scan_ts) >= 20.0:
                self._last_id_log_scan_ts = now
                log_p = find_tft_log_path()
                if log_p:
                    try:
                        with log_p.open("rb") as f:
                            txt = f.read(65536).decode("utf-8", errors="ignore")
                        if not self.riot_id:
                            m = re.search(r'"game_name"\s*:\s*"([^"]+)"[^}]{0,120}"tag_line"\s*:\s*"([^"]+)"', txt)
                            if m:
                                self.riot_id = f"{m.group(1)}#{m.group(2)}"
                        if not self.puuid:
                            mp = re.search(r'puuid\\?"\s*:\s*\\?"([0-9a-fA-F-]{32,40})\\?"', txt)
                            if mp and mp.group(1) != "00000000-0000-0000-0000-000000000000":
                                self.puuid = mp.group(1)
                    except Exception:
                        pass

        return self.riot_id, client

    def accept_ready_check_lcu(self) -> bool:
        """Accept Ready Check via LCU local API."""
        self._find_lockfiles()
        with self._lock:
            lcu_port, lcu_password = self._lcu_port, self._lcu_password
        if lcu_port and lcu_password:
            res = self._local_request(
                lcu_port,
                lcu_password,
                "POST",
                "/lol-matchmaking/v1/ready-check/accept",
                2.0,
            )
            return res is not None
        return False

    def sync_ingame_team_plans(self, custom_yaml_path: str = "") -> List[MetaComp]:
        """Read Team Planner comps from TFT Standalone Riot Client API or TFTTeamPlansPreferences.yaml."""
        teams: List[MetaComp] = []
        self._find_lockfiles()
        with self._lock:
            riot_port, riot_password = self._riot_port, self._riot_password

        # 1) Verified TFT Standalone & League Client local player-preferences API endpoints
        if riot_port and riot_password:
            endpoints = [
                "/player-preferences/v1/data-json/productId/teamfighttactics/type/TFTU.TeamPlannerPreferences",
                "/player-preferences/v1/data-json/productId/league_of_legends/type/TFTTeamPlansPreferences",
                "/player-preferences/v1/data-json/TFTU.TeamPlannerPreferences",
            ]
            for ep in endpoints:
                data = self._local_request(riot_port, riot_password, "GET", ep, 2.0)
                if isinstance(data, dict) and data:
                    parsed = self._parse_team_planner_dict(data, source="riot_ingame")
                    if parsed:
                        teams.extend(parsed)
                        break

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

        # Deduplicate across Riot Client API & YAML fallback, prioritizing 'riot_ingame'
        deduped: Dict[Tuple[str, Tuple[str, ...]], MetaComp] = {}
        order: List[Tuple[str, Tuple[str, ...]]] = []
        for comp in teams:
            key = (comp.title.strip().lower(), tuple(sorted(comp.champs)))
            existing = deduped.get(key)
            if existing is None:
                deduped[key] = comp
                order.append(key)
            elif existing.source != "riot_ingame" and comp.source == "riot_ingame":
                deduped[key] = comp

        return [deduped[k] for k in order]

    def _parse_team_planner_dict(self, data: Dict[str, Any], source: str) -> List[MetaComp]:
        out: List[MetaComp] = []
        plans: List[Dict[str, Any]] = []

        def _collect_plans(node: Any) -> None:
            if isinstance(node, dict):
                for key in ("teams", "teamPlans", "plans"):
                    val = node.get(key)
                    if isinstance(val, list):
                        plans.extend(x for x in val if isinstance(x, dict))
                for v in node.values():
                    if isinstance(v, (dict, list)):
                        _collect_plans(v)
            elif isinstance(node, list):
                for item in node:
                    if isinstance(item, dict) and any(k in item for k in ("units", "champions", "championIds", "characters")):
                        plans.append(item)

        _collect_plans(data)

        seen_keys: set[Tuple[str, Tuple[str, ...]]] = set()
        for idx, p in enumerate(plans):
            title = str(p.get("name") or p.get("title") or f"Đội hình #{idx + 1}").strip()
            raw_units = p.get("units") or p.get("champions") or p.get("championIds") or p.get("characters") or []
            champs: List[str] = []
            for u in raw_units:
                if isinstance(u, dict):
                    uid = u.get("characterId") or u.get("championId") or u.get("character_id") or u.get("id") or ""
                else:
                    uid = str(u)
                ck = normalize_champ_key(uid)
                if ck and ck not in champs:
                    champs.append(ck)
            dedup_key = (title.lower(), tuple(champs))
            if champs and dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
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

    def read_game_display_settings(self) -> Dict[str, Any]:
        """Read resolution & display mode (0=Exclusive Fullscreen, 1=Borderless, 2=Windowed) from TFT/LoL config."""
        gus = Path(os.environ.get("LOCALAPPDATA", "")) / "TFT" / "Saved" / "Config" / "WindowsClient" / "GameUserSettings.ini"
        if gus.exists():
            try:
                txt = gus.read_text(encoding="utf-8", errors="ignore")
                w = re.search(r"^ResolutionSizeX\s*=\s*(\d+)", txt, flags=re.M)
                h = re.search(r"^ResolutionSizeY\s*=\s*(\d+)", txt, flags=re.M)
                fm = re.search(r"^FullscreenMode\s*=\s*(\d+)", txt, flags=re.M)
                mode_num = int(fm.group(1)) if fm else 1
                mode_label = {0: "Fullscreen (Độc quyền)", 1: "Không viền (Borderless)", 2: "Cửa sổ (Windowed)"}.get(
                    mode_num, "Không viền"
                )
                return {
                    "resolution": f"{w.group(1)}x{h.group(1)}" if (w and h) else None,
                    "fullscreen_mode": mode_num,
                    "mode_label": mode_label,
                    "overlay_compatible": mode_num != 0,
                    "source": "TFT Standalone",
                }
            except Exception:
                pass

        for drive in ("C:", "D:", "E:"):
            cfg = Path(drive) / "Riot Games" / "League of Legends" / "Config" / "game.cfg"
            if cfg.exists():
                try:
                    txt = cfg.read_text(encoding="utf-8", errors="ignore")
                    w = re.search(r"(?m)^Width\s*=\s*(\d+)", txt)
                    h = re.search(r"(?m)^Height\s*=\s*(\d+)", txt)
                    wm = re.search(r"(?m)^WindowMode\s*=\s*(\d+)", txt)
                    mode_num = int(wm.group(1)) if wm else 2
                    return {
                        "resolution": f"{w.group(1)}x{h.group(1)}" if (w and h) else None,
                        "fullscreen_mode": mode_num,
                        "mode_label": {0: "Fullscreen", 1: "Windowed", 2: "Borderless"}.get(mode_num, "Borderless"),
                        "overlay_compatible": mode_num != 0,
                        "source": "LMHT Client",
                    }
                except Exception:
                    pass
        return {"resolution": None, "fullscreen_mode": 1, "mode_label": "Không rõ", "overlay_compatible": True, "source": ""}

    def read_game_resolution(self) -> Optional[str]:
        return self.read_game_display_settings().get("resolution")
