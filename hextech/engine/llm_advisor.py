"""Hybrid Local LLM Strategic Advisor (Qwen3-0.6B via llama-cpp-python / llama-server / Ollama) + Anti-Hallucination Validator."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from ..config import MODELS_DIR, ensure_dirs
from ..data.game_constants import normalize_champ_key
from .game_state import TFTGameStateTracker

SYSTEM_PROMPT_VI = (
    "Bạn là huấn luyện viên TFT (Đấu Trường Chân Lý) Mùa 19 bậc Thách Đấu. "
    "Đọc trạng thái vòng chuẩn bị và trả về DUY NHẤT 1 JSON hợp lệ (không giải thích thừa):\n"
    '{"action":"save|level|roll","buy":[],"carry":"","sell":[],"in":[],"out":[],"items":{},"mirror_side":false,"note":""}\n'
    "Quy tắc vàng:\n"
    "- Giữ mốc lãi 50 vàng (trừ khi lên cấp 4 ở 2-1, cấp 5 ở 2-5, cấp 6 ở 3-2, cấp 7 ở 3-5, cấp 8 ở 4-2, hoặc máu <= 30 cần roll cứu máu).\n"
    "- action: 'save' (giữ tiền), 'level' (mua XP), 'roll' (đổi shop).\n"
    "- buy: CHỈ ghi tên tướng đang có trong Shop nên mua.\n"
    "- sell: CHỈ ghi tên tướng đang có ở Hàng chờ ngoài đội hình mục tiêu.\n"
    "- in: tên tướng ở Hàng chờ nên đưa lên sân; out: tên tướng yếu trên sân nên thay ra.\n"
    "- mirror_side: true nếu nên lật cánh đội hình để né Carry/AoE địch.\n"
    "- Không bịa tên tướng không có trong dữ liệu đầu vào."
)


def _decode_first_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Strip markdown fences and decode the first valid JSON object using JSONDecoder.raw_decode."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.I).replace("```", "").strip()
    decoder = json.JSONDecoder()
    pos = 0
    n = len(cleaned)
    while pos < n:
        idx = cleaned.find("{", pos)
        if idx < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        pos = idx + 1
    return None


def extract_first_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strip complete/unclosed <think> blocks and markdown fences, then extract the first valid JSON dict via raw_decode."""
    if not raw_text:
        return None
    text = str(raw_text)
    candidates: List[str] = []

    # 1) If </think> exists, prefer the slice after the last </think>
    close_matches = list(re.finditer(r"</think>", text, flags=re.I))
    if close_matches:
        after_last_close = text[close_matches[-1].end() :]
        after_clean = re.split(r"<think>", after_last_close, maxsplit=1, flags=re.I)[0]
        if after_clean.strip():
            candidates.append(after_clean)

    # 2) Strip all complete <think>...</think> blocks
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)

    # 3) Handle unclosed <think>: check before <think> first, then after <think>
    open_match = re.search(r"<think>", stripped, flags=re.I)
    if open_match is not None:
        before = stripped[: open_match.start()]
        after = stripped[open_match.end() :]
        if before.strip():
            candidates.append(before)
        if after.strip():
            candidates.append(after)
    elif stripped.strip():
        candidates.append(stripped)

    for cand in candidates:
        obj = _decode_first_json_dict(cand)
        if obj is not None:
            return obj
    return None


def _as_str_list(val: Any) -> List[str]:
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _dedupe_normalized(raw_items: List[str], allowed: set[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        ck = normalize_champ_key(item)
        if ck and ck in allowed and ck not in seen:
            seen.add(ck)
            out.append(ck)
    return out


def validate_round_plan(plan: Dict[str, Any], state_dict: Dict[str, Any], db: Any = None) -> Dict[str, Any]:
    """Anti-hallucination guard for small 0.6B models: keep ONLY actions referencing real units/items in the match."""
    board_keys = {
        normalize_champ_key(str(u.get("key") or ""))
        for u in (state_dict.get("board") or {}).values()
        if isinstance(u, dict) and u.get("key")
    }
    board_keys.discard("")
    bench_keys = {
        normalize_champ_key(str(u.get("key") or ""))
        for u in (state_dict.get("bench") or {}).values()
        if isinstance(u, dict) and u.get("key")
    }
    bench_keys.discard("")
    shop_keys = {
        normalize_champ_key(str(s or ""))
        for s in (state_dict.get("shop") or [])
        if s
    }
    shop_keys.discard("")
    all_owned = board_keys | bench_keys

    db_champ_keys: set[str] = set()
    if db is not None:
        raw_champs = getattr(db, "champions", None)
        if isinstance(raw_champs, dict):
            db_champ_keys = {normalize_champ_key(str(k)) for k in raw_champs.keys() if k}
            db_champ_keys.discard("")
    valid_buy_keys = shop_keys | db_champ_keys

    action = str(plan.get("action") or "save").lower().strip()
    if action not in ("save", "level", "roll"):
        action = "save"

    buy = _dedupe_normalized(_as_str_list(plan.get("buy")), valid_buy_keys)
    sell = _dedupe_normalized(_as_str_list(plan.get("sell")), bench_keys)
    units_in = _dedupe_normalized(_as_str_list(plan.get("in")), bench_keys)
    units_out = _dedupe_normalized(_as_str_list(plan.get("out")), board_keys)
    carry = normalize_champ_key(str(plan.get("carry") or ""))
    if carry and carry not in all_owned:
        carry = ""

    raw_items = plan.get("items") or {}
    clean_items: Dict[str, List[str]] = {}
    if isinstance(raw_items, dict):
        for uk, ilist in raw_items.items():
            ukl = normalize_champ_key(str(uk))
            if ukl and ukl in all_owned and isinstance(ilist, list):
                clean_items[ukl] = [str(it) for it in ilist[:3]]

    raw_mirror = plan.get("mirror_side", False)
    if isinstance(raw_mirror, str):
        mirror_side = raw_mirror.strip().lower() in ("true", "1", "yes")
    else:
        mirror_side = bool(raw_mirror)

    return {
        "action": action,
        "buy": buy,
        "carry": carry,
        "sell": sell,
        "in": units_in,
        "out": units_out,
        "items": clean_items,
        "mirror_side": mirror_side,
        "note": str(plan.get("note") or "")[:140],
    }


class QwenLLMAdvisor:
    """Async non-blocking local Qwen3-0.6B / Ollama strategic advisor (max 1 req / 6s)."""

    def __init__(self, log_cb: Optional[Callable[[str], None]] = None, db: Any = None) -> None:
        ensure_dirs()
        self._lock = threading.RLock()
        self.log_cb = log_cb or (lambda _msg: None)
        self.db = db
        self.enabled: bool = False
        self.backend: str = "none"  # 'llama_cpp' | 'llama_server' | 'ollama' | 'none'
        self.model_name: str = ""
        self.server_port: int = 8787
        self.ollama_url: str = "http://127.0.0.1:11434"
        self.last_plan: Optional[Dict[str, Any]] = None
        self.last_latency_ms: int = 0
        self._last_req_ts: float = 0.0
        self._busy: bool = False
        self._llama_inst = None
        self._server_proc: Optional[subprocess.Popen] = None

    def get_plan_copy(self) -> Optional[Dict[str, Any]]:
        """Return a thread-safe deep-enough copy of the latest validated round plan."""
        with self._lock:
            if not isinstance(self.last_plan, dict):
                return None
            return {
                k: (
                    {ik: list(iv) for ik, iv in v.items()} if isinstance(v, dict)
                    else list(v) if isinstance(v, list)
                    else v
                )
                for k, v in self.last_plan.items()
            }

    def clear_plan(self) -> None:
        """Thread-safely discard any cached round plan."""
        with self._lock:
            self.last_plan = None

    def clear_mirror_side(self) -> None:
        """Thread-safely clear mirror_side on the cached plan after executing a board flip."""
        with self._lock:
            if isinstance(self.last_plan, dict):
                self.last_plan["mirror_side"] = False

    def find_best_gguf(self) -> Optional[Path]:
        ggufs = list(MODELS_DIR.glob("*.gguf"))
        if not ggufs:
            return None
        ggufs.sort(key=lambda p: (0 if "tft" in p.name.lower() else (1 if "qwen3" in p.name.lower() else 2), p.name))
        return ggufs[0]

    def initialize(self) -> Tuple[bool, str]:
        """Auto-select fastest available local backend: llama-cpp-python -> llama-server -> Ollama."""
        gguf = self.find_best_gguf()

        # 1) llama-cpp-python direct
        if gguf is not None:
            try:
                from llama_cpp import Llama  # type: ignore

                inst = Llama(model_path=str(gguf), n_ctx=2048, n_threads=4, verbose=False)
                with self._lock:
                    self._llama_inst = inst
                    self.backend = "llama_cpp"
                    self.model_name = gguf.name
                self.log_cb(f"🧠 [Qwen3 AI] Đã nạp {gguf.name} (llama-cpp-python)")
                return True, f"llama-cpp-python ({gguf.name})"
            except Exception:
                pass

        # 2) Existing local llama-server on port 8787
        try:
            r = requests.get(f"http://127.0.0.1:{self.server_port}/health", timeout=1.2)
            if r.status_code == 200:
                with self._lock:
                    self.backend = "llama_server"
                    self.model_name = gguf.name if gguf else "llama-server"
                self.log_cb(f"🧠 [Qwen3 AI] Đã kết nối llama-server cục bộ (cổng {self.server_port})")
                return True, f"llama-server:{self.server_port}"
        except Exception:
            pass

        # 2b) Launch local llama-server.exe if present in models/
        srv_exe = MODELS_DIR / "llama-server.exe"
        if srv_exe.exists() and gguf is not None:
            try:
                proc = subprocess.Popen(
                    [str(srv_exe), "-m", str(gguf), "--port", str(self.server_port), "-c", "2048"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=0x08000000,  # CREATE_NO_WINDOW
                )
                with self._lock:
                    old_proc = self._server_proc
                    self._server_proc = proc
                if old_proc is not None and old_proc is not proc:
                    self._terminate_proc(old_proc)
                deadline = time.monotonic() + 8.0
                ready = False
                health_url = f"http://127.0.0.1:{self.server_port}/health"
                while time.monotonic() < deadline:
                    with self._lock:
                        cur_proc = self._server_proc
                    if cur_proc is None or cur_proc.poll() is not None:
                        break
                    try:
                        r = requests.get(health_url, timeout=0.5)
                        if r.status_code == 200:
                            ready = True
                            break
                    except Exception:
                        pass
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    time.sleep(min(0.25, rem))
                if ready:
                    with self._lock:
                        still_current = self._server_proc is proc
                        if still_current:
                            self.backend = "llama_server"
                            self.model_name = gguf.name
                    if still_current:
                        self.log_cb(f"🧠 [Qwen3 AI] Đã khởi chạy {gguf.name} trên llama-server cục bộ!")
                        return True, f"llama-server ({gguf.name})"
                self.shutdown()
            except Exception:
                self.shutdown()

        # 3) Local Ollama (127.0.0.1:11434)
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            if r.status_code == 200:
                models = (r.json() or {}).get("models") or []
                if models:
                    picked = next((m["name"] for m in models if "qwen" in m.get("name", "").lower()), models[0]["name"])
                    with self._lock:
                        self.backend = "ollama"
                        self.model_name = picked
                    self.log_cb(f"🧠 [Qwen3 AI] Đã kết nối Ollama cục bộ ({picked})")
                    return True, f"Ollama ({picked})"
        except Exception:
            pass

        with self._lock:
            self.backend = "none"
        return False, "Chưa thấy model .gguf trong models/ hoặc Ollama cục bộ (chạy thuần Rule + MetaTFT)."

    def query_sync(self, state_tracker: TFTGameStateTracker) -> Optional[Dict[str, Any]]:
        with self._lock:
            backend = self.backend
            llama_inst = self._llama_inst
            model_name = self.model_name
        if backend == "none":
            return None
        prompt = state_tracker.build_vietnamese_round_prompt()
        state_dict = state_tracker.to_dict()
        t0 = time.perf_counter()
        raw_text = ""

        try:
            if backend == "llama_cpp" and llama_inst is not None:
                resp = llama_inst.create_chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT_VI},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=220,
                    temperature=0.2,
                )
                choices = (resp or {}).get("choices") or []
                if choices and isinstance(choices[0], dict):
                    raw_text = str((choices[0].get("message") or {}).get("content") or "")
            elif backend == "llama_server":
                url = f"http://127.0.0.1:{self.server_port}/v1/chat/completions"
                base_payload: Dict[str, Any] = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_VI},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 220,
                    "temperature": 0.2,
                }
                qwen_payload = dict(base_payload)
                qwen_payload["chat_template_kwargs"] = {"enable_thinking": False}
                r = requests.post(url, json=qwen_payload, timeout=(2.0, 6.0))
                if r.status_code in (400, 422):
                    # Graceful retry without chat_template_kwargs on servers that reject unknown params
                    r = requests.post(url, json=base_payload, timeout=(2.0, 6.0))
                if r.status_code == 200:
                    body = r.json() or {}
                    choices = body.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        raw_text = str((choices[0].get("message") or {}).get("content") or "")
            elif backend == "ollama":
                r = requests.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": model_name,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT_VI},
                            {"role": "user", "content": prompt},
                        ],
                        "options": {"temperature": 0.2, "num_predict": 220},
                    },
                    timeout=(2.0, 8.0),
                )
                if r.status_code == 200:
                    body = r.json() or {}
                    raw_text = str((body.get("message") or {}).get("content") or "")
        except Exception:
            return None

        parsed = extract_first_json(raw_text)
        if not parsed:
            return None
        validated = validate_round_plan(parsed, state_dict, db=self.db)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        with self._lock:
            self.last_latency_ms = latency_ms
            self.last_plan = validated
        return validated

    def request_plan_async(
        self,
        state_tracker: TFTGameStateTracker,
        on_done: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> bool:
        """Non-blocking background inference (rate-limited to >= 6s between requests)."""
        with self._lock:
            if not self.enabled or self.backend == "none" or self._busy:
                return False
            now = time.time()
            if now - self._last_req_ts < 6.0:
                return False
            self._last_req_ts = now
            self._busy = True

        def _worker() -> None:
            try:
                plan = self.query_sync(state_tracker)
                if plan and on_done:
                    on_done(plan)
            except Exception:
                pass
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1)
                except Exception:
                    pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            proc = self._server_proc
            self._server_proc = None
            self._llama_inst = None
            self.backend = "none"
        if proc is not None:
            self._terminate_proc(proc)
