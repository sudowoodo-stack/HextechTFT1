"""Hybrid Local LLM Strategic Advisor (Qwen3-0.6B via llama-cpp-python / llama-server / Ollama) + Anti-Hallucination Validator."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests

from ..config import MODELS_DIR, ensure_dirs
from .game_state import TFTGameStateTracker

SYSTEM_PROMPT_VI = (
    "Bạn là huấn luyện viên TFT (Đấu Trường Chân Lý) Mùa 19 bậc Thách Đấu. "
    "Đọc trạng thái vòng chuẩn bị và trả về DUY NHẤT 1 JSON hợp lệ (không giải thích thừa):\n"
    '{"action":"save|level|roll","carry":"","sell":[],"in":[],"out":[],"items":{},"mirror_side":false,"note":""}\n'
    "Quy tắc vàng:\n"
    "- Giữ mốc lãi 50 vàng (trừ khi lên cấp 4 ở 2-1, cấp 5 ở 2-5, cấp 6 ở 3-2, cấp 7 ở 3-5, cấp 8 ở 4-2, hoặc máu <= 30 cần roll cứu máu).\n"
    "- action: 'save' (giữ tiền), 'level' (mua XP), 'roll' (đổi shop).\n"
    "- sell: CHỈ ghi tên tướng đang có ở Hàng chờ ngoài đội hình mục tiêu.\n"
    "- in: tên tướng ở Hàng chờ nên đưa lên sân; out: tên tướng yếu trên sân nên thay ra.\n"
    "- mirror_side: true nếu nên lật cánh đội hình để né Carry/AoE địch.\n"
    "- Không bịa tên tướng không có trong dữ liệu đầu vào."
)


def extract_first_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Strip <think>...</think> and markdown fences, then extract the first valid JSON object."""
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I)
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.I).replace("```", "").strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : idx + 1])
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
    return None


def validate_round_plan(plan: Dict[str, Any], state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Anti-hallucination guard for small 0.6B models: keep ONLY actions referencing real units/items in the match."""
    board_keys = {u["key"] for u in (state_dict.get("board") or {}).values()}
    bench_keys = {u["key"] for u in (state_dict.get("bench") or {}).values()}
    all_owned = board_keys | bench_keys

    action = str(plan.get("action") or "save").lower().strip()
    if action not in ("save", "level", "roll"):
        action = "save"

    sell = [str(x).lower() for x in (plan.get("sell") or []) if str(x).lower() in bench_keys]
    units_in = [str(x).lower() for x in (plan.get("in") or []) if str(x).lower() in bench_keys]
    units_out = [str(x).lower() for x in (plan.get("out") or []) if str(x).lower() in board_keys]
    carry = str(plan.get("carry") or "").lower().strip()
    if carry and carry not in all_owned:
        carry = ""

    raw_items = plan.get("items") or {}
    clean_items: Dict[str, list] = {}
    if isinstance(raw_items, dict):
        for uk, ilist in raw_items.items():
            ukl = str(uk).lower().strip()
            if ukl in all_owned and isinstance(ilist, list):
                clean_items[ukl] = [str(it) for it in ilist[:3]]

    return {
        "action": action,
        "carry": carry,
        "sell": sell,
        "in": units_in,
        "out": units_out,
        "items": clean_items,
        "mirror_side": bool(plan.get("mirror_side", False)),
        "note": str(plan.get("note") or "")[:140],
    }


class QwenLLMAdvisor:
    """Async non-blocking local Qwen3-0.6B / Ollama strategic advisor (max 1 req / 6s)."""

    def __init__(self, log_cb: Optional[Callable[[str], None]] = None) -> None:
        ensure_dirs()
        self.log_cb = log_cb or (lambda _msg: None)
        self.enabled: bool = False
        self.backend: str = "none"  # 'llama_cpp' | 'llama_server' | 'ollama' | 'none'
        self.model_name: str = ""
        self.server_port: int = 8787
        self.ollama_url: str = "http://127.0.0.1:11434"
        self.last_plan: Optional[Dict[str, Any]] = None
        self.last_latency_ms: int = 0
        self._last_req_ts: float = 0.0
        self._busy = False
        self._llama_inst = None
        self._server_proc: Optional[subprocess.Popen] = None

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

                self._llama_inst = Llama(model_path=str(gguf), n_ctx=2048, n_threads=4, verbose=False)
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
                self._server_proc = subprocess.Popen(
                    [str(srv_exe), "-m", str(gguf), "--port", str(self.server_port), "-c", "2048"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=0x08000000,  # CREATE_NO_WINDOW
                )
                time.sleep(1.5)
                self.backend = "llama_server"
                self.model_name = gguf.name
                self.log_cb(f"🧠 [Qwen3 AI] Đã khởi chạy {gguf.name} trên llama-server cục bộ!")
                return True, f"llama-server ({gguf.name})"
            except Exception:
                pass

        # 3) Local Ollama (127.0.0.1:11434)
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            if r.status_code == 200:
                models = (r.json() or {}).get("models") or []
                if models:
                    picked = next((m["name"] for m in models if "qwen" in m.get("name", "").lower()), models[0]["name"])
                    self.backend = "ollama"
                    self.model_name = picked
                    self.log_cb(f"🧠 [Qwen3 AI] Đã kết nối Ollama cục bộ ({picked})")
                    return True, f"Ollama ({picked})"
        except Exception:
            pass

        self.backend = "none"
        return False, "Chưa thấy model .gguf trong models/ hoặc Ollama cục bộ (chạy thuần Rule + MetaTFT)."

    def query_sync(self, state_tracker: TFTGameStateTracker) -> Optional[Dict[str, Any]]:
        if self.backend == "none":
            return None
        prompt = state_tracker.build_vietnamese_round_prompt()
        state_dict = state_tracker.to_dict()
        t0 = time.perf_counter()
        raw_text = ""

        try:
            if self.backend == "llama_cpp" and self._llama_inst is not None:
                resp = self._llama_inst.create_chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT_VI},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=220,
                    temperature=0.2,
                )
                raw_text = resp["choices"][0]["message"]["content"]
            elif self.backend == "llama_server":
                r = requests.post(
                    f"http://127.0.0.1:{self.server_port}/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT_VI},
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": 220,
                        "temperature": 0.2,
                    },
                    timeout=8.0,
                )
                if r.status_code == 200:
                    raw_text = r.json()["choices"][0]["message"]["content"]
            elif self.backend == "ollama":
                r = requests.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": self.model_name,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT_VI},
                            {"role": "user", "content": prompt},
                        ],
                        "options": {"temperature": 0.2, "num_predict": 220},
                    },
                    timeout=10.0,
                )
                if r.status_code == 200:
                    raw_text = (r.json().get("message") or {}).get("content", "")
        except Exception:
            return None

        parsed = extract_first_json(raw_text)
        if not parsed:
            return None
        validated = validate_round_plan(parsed, state_dict)
        self.last_latency_ms = int((time.perf_counter() - t0) * 1000)
        self.last_plan = validated
        return validated

    def request_plan_async(self, state_tracker: TFTGameStateTracker, on_done: Optional[Callable[[Dict[str, Any]], None]] = None) -> bool:
        """Non-blocking background inference (rate-limited to >= 6s between requests)."""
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
            finally:
                self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def shutdown(self) -> None:
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=2)
            except Exception:
                pass
            self._server_proc = None
