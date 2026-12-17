"""Procedural Hextech-style UI sound effects (hover / select / deselect)."""

from __future__ import annotations

import math
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Dict

from .config import SOUNDS_DIR, ensure_dirs

try:
    import winsound
except Exception:
    winsound = None


def _write_tone_wav(path: Path, notes: list[tuple[float, float, float]], sample_rate: int = 22050) -> None:
    """Synthesize a clean soft sine-chime WAV file."""
    samples: list[int] = []
    for freq, dur_s, amp in notes:
        n = int(sample_rate * dur_s)
        for i in range(n):
            t = i / sample_rate
            env = math.sin(math.pi * (i / max(1, n))) ** 1.4
            val = math.sin(2 * math.pi * freq * t) * 0.72 + math.sin(2 * math.pi * freq * 2.0 * t) * 0.28
            samples.append(max(-32767, min(32767, int(val * env * amp * 32767))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


class SoundManager:
    """Lightweight non-blocking UI sound cue manager."""

    def __init__(self, enabled: bool = True, dnd_muted: bool = False) -> None:
        self.enabled = enabled
        self.dnd_muted: bool = bool(dnd_muted)
        self._last_play_ts: Dict[str, float] = {}
        ensure_dirs()
        self._paths = {
            "hover": SOUNDS_DIR / "hover.wav",
            "select": SOUNDS_DIR / "select.wav",
            "deselect": SOUNDS_DIR / "deselect.wav",
        }
        self._ensure_assets()

    def _ensure_assets(self) -> None:
        specs = {
            "hover": [(880.0, 0.035, 0.14)],
            "select": [(587.33, 0.045, 0.24), (880.0, 0.065, 0.28)],
            "deselect": [(523.25, 0.045, 0.22), (392.0, 0.065, 0.20)],
        }
        for name, notes in specs.items():
            p = self._paths[name]
            if not p.exists():
                try:
                    _write_tone_wav(p, notes)
                except Exception:
                    pass

    def play(self, cue: str) -> None:
        if self.dnd_muted or not self.enabled or winsound is None:
            return
        p = self._paths.get(cue)
        if not p or not p.exists():
            return
        now = time.monotonic()
        if cue == "hover":
            last_ts = self._last_play_ts.get(cue)
            if last_ts is not None and (now - last_ts) < 0.045:
                return
        self._last_play_ts[cue] = now

        def _worker() -> None:
            try:
                winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()
