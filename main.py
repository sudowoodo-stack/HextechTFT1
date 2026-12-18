"""Hextech TFT — Application Entry Point."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from hextech.config import DATA_DIR, BotConfig, ensure_dirs
from hextech.data.metatft_sync import MetaTFTDatabase
from hextech.engine.bot_runner import BotRunner
from hextech.theme import LIQUID_GLASS_QSS
from hextech.ui.floating_overlay import FloatingLiquidOverlay
from hextech.ui.hud_overlays import HUDManager
from hextech.ui.main_window import HextechMainWindow

_CRASH_LOG_LOCK = threading.Lock()
_CRASH_LOG_PATH: Path = DATA_DIR / "logs" / "crash.log"
_SINGLE_INSTANCE_MUTEX_NAME = "Local\\HextechTFT_SingleInstance_v1"
_ERROR_ALREADY_EXISTS = 183
_MUTEX_HANDLE: Optional[Any] = None


def _write_crash_traceback(
    source: str,
    exc_type: Any,
    exc_value: Any,
    exc_tb: Any,
    log_path: Optional[Path] = None,
) -> None:
    """Append a timestamped formatted traceback into data/logs/crash.log safely (pythonw-safe)."""
    if exc_type is not None and isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt):
        return
    target = log_path or _CRASH_LOG_PATH
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    entry = f"[{ts}] Unhandled exception ({source}):\n{tb_text}\n"
    try:
        with _CRASH_LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8", errors="replace") as f:
                f.write(entry)
    except Exception:
        pass


def _install_crash_hooks(log_path: Optional[Path] = None) -> None:
    """Install sys.excepthook and threading.excepthook so pythonw.exe crashes are persisted to crash.log."""
    orig_sys_hook = sys.__excepthook__
    orig_thread_hook = getattr(threading, "__excepthook__", None)

    def _sys_hook(exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
        _write_crash_traceback("main", exc_type, exc_value, exc_tb, log_path=log_path)
        if sys.stderr is not None and callable(orig_sys_hook):
            try:
                orig_sys_hook(exc_type, exc_value, exc_tb)
            except Exception:
                pass

    def _thread_hook(args: Any) -> None:
        t_name = getattr(getattr(args, "thread", None), "name", "unknown")
        _write_crash_traceback(
            f"thread:{t_name}",
            getattr(args, "exc_type", None),
            getattr(args, "exc_value", None),
            getattr(args, "exc_traceback", None),
            log_path=log_path,
        )
        if sys.stderr is not None and callable(orig_thread_hook):
            try:
                orig_thread_hook(args)
            except Exception:
                pass

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook


def _acquire_single_instance_mutex(mutex_name: str = _SINGLE_INSTANCE_MUTEX_NAME) -> Tuple[Optional[Any], bool]:
    """Acquire a Windows Named Mutex to prevent duplicate Hextech TFT instances.

    Skipped automatically under offscreen Qt test runs (`QT_QPA_PLATFORM=offscreen`) or non-Windows OS.
    Returns `(handle, already_running)`.
    """
    if sys.platform != "win32":
        return None, False
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return None, False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.CreateMutexW(None, False, mutex_name)
        last_err = ctypes.get_last_error()
        if not handle:
            return None, False
        if last_err == _ERROR_ALREADY_EXISTS:
            try:
                kernel32.CloseHandle(handle)
            except Exception:
                pass
            return None, True
        return handle, False
    except Exception:
        return None, False


def _release_single_instance_mutex(handle: Optional[Any]) -> None:
    if not handle or sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(handle)
    except Exception:
        pass


def _notify_already_running() -> None:
    msg = (
        "Hextech TFT đã đang chạy!\n"
        "Hãy kiểm tra khay hệ thống (System Tray) hoặc thanh tác vụ Windows."
    )
    try:
        if sys.stderr is not None:
            print(f"[HextechTFT] {msg}", file=sys.stderr)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, msg, "Hextech TFT", 0x00000040)
        except Exception:
            pass


def main() -> int:
    global _MUTEX_HANDLE
    ensure_dirs()
    _install_crash_hooks()

    mutex_handle, already_running = _acquire_single_instance_mutex()
    if already_running:
        _notify_already_running()
        return 0
    _MUTEX_HANDLE = mutex_handle

    try:
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HextechTFT.OpenEdition.Set19")
        except Exception:
            pass
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName("Hextech TFT")
        ico_path = DATA_DIR / "hextech_tft.ico"
        if ico_path.exists():
            app.setWindowIcon(QIcon(str(ico_path)))
        app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(LIQUID_GLASS_QSS)

        cfg = BotConfig.load()
        db = MetaTFTDatabase(season=cfg.season, lang=cfg.language)
        runner = BotRunner(cfg, db)

        win = HextechMainWindow(cfg, db, runner)
        hud_manager = HUDManager(cfg, runner)
        floating_overlay = FloatingLiquidOverlay(
            cfg=cfg,
            db=db,
            runner=runner,
            on_open_board=win.open_board_panel,
            on_open_artifacts=win.open_artifact_advisor,
            on_open_quick_settings=win.open_quick_settings,
            on_open_augments=win.open_augment_advisor,
        )
        floating_overlay.comp_selected_signal.connect(win.apply_comp)
        win.attach_overlays(floating_overlay, hud_manager)

        win.show()
        if cfg.dnd_mode:
            floating_overlay.set_foreground_state(False, True, True)
        elif cfg.show_overlay_on_start:
            floating_overlay.show()

        runner.start()
        win.initialize_data_async()

        return app.exec()
    finally:
        _release_single_instance_mutex(mutex_handle)
        _MUTEX_HANDLE = None


if __name__ == "__main__":
    raise SystemExit(main())
