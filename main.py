"""Hextech TFT — Application Entry Point."""

from __future__ import annotations

import ctypes
import os
import sys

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


def main() -> int:
    ensure_dirs()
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


if __name__ == "__main__":
    raise SystemExit(main())
