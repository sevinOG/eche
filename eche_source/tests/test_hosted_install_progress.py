"""Managed backend card shows host install progress and version info (hosted mode)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication


def test_managed_backend_card_progress():
    _app = QApplication.instance() or QApplication([])
    from gui.hosted import HostAdapter
    from gui.widgets.settingswindow import SettingsWindow

    calls = []
    host = HostAdapter(
        install_backend=lambda: None,
        update_backend=lambda: None,
        stop_and_update_backend=lambda: calls.append("stop_and_update"),
        rollback_backend=lambda: None,
    )
    win = SettingsWindow(host=host)
    assert win.install_progress.isHidden()
    assert win.stop_and_update_btn.isHidden()
    win.set_install_status({"phase": "running", "line": "Downloading… 40%", "percent": 40})
    assert not win.install_progress.isHidden()
    assert win.install_progress.value() == 40
    assert not win.update_btn.isEnabled()
    assert win.install_status.text() == "Downloading… 40%"
    win.set_install_status({"phase": "running", "line": "Installing packages…", "percent": None})
    assert win.install_progress.maximum() == 0
    win.set_install_status({"phase": "failed", "error": "Stop Eche before updating."})
    assert win.update_btn.isEnabled()
    assert win.install_status.text() == "Stop Eche before updating."
    assert not win.stop_and_update_btn.isHidden()
    win.stop_and_update_btn.click()
    assert calls == ["stop_and_update"]
    win.set_version_info(active="81bff26f78e8", rollback="c5764b66e82e", installed=True)
    assert win.version_label.text() == "Installed: 81bff26f78e8"
    assert win.rollback_label.text() == "Previous version: c5764b66e82e"
    win.set_install_status({"phase": "running", "line": "Swapping in…"})
    assert win.stop_and_update_btn.isHidden()
    win.set_version_info(active="81bff26f78e8", rollback="", installed=True)
    assert not win.rollback_btn.isEnabled()
    win.set_version_info(active="", rollback="", installed=True)
    assert win.version_label.text() == "Installed"
    win.set_version_info(active="", rollback="", installed=False)
    assert win.version_label.text() == "Installed: not installed"
    win.set_install_status({"phase": "finished", "line": "Eche is already up to date (81bff26).", "outcome": "current"})
    assert win.update_btn.isEnabled()
    assert win.install_progress.isHidden()
    win.deleteLater()
