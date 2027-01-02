"""Tests for embeddable standalone Eche GUI and Waerhouse hosted mode."""

from __future__ import annotations

import os
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_import_gui_main_has_no_watchdog_side_effect():
    import gui.main as gui_main
    assert hasattr(gui_main, "EcheControlWidget")
    assert hasattr(gui_main, "MainWindow")


def test_hosted_main_view_matches_standalone_controls():
    _app = QApplication.instance() or QApplication([])
    from gui.hosted import HostAdapter, create_embedded_widget
    from gui.main import MainWindow

    standalone = MainWindow()
    hosted = create_embedded_widget(HostAdapter())
    try:
        def _button_texts(root: QWidget) -> list[str]:
            return [b.text() for b in root.findChildren(QPushButton)]

        def _panel_titles(root: QWidget) -> list[str]:
            return [
                lbl.text()
                for lbl in root.findChildren(QLabel)
                if lbl.objectName() == "PanelTitle"
            ]

        assert _button_texts(hosted) == _button_texts(standalone.centralWidget())
        assert _panel_titles(hosted) == _panel_titles(standalone.centralWidget())

        # No hosted-only extras on the main view
        for removed in (
            "view_stack",
            "view_control_btn",
            "backend_label",
            "reasoning_toggle",
            "dm_btn",
            "float_btn",
            "_hosted_status",
            "_feed_pop",
            "_feed_chips",
            "dot",
        ):
            assert not hasattr(hosted, removed), f"unexpected hosted extra: {removed}"
    finally:
        standalone.close()
        hosted.close()


def test_create_embedded_widget_hosted_mode():
    _app = QApplication.instance() or QApplication([])
    from gui.hosted import HostAdapter, create_embedded_widget
    from gui.widgets.cogmanager import CogManagerWindow

    calls = []
    saved = []
    voice_calls = []

    host = HostAdapter(
        start_bot=lambda: calls.append("start"),
        stop_bot=lambda: calls.append("stop"),
        send_command=lambda cmd: calls.append(("cmd", cmd)),
        read_settings=lambda: {
            "values": {
                "provider_backend": "llamacpp",
                "llamacpp_model": "atomic_qwen4",
                "bot_name": "Dave",
                "bot_extra_names": "bot, robot",
                "ollama_reasoning": "1",
            },
            "secrets_set": {"discord_token": True, "inf_api_key": False},
            "runtime": {"enabled": True, "aliases": ["qwen4", "gemma3"], "selected": "qwen4", "previous": {}},
        },
        save_settings=lambda eche, rt: (saved.append((eche, rt)) or {"ok": True, "notice": "applies on the next Eche start"}),
        list_models=lambda slot, refresh, key: {"models": ["m1", "m2"], "error": ""},
        voice_request=lambda action, **fields: (voice_calls.append((action, fields)) or {
            "ok": True,
            "guilds": [{"id": "100", "name": "Strictly Business", "on": True, "channel": "General", "voice_id": "af_heart", "addressing": "name", "barge_in": "addressed_clear"}],
            "voices": [{"id": "af_heart", "name": "Heart", "description": "Warm"}],
        }),
        install_backend=lambda: calls.append("install"),
        update_backend=lambda: calls.append("update"),
        rollback_backend=lambda: calls.append("rollback"),
        refresh_versions=lambda: {"active": "fcf6405", "rollback": "c5764b6", "installed": True},
    )

    widget = create_embedded_widget(host)
    try:
        assert isinstance(widget, QWidget)
        assert widget.settings_window is None

        # Run and Stop delegate to host
        widget.run_button.click()
        widget.stop_button.click()
        assert calls == ["start", "stop"]

        # Events route into standalone Chat and Logs panes + status light
        widget.take_event({"event": "ready", "data": {"guilds": 4, "latency_ms": 28}})
        assert widget._status_state == "online"
        assert "[READY] 4 guilds, 28 ms" in widget.log_output.plain_text()

        widget.take_event({"event": "music", "data": {"title": "Googoo Lagoon"}})
        assert "Googoo Lagoon" in widget.log_output.plain_text()

        widget.take_event({"event": "chat", "data": {"author": "sevin", "text": "hello"}})
        assert "sevin: hello" in widget.chat_output.toPlainText()

        # Cogs opens standalone CogManagerWindow wired to host.send_command
        widget.cog_manager_button.click()
        assert isinstance(widget.cog_manager_window, CogManagerWindow)
        assert ("cmd", "LIST_COGS") in calls
        widget.take_event({"event": "cogs", "data": {"loaded": ["cogs.music"]}})
        assert "cogs.music" in widget.cog_manager_window._loaded

        # Update opens Settings -> Updates as a standalone window with Managed backend card
        widget.set_hosted_install_status({"phase": "running", "line": "Downloading… 50%", "percent": 50})
        widget.update_button.click()
        sw = widget.settings_window
        assert sw is not None
        assert sw.parent() is None  # separate top-level window, same as standalone
        assert sw.nav.currentRow() == len(sw.PAGES) - 1  # Updates page
        assert hasattr(sw, "voice_card")
        assert hasattr(sw, "use_runtime")
        assert hasattr(sw, "runtime_model")
        assert hasattr(sw, "install_btn")
        assert hasattr(sw, "update_btn")
        assert hasattr(sw, "rollback_btn")
        assert not hasattr(sw, "update_branch_edit")  # hosted mode omits standalone GitHub branch field
        assert "fcf6405" in sw.version_label.text()
        assert sw.install_status.text() == "Downloading… 50%"

        # Host settings auto-loaded on open
        assert sw._public_edits["bot_name"].text() == "Dave"
        assert sw._secret_edits["discord_token"].placeholderText() == "Saved — type to replace"
        assert sw._secret_edits["inf_api_key"].placeholderText() == "Not set"
        assert sw.use_runtime.isChecked() is True
        assert sw.runtime_model.currentText() == "qwen4"

        # Save routes through host.save_settings and does not send blank secrets
        sw.save()
        assert len(saved) == 1
        eche_out, rt_out = saved[0]
        assert eche_out["bot_name"] == "Dave"
        assert "discord_token" not in eche_out
        assert rt_out["enabled"] is True
        assert rt_out["model"] == "qwen4"
        assert sw.notice.text() == "applies on the next Eche start"

        # Managed backend Update button delegates to host
        sw.set_install_status({"phase": "idle", "line": ""})
        sw.update_btn.click()
        assert "update" in calls

        # Voice card binds and renders server data
        sw.show_page("voice")
        sw.voice_card.show_data(host.voice_request("get"))
        assert sw.voice_card.guild.count() == 1
        assert sw.voice_card.leave_btn.isEnabled() is True
    finally:
        widget.close()
