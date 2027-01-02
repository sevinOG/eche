"""Tests for embeddable standalone Eche GUI and Waerhouse hosted mode."""

from __future__ import annotations

import os
import pytest
from PySide6.QtWidgets import QApplication, QWidget

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_import_gui_main_has_no_watchdog_side_effect():
    import gui.main as gui_main
    assert hasattr(gui_main, "EcheControlWidget")
    assert hasattr(gui_main, "MainWindow")


def test_create_embedded_widget_hosted_mode():
    _app = QApplication.instance() or QApplication([])
    from gui.hosted import HostAdapter, create_embedded_widget

    calls = []
    saved = []
    voice_calls = []

    host = HostAdapter(
        start_bot=lambda: calls.append("start"),
        stop_bot=lambda: calls.append("stop"),
        send_command=lambda cmd: calls.append(("cmd", cmd)),
        open_dm=lambda: calls.append("dm"),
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
    )

    widget = create_embedded_widget(host)
    assert isinstance(widget, QWidget)
    assert widget.view_stack is not None
    assert widget.settings_window is not None
    assert widget.settings_form is widget.settings_window

    # Run / Stop / Update / DM delegate to host
    widget.run_button.click()
    widget.stop_button.click()
    widget.update_button.click()
    widget.dm_btn.click()
    assert calls == ["start", "stop", "update", "dm"]

    # Events update hosted status strip, chat, and feed
    widget.take_event({"event": "ready", "data": {"guilds": 4, "latency_ms": 28}})
    assert widget._hosted_status.ready_label.text() == "Ready: online"
    assert widget._hosted_status.guilds_label.text() == "Guilds: 4"
    assert widget._hosted_status.latency_label.text() == "Latency: 28 ms"

    widget.take_event({"event": "music", "data": {"title": "Googoo Lagoon"}})
    assert "Googoo Lagoon" in widget._hosted_status.music_label.text()

    widget.take_event({"event": "gpu_queue", "data": {"running": {"label": "atomic_qwen4"}, "waiting": 1, "loaded": ["a"]}})
    assert "atomic_qwen4" in widget._hosted_status.gpu_label.text()

    widget.take_event({"event": "chat", "data": {"author": "sevin", "text": "hello"}})
    assert "sevin: hello" in widget.chat_output.toPlainText()

    # Inline Settings view works and includes Bot identity, Voice card, Waerhouse runtime, and Managed backend
    widget.on_settings_clicked()
    assert widget.view_stack.currentIndex() == 1
    sw = widget.settings_window
    assert hasattr(sw, "voice_card")
    assert hasattr(sw, "use_runtime")
    assert hasattr(sw, "runtime_model")
    assert hasattr(sw, "install_btn")
    assert hasattr(sw, "update_btn")
    assert hasattr(sw, "rollback_btn")
    assert not hasattr(sw, "update_branch_edit")  # hosted mode omits standalone GitHub branch field

    # Load from host populates Bot identity + runtime + secret placeholders
    data = host.read_settings()
    sw.load_from_host(data["values"], data["secrets_set"], data["runtime"])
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

    # Voice card binds and renders server data
    sw.show_page("voice")
    sw.voice_card.show_data(host.voice_request("get"))
    assert sw.voice_card.guild.count() == 1
    assert sw.voice_card.leave_btn.isEnabled() is True

    # Pop out feed and return it
    widget.show_view("control")
    widget._pop_feed()
    assert widget._feed_pop is not None
    widget._feed_pop.close()
    assert widget._feed_pop is None
