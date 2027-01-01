"""Tests for configurable bot name, automatic Eche mode, extra wake names, and Settings UI."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import announce, personality, secrets, summarizer_prompt
from core.bot_identity import (
    CLEAR_EXTRA_SENTINEL,
    DEFAULT_BOT_NAME,
    DEFAULT_EXTRA_NAMES,
    get_bot_name,
    get_extra_names,
    is_default_eche_name,
    reset_identity_cache,
    voice_identity_prompt,
    whisper_initial_prompt,
)
from voice import stt, turns, voice_music, voice_tools
from voice.session import voice_system_hint
from voice.stt import Transcript
from voice.turns import (
    TurnConfig,
    TurnCoordinator,
    Utterance,
    is_addressed_to_bot,
    is_bare_wake_name,
)


@pytest.fixture(autouse=True)
def _clean_identity_env(monkeypatch, tmp_path):
    monkeypatch.delenv("ECHE_BOT_NAME", raising=False)
    monkeypatch.delenv("ECHE_BOT_EXTRA_NAMES", raising=False)
    monkeypatch.delenv("ECHE_VOICE_STT_HINT", raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    monkeypatch.setattr(secrets, "_user_root", lambda: str(tmp_path))
    monkeypatch.setattr(personality, "personality_path", lambda: str(tmp_path / "config" / "personality.txt"))
    reset_identity_cache()
    yield
    reset_identity_cache()


def _tr(text: str, *, conf: float = 0.9, dur: float = 1.0) -> Transcript:
    return Transcript(text=text, confidence=conf, no_speech_prob=0.05, language="en", duration_s=dur)


def test_defaults_preserve_eche_behavior():
    assert get_bot_name() == DEFAULT_BOT_NAME == "Eche"
    assert get_extra_names() == DEFAULT_EXTRA_NAMES == ("bot", "robot")
    assert is_default_eche_name() is True
    assert whisper_initial_prompt() == "Eche (pronounced ecchi)"
    assert stt._name_hint() == {"initial_prompt": "Eche (pronounced ecchi)"}
    assert announce.tool_line("web_search") == "Eche used *search*!"
    assert "You are Eche," in personality.get_personality_prompt()
    assert (
        "Your name is Eche. People may also address you as bot, robot, or Echelon; "
        "those refer to you, but your name remains Eche."
    ) in voice_system_hint()
    assert is_addressed_to_bot("Eche, skip")
    assert is_addressed_to_bot("Eshii, play jazz")
    assert is_addressed_to_bot("Echelon, skip")
    assert is_addressed_to_bot("Actually, skip")
    assert is_addressed_to_bot("bot, skip")
    assert is_addressed_to_bot("robot, skip")


def test_dave_prompts_whisper_and_announce(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Dave")
    reset_identity_cache()

    assert get_bot_name() == "Dave"
    assert is_default_eche_name() is False
    assert whisper_initial_prompt() == "Dave"
    assert stt._name_hint() == {"initial_prompt": "Dave"}
    assert announce.tool_line("web_search") == "Dave used *search*!"
    assert announce.tool_line("asset") == "Dave used *asset*!"
    assert "You are Dave," in personality.get_personality_prompt()

    vhint = voice_system_hint()
    assert "Your name is Dave." in vhint
    assert "bot or robot" in vhint
    assert "Echelon" not in vhint
    assert "Eche" not in vhint

    assert "Dave" in summarizer_prompt.build_user_fold_prompt("", "Them: hi")
    assert "Dave" in summarizer_prompt.build_self_fold_prompt("", "Them: hi")
    assert "Dave" in summarizer_prompt.build_episode_prompt("P1: hi", "today", 1)


def test_dave_wake_detection_and_exclusions(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Dave")
    reset_identity_cache()

    for pos in (
        "Dave",
        "Dave!",
        "Dave?",
        "Dave, skip",
        "Dave skip",
        "hey dave",
        "Hey Dave, play jazz",
        "yo Dave",
        "skip it, Dave",
        "skip it Dave",
        "what's playing, Dave?",
        "bot, skip",
        "robot skip",
    ):
        assert is_addressed_to_bot(pos), f"expected match: {pos!r}"

    for neg in (
        "Dave's",
        "Dave's car is red",
        "Dave’s mic is muted",
        "the dave",
        "a dave",
        "my dave",
        "about Dave",
        "Dave is cool",
        "she called you Dave",
        "I saw Dave",
        "save, skip",      # short name (< 5 letters): no fuzzy match
        "have, skip",
        "Eche, skip",      # Eche flags turned off automatically
        "Ecchi",
        "Eshii, play jazz",
        "Echelon, skip",
        "Etch a lon!",
        "Actually, skip",
        "the bot is broken",
        "your bot's demonic",
        "music bot",
        "bots",
    ):
        assert not is_addressed_to_bot(neg), f"unexpected match: {neg!r}"

    assert is_bare_wake_name("Dave")
    assert is_bare_wake_name("Dave!")
    assert is_bare_wake_name("bot")
    assert not is_bare_wake_name("Dave's")
    assert not is_bare_wake_name("the dave")
    assert not is_bare_wake_name("Dave, skip")
    assert not is_bare_wake_name("Eche")
    assert not is_bare_wake_name("Echelon")
    assert not is_bare_wake_name("Etch a lon!")


def test_dave_music_direct_and_clause_gating(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Dave")
    reset_identity_cache()

    assert voice_music.music_intent("Dave, skip").action == "skip"
    assert voice_music.music_intent("Dave, skip").direct is True
    assert voice_music.music_intent("skip it, Dave").action == "skip"
    assert voice_music.music_intent("skip it, Dave").direct is True
    assert voice_music.music_intent("hey dave, volume 5").action == "volume"
    assert voice_music.music_intent("hey dave, volume 5").query == "5"
    assert voice_music.music_intent("Dave, play").action == "play"
    assert voice_music.music_intent("Dave, play").direct is True

    u = Utterance(
        speaker_id=1, speaker_name="alice", text="play jazz",
        confidence=0.9, no_speech_prob=0.05, duration_s=1.0, ts=10.0,
        addressed=True, followup_to_name=True,
    )
    assert voice_music.named_clauses_text([u]) == "Dave, play jazz"
    assert voice_tools.latest_text([u]) == "Dave, play jazz"


def test_dave_bare_name_window_and_inflight_replacement(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Dave")
    reset_identity_cache()

    now = [100.0]
    coord = TurnCoordinator(TurnConfig(addressing="name"), clock=lambda: now[0])

    # Speaker says bare "Dave!" -> buffered -> flushed -> generation starts (not spoken yet)
    d1 = coord.on_transcript(1, "alice", _tr("Dave!"))
    assert d1.action == "buffer"
    now[0] += 1.0
    d2 = coord.flush_ready()
    assert d2.action == "respond"
    coord.mark_generation_started(speaker_id=1, utterances=d2.utterances)

    # 2 seconds later, same speaker gives the command while bare-name reply is in flight
    now[0] += 2.0
    d3 = coord.on_transcript(1, "alice", _tr("play Googoo Lagoon"))
    assert d3.action == "barge_in"
    assert d3.reason == "barge_in_triggered"
    assert d3.utterances[0].followup_to_name is True


def test_fuzzy_match_for_five_plus_letter_names(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Jarvis")
    reset_identity_cache()

    assert is_addressed_to_bot("Jarvis, skip")
    assert is_addressed_to_bot("Jarvas, skip")     # 1 edit on 6-letter name
    assert not is_addressed_to_bot("Jarvises, skip")
    assert not is_addressed_to_bot("Jarvis's car")
    assert not is_addressed_to_bot("the jarvis")


def test_extra_names_custom_and_cleared(monkeypatch):
    monkeypatch.setenv("ECHE_BOT_NAME", "Dave")
    monkeypatch.setenv("ECHE_BOT_EXTRA_NAMES", "buddy, pal")
    reset_identity_cache()

    assert get_extra_names() == ("buddy", "pal")
    assert is_addressed_to_bot("buddy, skip")
    assert is_addressed_to_bot("skip it, pal")
    assert not is_addressed_to_bot("the buddy")
    assert not is_addressed_to_bot("bot, skip")
    assert not is_addressed_to_bot("robot, skip")
    assert "buddy or pal" in voice_identity_prompt()

    # Clear extra names completely
    monkeypatch.setenv("ECHE_BOT_EXTRA_NAMES", "")
    reset_identity_cache()

    assert get_extra_names() == ()
    assert is_addressed_to_bot("Dave, skip")
    assert not is_addressed_to_bot("bot, skip")
    assert not is_addressed_to_bot("robot, skip")
    assert not is_addressed_to_bot("buddy, skip")
    assert voice_identity_prompt() == "Your name is Dave. "


def test_live_switch_eche_to_dave_and_back(tmp_path):
    """Saving settings.json switches Eche -> Dave -> Eche live on the same TurnCoordinator."""
    now = [10.0]
    coord = TurnCoordinator(TurnConfig(addressing="name"), clock=lambda: now[0])

    # 1. Start as Eche (default)
    assert get_bot_name() == "Eche"
    assert is_addressed_to_bot("Eshii, skip")
    assert is_addressed_to_bot("Echelon, skip")
    assert is_addressed_to_bot("Actually, skip")
    assert stt._name_hint() == {"initial_prompt": "Eche (pronounced ecchi)"}
    assert announce.tool_line("asset") == "Eche used *asset*!"
    assert coord.on_transcript(1, "u", _tr("Echelon, play jazz")).action == "buffer"
    coord.reset()

    # 2. Switch to Dave in settings.json (live, same coordinator)
    secrets.save_all({"bot_name": "Dave", "bot_extra_names": "bot, robot"}, root=str(tmp_path))
    assert get_bot_name() == "Dave"
    assert is_default_eche_name() is False
    assert not is_addressed_to_bot("Eshii, skip")
    assert not is_addressed_to_bot("Echelon, skip")
    assert not is_addressed_to_bot("Actually, skip")
    assert is_addressed_to_bot("Dave, skip")
    assert stt._name_hint() == {"initial_prompt": "Dave"}
    assert announce.tool_line("asset") == "Dave used *asset*!"
    assert coord.on_transcript(1, "u", _tr("Echelon, play jazz")).action == "ignore"
    assert coord.on_transcript(1, "u", _tr("Dave, play jazz")).action == "buffer"
    coord.reset()

    # 3. Switch back to Eche in settings.json -> everything restored automatically
    secrets.save_all({"bot_name": "Eche", "bot_extra_names": "bot, robot"}, root=str(tmp_path))
    assert get_bot_name() == "Eche"
    assert is_default_eche_name() is True
    assert is_addressed_to_bot("Eshii, skip")
    assert is_addressed_to_bot("Echelon, skip")
    assert is_addressed_to_bot("Actually, skip")
    assert not is_addressed_to_bot("Dave, skip")
    assert stt._name_hint() == {"initial_prompt": "Eche (pronounced ecchi)"}
    assert announce.tool_line("asset") == "Eche used *asset*!"
    assert coord.on_transcript(1, "u", _tr("Echelon, play jazz")).action == "buffer"


def test_settings_window_bot_identity_fields(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from gui.widgets.settingswindow import SettingsWindow

    app = QApplication.instance() or QApplication([])
    w = SettingsWindow()
    assert "bot_name" in w._public_edits
    assert "bot_extra_names" in w._public_edits
    assert w._public_edits["bot_name"].text() == ""
    assert w._public_edits["bot_extra_names"].text() == "bot, robot"

    # Setting Dave and clearing extra names
    w._public_edits["bot_name"].setText("Dave")
    w._public_edits["bot_extra_names"].setText("")
    payload = w._collect_payload()
    assert payload["bot_name"] == "Dave"
    assert payload["bot_extra_names"] == CLEAR_EXTRA_SENTINEL

    # Reloading cleared extra names shows empty box
    w.data["bot_name"] = "Dave"
    w.data["bot_extra_names"] = CLEAR_EXTRA_SENTINEL
    w._populate_fields()
    assert w._public_edits["bot_name"].text() == "Dave"
    assert w._public_edits["bot_extra_names"].text() == ""
    w.close()
    app.processEvents()
