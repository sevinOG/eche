# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""The assembled prompt stays inside the window. System text is not trimmed."""
from __future__ import annotations

import os
import random

import pytest

from core import ctx_budget as budget


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("ECHE_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ECHE_USER_ROOT", str(tmp_path))
    budget.clear_state()
    yield
    budget.clear_state()


def test_property_sweep(isolated):
    rng = random.Random(20261129)
    for _ in range(300):
        ctx = rng.randint(2048, 8192)
        reply = rng.choice(
            [0, 1, 16, 64, 200, 512, 1024, 4096, 8192, rng.randint(0, 9000)]
        )
        system = "S" * rng.randint(0, 280)
        footer = "F" * rng.randint(0, 280)
        kind = rng.randrange(4)
        user_summary = bot_summary = episode = latest = ""
        recent: list[str] = []
        attachments: list[str] = []
        if kind == 0:
            latest = ""
        elif kind == 1:
            latest = "LATEST " + "z" * rng.randint(0, 8000)
        elif kind == 2:
            user_summary = "SUMMARK " + "u" * rng.randint(0, 4000)
            recent = [f"REC{i} " + "r" * rng.randint(10, 800) for i in range(12)]
            latest = "LATEST short"
        else:
            user_summary = "SUMMARK " + "u" * rng.randint(0, 2500)
            bot_summary = "BOTMARK " + "b" * rng.randint(0, 2500)
            episode = "EPMARK " + "e" * rng.randint(0, 2500)
            recent = [f"REC{i} " + "r" * rng.randint(0, 900) for i in range(12)]
            attachments = ["ATT " + "a" * rng.randint(0, 2500) for _ in range(rng.randint(1, 6))]
            latest = "LATEST " + "z" * rng.randint(0, 9000)
        built = budget.assemble_checked(
            system=system,
            footer=footer,
            user_summary=user_summary,
            bot_summary=bot_summary,
            episode=episode,
            recent=recent,
            attachments=attachments,
            latest=latest,
            reply_tokens=reply,
            ctx=ctx,
        )
        assert built.system == system
        assert built.footer == footer
        assert built.text.startswith(system + "\n" + footer + "\n")
        assert built.reply_tokens <= ctx // 4
        assert budget.est_tokens(built.text) + built.reply_tokens + budget.MARGIN <= ctx
        if latest:
            assert "LATEST" in built.user
            if len(built.latest) < len(latest):
                assert budget.CLIP_MARKER in built.latest
        provided = any((user_summary, bot_summary, episode, recent))
        if provided:
            assert built.survivor
            assert built.survivor in built.user


def test_tight_room_logs_a_reason_code(isolated, monkeypatch, capsys):
    monkeypatch.setenv("ECHE_DEBUG", "1")
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    fixed = int(4096 * 0.80)
    got = budget.current_budget(fixed_tokens=fixed, reply_tokens=64)
    assert got.tight is True
    line = capsys.readouterr().out
    assert "ctx_budget: fixed uses" in line
    assert "4096" in line
    assert "SUMMARK" not in line
    built = budget.assemble_checked(
        system="sys",
        footer="foot",
        user_summary="SUMMARK stays in the prompt",
        latest="LATEST hello",
        reply_tokens=64,
        ctx=4096,
    )
    assert built.system == "sys"
    assert built.footer == "foot"
    assert "LATEST" in built.user
    assert "SUMMARK" in built.user
    assert budget.est_tokens(built.text) + built.reply_tokens + budget.MARGIN <= built.ctx


def test_latest_message_hard_clip_keeps_a_marker(isolated, monkeypatch):
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    text = budget.clip_latest("TOKEN " + "x" * 20000)
    room = budget.current_budget(reply_tokens=64).latest_chars
    assert text.startswith("TOKEN")
    assert text.endswith(budget.CLIP_MARKER)
    assert len(text) <= room
    built = budget.assemble_checked(
        system="rules",
        footer="foot",
        latest="TOKEN " + "q" * 12000,
        user_summary="SUMMARK one line",
        reply_tokens=64,
        ctx=4096,
    )
    assert "TOKEN" in built.user
    assert budget.CLIP_MARKER in built.user
    assert built.text.startswith("rules\nfoot\n")
