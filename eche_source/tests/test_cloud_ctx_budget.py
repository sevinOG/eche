"""Cloud providers are not budgeted with the local 4096/8192 window. Mocks only.

Live 2026-11-30 Grok (xAI) got a 4096-token prompt and history was clipped
without a log line.
"""

from __future__ import annotations

import pytest

from core import ctx_budget as budget


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("ECHE_CLOUD_CTX", raising=False)
    budget.clear_state()
    budget._clip_logged.clear()
    yield
    budget.clear_state()
    budget._clip_logged.clear()


@pytest.mark.parametrize("provider", ["xai", "cloud", "openrouter", "meta", "grok"])
def test_cloud_providers_get_the_provider_budget(monkeypatch, provider):
    monkeypatch.setenv("ECHE_PROVIDER", provider)
    assert budget.chat_ctx() == budget.CLOUD_CTX_DEFAULT
    assert budget.chat_ctx() > budget.CTX_MAX
    assert budget.current_budget(reply_tokens=64).ctx == budget.CLOUD_CTX_DEFAULT


@pytest.mark.parametrize("provider", ["llamacpp", "ollama"])
def test_local_providers_keep_the_local_window(monkeypatch, provider):
    monkeypatch.setenv("ECHE_PROVIDER", provider)
    assert budget.chat_ctx() <= budget.CTX_MAX


def test_cloud_budget_can_be_moved_within_edges(monkeypatch):
    monkeypatch.setenv("ECHE_PROVIDER", "xai")
    monkeypatch.setenv("ECHE_CLOUD_CTX", "65536")
    assert budget.chat_ctx() == 65536
    monkeypatch.setenv("ECHE_CLOUD_CTX", "999999")
    assert budget.chat_ctx() == budget.CLOUD_CTX_MAX
    monkeypatch.setenv("ECHE_CLOUD_CTX", "100")
    assert budget.chat_ctx() == budget.CLOUD_CTX_MIN
    monkeypatch.setenv("ECHE_CLOUD_CTX", "junk")
    assert budget.chat_ctx() == budget.CLOUD_CTX_DEFAULT


def test_override_still_wins_for_cloud(monkeypatch):
    monkeypatch.setenv("ECHE_PROVIDER", "xai")
    token = budget._ctx_override.set(3000)
    try:
        assert budget.chat_ctx() == 3000
    finally:
        budget._ctx_override.reset(token)


def test_cloud_keeps_history_a_local_window_would_clip(monkeypatch):
    rows = [{"role": "user", "content": f"turn {i} " + "x" * 600} for i in range(40)]
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setattr(budget, "chat_ctx", lambda: 4096)
    local = budget.history_rows(rows)
    monkeypatch.undo()
    monkeypatch.setenv("ECHE_PROVIDER", "xai")
    cloud = budget.history_rows(rows)
    assert len(cloud) > len(local)


def test_history_clip_is_logged_without_text(monkeypatch):
    lines = []
    monkeypatch.setattr("core.gui_bridge.log", lambda line, channel=None: lines.append(line))
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setattr(budget, "chat_ctx", lambda: 2048)
    rows = [{"role": "user", "content": "SECRETWORD " + "x" * 900} for _ in range(30)]
    kept = budget.history_rows(rows)
    assert len(kept) < len(rows)
    assert any("History clipped" in line for line in lines)
    assert not any("SECRETWORD" in line for line in lines)


def test_prompt_clip_is_logged(monkeypatch):
    lines = []
    monkeypatch.setattr("core.gui_bridge.log", lambda line, channel=None: lines.append(line))
    monkeypatch.setenv("ECHE_PROVIDER", "llamacpp")
    monkeypatch.setattr(budget, "chat_ctx", lambda: 2048)
    prompt = "memory " + ("m" * 20000) + "\n=== MOST RECENT MESSAGE ===\nana: hi"
    out = budget.fit_user_turn(prompt, fixed_tokens=200, reply_tokens=64)
    assert len(out) < len(prompt)
    assert any("Prompt clipped" in line for line in lines)
