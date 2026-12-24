"""LDS-122: Eche asks idle model holders to unload before loading, and says so specifically when they don't.

Mocks only: no GPU, no llama-server, no Ollama, no Waerhouse, no Discord.
"""

from __future__ import annotations

import pytest

from core.local_queue import IdleUnloadFailed, LocalQueue
from core.runtime.residency import GIB
from tests.test_gpu_share import (  # noqa: F401
    World,
    _our_request,
    _run,
    _waerhouse,
    alive,
)

MUSE = "llamacpp:atomic_muse1.5"


async def _reply():
    return "reply"


def _chat(world, nbytes=18 * GIB):
    return _run(world.queue.run("m", _reply, base="b", engine="llamacpp",
                                chat=world.handle(alias="chat", nbytes=nbytes), footprint_bytes=nbytes))


def _discord(text):
    from cogs.events import on_message as om
    from core.client import _public_error

    return om._public_reply(None, _public_error(text))


def test_idle_waerhouse_that_stays_gives_the_specific_error(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = World(tmp_path)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    _waerhouse([(MUSE, 20 * GIB)], busy=0)
    with pytest.raises(IdleUnloadFailed) as caught:
        _chat(world)
    err = caught.value
    assert err.code == "idle-unload-failed"
    assert "Waerhouse" in err.plain and "atomic_muse1.5" in err.plain and "20.0 GB" in err.plain
    assert err.plain.startswith("Idle model unload failed (idle-unload-failed):")
    assert err.holders == ("Waerhouse",)
    assert world.popen.calls == []  # fail closed: nothing loaded over the full card
    assert not _our_request().exists()
    assert world.queue.notice == err.plain


def test_discord_shows_the_idle_unload_error_not_the_catch_all(tmp_path, alive, monkeypatch):
    from cogs.events import on_message as om

    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = World(tmp_path)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    _waerhouse([(MUSE, 20 * GIB)], busy=0)
    with pytest.raises(IdleUnloadFailed) as caught:
        _chat(world)
    shown = _discord(caught.value.plain)
    assert shown.startswith("I couldn't load my local model. Idle model unload failed (idle-unload-failed):")
    assert "Waerhouse" in shown and "20.0 GB" in shown
    assert shown != om.EMPTY_REPLY_FALLBACK


def test_idle_waerhouse_that_unloads_lets_eche_load(tmp_path, alive):
    world = World(tmp_path)
    _waerhouse([(MUSE, 20 * GIB)], busy=0)

    def frees():
        if _our_request().exists():
            _waerhouse([])

    world.on_pause = frees
    assert _chat(world) == "reply"
    assert world.manager.live("chat") is not None


def _ollama_world(tmp_path, loaded, *, obeys):
    world = World(tmp_path)
    state = {"loaded": dict(loaded)}
    world.unloads = []

    async def ps(base):
        return list(state["loaded"].items())

    async def unload(base, name):
        world.unloads.append(name)
        if obeys:
            state["loaded"].pop(name, None)

    world.queue.ps = ps
    world.queue.unload = unload
    world.clock_step = None
    return world


def test_idle_foreign_ollama_model_is_asked_and_unloads(tmp_path, alive):
    world = _ollama_world(tmp_path, {"qwen3:32b": 20 * GIB}, obeys=True)
    assert _chat(world) == "reply"
    assert world.unloads == ["qwen3:32b"]
    assert world.manager.live("chat") is not None


def test_idle_foreign_ollama_model_that_stays_gives_the_specific_error(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = _ollama_world(tmp_path, {"qwen3:32b": 20 * GIB}, obeys=False)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    with pytest.raises(IdleUnloadFailed) as caught:
        _chat(world)
    err = caught.value
    assert err.code == "idle-unload-failed"
    assert "Ollama model qwen3:32b" in err.plain and "20.0 GB" in err.plain
    assert world.unloads == ["qwen3:32b"]  # asked once, never killed
    assert world.popen.calls == []


def test_ollama_ask_can_be_turned_off(tmp_path, alive, monkeypatch):
    from core.local_queue import GpuBusy

    monkeypatch.setenv("ECHE_ASK_OLLAMA_UNLOAD", "off")
    world = _ollama_world(tmp_path, {"qwen3:32b": 20 * GIB}, obeys=True)
    world.queue.queue_timeout = 0.4
    world.queue.hard_wait_s = 0.4
    with pytest.raises(Exception):
        _chat(world)
    assert world.unloads == []


def test_waerhouse_and_ollama_both_asked(tmp_path, alive, monkeypatch):
    monkeypatch.setenv("ECHE_GPU_SHARE_WAIT_S", "3")
    world = _ollama_world(tmp_path, {"qwen3:8b": 6 * GIB}, obeys=False)
    world.queue.queue_timeout = 3.0
    world.queue.hard_wait_s = 3.0
    _waerhouse([(MUSE, 16 * GIB)], busy=0)
    with pytest.raises(IdleUnloadFailed) as caught:
        _chat(world)
    assert "qwen3:8b" in world.unloads
    assert "Waerhouse" in caught.value.plain and "qwen3:8b" in caught.value.plain
    assert world.popen.calls == []


# ---- Discord: specific errors instead of "lost my train of thought" ---------------------------------------


BACKEND = [
    ("The local model did not finish loading. Try again in a moment.", "didn't finish loading"),
    ("llama.cpp (local) connection failed.", "can't reach my local model server"),
    ("The local model took too long to answer.", "took too long"),
    ("llama.cpp (local) HTTP 500: boom", "HTTP 5xx"),
    ("The local model is busy with other work right now (waited too long in line). Try again in a minute.",
     "busy with other work"),
    ("something nobody has seen before", "backend returned an error"),
]


@pytest.mark.parametrize("detail,expect", BACKEND)
def test_backend_errors_get_specific_replies(detail, expect):
    from cogs.events import on_message as om

    shown = _discord(detail)
    assert expect in shown
    assert shown != om.EMPTY_REPLY_FALLBACK
    assert "boom" not in shown


def test_provider_text_and_secrets_are_not_repeated():
    shown = _discord("llama.cpp (local) HTTP 500: secret prompt text sk-abcdefghijklmnop")
    assert "secret prompt" not in shown and "sk-abcdef" not in shown


def test_safety_withholdings_keep_the_old_fallback():
    from cogs.events import on_message as om

    assert om.empty_reply_text(om.EMPTY_RULES_QUOTE) == om.EMPTY_REPLY_FALLBACK
    assert om.empty_reply_text(om.EMPTY_REASONING_LEAK) == om.EMPTY_REPLY_FALLBACK
    assert om.empty_reply_text("") == om.EMPTY_REPLY_FALLBACK


def test_empty_reply_reasons_are_specific_and_distinct():
    from cogs.events import on_message as om

    reasons = [om.EMPTY_CUT_UNREPAIRED, om.EMPTY_TRACE, om.EMPTY_DECLINED_EMPTY, om.EMPTY_DECLINED_TOOLCALL]
    texts = [om.empty_reply_text(r) for r in reasons]
    assert len(set(texts)) == len(texts)
    assert all(t != om.EMPTY_REPLY_FALLBACK for t in texts)
