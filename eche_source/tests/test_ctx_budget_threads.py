# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Fixed estimates stay on their task. The ratio learner stays inside 2.5..4.5."""
from __future__ import annotations

import asyncio
import os
import threading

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


def test_concurrent_tasks_keep_their_own_fixed_estimate(isolated):
    seen = {}

    async def worker(name: str, fixed: int) -> None:
        token = budget.bind_fixed(fixed)
        try:
            await asyncio.sleep(0.02)
            seen[name] = budget.current_budget(reply_tokens=64).fixed_tokens
            await asyncio.sleep(0.02)
            seen[name + "-again"] = budget.current_budget(reply_tokens=64).fixed_tokens
        finally:
            budget.reset_fixed(token)

    async def main() -> None:
        await asyncio.gather(worker("a", 111), worker("b", 222))

    asyncio.run(main())
    assert seen["a"] == 111
    assert seen["a-again"] == 111
    assert seen["b"] == 222
    assert seen["b-again"] == 222


def test_ratio_learner_stays_clamped_under_threads(isolated):
    errors = []

    def hammer() -> None:
        try:
            for _ in range(40):
                budget.observe(10**9, 1)
                budget.observe(1, 10**9)
                ratio = budget.chars_per_token()
                if ratio < 2.5 or ratio > 4.5:
                    errors.append(ratio)
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=hammer) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert 2.5 <= budget.chars_per_token() <= 4.5
