# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Keep every test off the real GPU lock file.

The sandbox lock is a pytest temp directory, not the test's ``tmp_path`` and
not the Eche data folder. A test that points ``ECHE_USER_ROOT`` at its own
``tmp_path`` still does not contain this lock.
"""

from __future__ import annotations

import sys

import pytest


def _rebind_core_children() -> None:
    """Attach already-imported ``core.*`` modules to the live ``core`` package.

    An installer test removes ``sys.modules['core']`` and imports a new one.
    Cached submodules stay loaded and are not linked to that new parent, so a
    later ``core.runtime`` lookup misses. Restoring the link does not import
    anything new.
    """
    parent = sys.modules.get("core")
    if parent is None:
        return
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("core."):
            continue
        child = name[len("core."):]
        if "." in child or getattr(parent, child, None) is module:
            continue
        try:
            setattr(parent, child, module)
        except Exception:
            continue


@pytest.fixture(autouse=True)
def eche_gpu_lock_sandbox(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("eche-gpu-lock")
    monkeypatch.setenv("ECHE_GPU_LOCK", str(root / "gpu.lock"))
    _rebind_core_children()
    from core import gpu_lock
    from core.runtime import lockguard

    gpu_lock.reset_for_tests()
    lockguard.reset_for_tests()
    from core import gpu_share

    gpu_share.reset_for_tests()
    _rebind_core_children()
    yield
    gpu_lock.reset_for_tests()
    lockguard.reset_for_tests()
    try:
        from core import gpu_share as _share

        _share.reset_for_tests()
    except Exception:
        pass
    try:
        from core.runtime import server

        server.reset_for_tests()
    except Exception:
        pass
    try:
        from core.runtime.manager import reset_manager_for_tests

        reset_manager_for_tests()
    except Exception:
        pass
    try:
        from core.local_queue import reset_queue

        reset_queue()
    except Exception:
        pass
    try:
        from core.scheduler_client import reset_for_tests as reset_scheduler

        reset_scheduler()
    except Exception:
        pass
    _rebind_core_children()


@pytest.fixture(autouse=True)
def _forget_always_thinking_models():
    """client._THINKS_ANYWAY is learned per process; one test's model must not change another's."""
    try:
        from core import client
    except Exception:
        yield
        return
    client._THINKS_ANYWAY.clear()
    yield
    client._THINKS_ANYWAY.clear()
