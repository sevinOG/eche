# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""The one process-wide llama-server manager.

Importing this module does not create a manager, spawn a thread, read the
environment, or call ``install_default``. ``get_manager`` builds the
``ServerManager`` on first use. The checker and the queue share it so neither
has a second, blind view of who is resident.
"""

from __future__ import annotations

import threading

_manager = None
_mu = threading.Lock()


def get_manager():
    """Return the process-wide ``ServerManager``. The first call creates it."""
    global _manager
    with _mu:
        if _manager is None:
            from core.runtime.server import ServerManager

            _manager = ServerManager()
        return _manager


def peek_manager():
    """The shared manager if it has been created, otherwise None."""
    with _mu:
        return _manager


def reset_manager_for_tests() -> None:
    """Forget the singleton. Does not take the residency gate or the GPU lock."""
    global _manager
    with _mu:
        old = _manager
        _manager = None
    if old is None:
        return
    try:
        from core.runtime import server as server_mod

        for item in list(getattr(old, "_servers", {}).values()):
            item.stopped = True
            item.loading = False
            item.calls = 0
        server_mod._MANAGERS.discard(old)
    except Exception:
        return
