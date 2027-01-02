"""Hosted mode adapter for embedding the standalone Eche GUI inside Waerhouse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtWidgets import QWidget


@dataclass
class HostAdapter:
    """Callbacks supplied by a host app (e.g. Waerhouse) embedding Eche's GUI."""

    start_bot: Callable[[], None] | None = None
    stop_bot: Callable[[], None] | None = None
    send_command: Callable[[str], None] | None = None
    read_settings: Callable[[], dict] | None = None
    save_settings: Callable[[dict, dict], dict] | None = None
    list_models: Callable[[str, bool, str], dict] | None = None
    voice_request: Callable[..., dict] | None = None
    voice_runner: Callable[[Callable, Callable], None] | None = None
    install_backend: Callable[[], None] | None = None
    update_backend: Callable[[], None] | None = None
    stop_and_update_backend: Callable[[], None] | None = None
    rollback_backend: Callable[[], None] | None = None
    refresh_versions: Callable[[], dict] | None = None
    backend_root: Callable[[], Path | None] | None = None
    run_async: Callable[[Callable, Callable], None] | None = None


def create_embedded_widget(host: HostAdapter, parent: QWidget | None = None):
    """Create the embeddable standalone Eche GUI widget configured for a host app."""
    from gui.main import EcheControlWidget

    return EcheControlWidget(host=host, parent=parent)
