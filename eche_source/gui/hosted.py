"""Hosted mode adapter and widgets for embedding standalone Eche GUI inside Waerhouse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

FEED_CHIPS = ("chat", "tool", "log", "reasoning", "errors")


@dataclass
class HostAdapter:
    """Callbacks supplied by a host app (e.g. Waerhouse) embedding Eche's GUI."""

    start_bot: Callable[[], None] | None = None
    stop_bot: Callable[[], None] | None = None
    send_command: Callable[[str], None] | None = None
    open_dm: Callable[[], None] | None = None
    read_settings: Callable[[], dict] | None = None
    save_settings: Callable[[dict, dict], dict] | None = None
    list_models: Callable[[str, bool, str], dict] | None = None
    voice_request: Callable[..., dict] | None = None
    voice_runner: Callable[[Callable, Callable], None] | None = None
    install_backend: Callable[[], None] | None = None
    update_backend: Callable[[], None] | None = None
    rollback_backend: Callable[[], None] | None = None
    refresh_versions: Callable[[], dict] | None = None
    refresh_gpu_holder: Callable[[], str] | None = None
    backend_root: Callable[[], Path | None] | None = None
    run_async: Callable[[Callable, Callable], None] | None = None


class FeedPopDialog(QDialog):
    """Floating window for the live feed; returns the feed widget on close."""

    def __init__(self, on_return: Callable[[], None], parent=None):
        super().__init__(parent)
        self._on_return = on_return
        self.setObjectName("echeFeedPop")
        self.setWindowTitle("Eche feed")
        self.resize(700, 480)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(8, 8, 8, 8)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._on_return()
        super().closeEvent(event)


class HostedCogsDialog(QDialog):
    """Live cog toggle dialog backed by host LIST_COGS / LOAD_COG / UNLOAD_COG."""

    def __init__(
        self,
        send_command: Callable[[str], None],
        known_cogs: Callable[[], list[str]],
        parent=None,
    ):
        super().__init__(parent)
        self._send = send_command
        self._known = known_cogs
        self._filling = False
        self.setObjectName("echeHostedCogsDialog")
        self.setWindowTitle("Eche — Cogs")
        self.resize(480, 460)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        top = QHBoxLayout()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("echeCogRefresh")
        self.refresh_btn.setToolTip("Ask Eche which cogs are loaded.")
        self.refresh_btn.clicked.connect(lambda: self._send("LIST_COGS"))
        top.addWidget(self.refresh_btn)
        top.addStretch(1)
        root.addLayout(top)
        self.cog_list = QListWidget()
        self.cog_list.setObjectName("echeCogs")
        self.cog_list.itemChanged.connect(self._toggle_cog)
        root.addWidget(self.cog_list, 1)
        self.cog_note = QLabel("")
        self.cog_note.setObjectName("echeCogNote")
        self.cog_note.setWordWrap(True)
        root.addWidget(self.cog_note)

    def render_cogs(self, loaded: list[str]) -> None:
        active = {str(name) for name in (loaded or [])}
        names = list(dict.fromkeys([*self._known(), *sorted(active)]))
        self._filling = True
        try:
            self.cog_list.clear()
            for name in names:
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in active else Qt.CheckState.Unchecked)
                self.cog_list.addItem(item)
        finally:
            self._filling = False
        if not names:
            self.cog_note.setText("Run Eche and press Refresh to see its cogs.")
        else:
            self.cog_note.setText(f"{len(active)} of {len(names)} loaded.")

    def _toggle_cog(self, item: QListWidgetItem) -> None:
        if self._filling:
            return
        name = item.text().strip()
        if not name:
            return
        action = "LOAD_COG" if item.checkState() == Qt.CheckState.Checked else "UNLOAD_COG"
        self._send(f"{action} {name}")


class HostedStatusStrip(QFrame):
    """Compact live-status & Waerhouse quick-actions strip shown in hosted mode."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("echeHostedStatus")
        self.setProperty("card", "true")
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        cards = QGridLayout()
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setHorizontalSpacing(10)
        cards.setVerticalSpacing(4)

        self.ready_label = QLabel("Ready: —")
        self.guilds_label = QLabel("Guilds: —")
        self.latency_label = QLabel("Latency: —")
        self.music_label = QLabel("Music: —")
        self.gpu_label = QLabel("GPU queue: —")
        self.gpu_label.setObjectName("echeGpuQueue")
        self.gpu_label.setWordWrap(True)
        self.gpu_holder_label = QLabel("GPU: —")
        self.gpu_holder_label.setObjectName("echeGpuHolder")
        self.gpu_holder_label.setWordWrap(True)
        self.gpu_holder_label.setToolTip(
            "Who has a model on the GPU right now. Waerhouse and Eche take turns: each "
            "unloads its idle model when the other needs the room."
        )
        self.unifier_label = QLabel("")
        self.unifier_label.setObjectName("echeUnifier")
        self.unifier_label.setWordWrap(True)

        self.status_cards: dict[str, QFrame] = {}
        self._card_values: dict[str, QLabel] = {}
        for col, (key, title, raw_label) in enumerate((
            ("discord", "DISCORD", self.ready_label),
            ("guilds", "SERVERS", self.guilds_label),
            ("latency", "LATENCY", self.latency_label),
            ("music", "VOICE / MUSIC", self.music_label),
        )):
            card = QFrame()
            card.setObjectName("echeStatusCard")
            card.setProperty("card", "true")
            box = QVBoxLayout(card)
            box.setContentsMargins(10, 6, 10, 6)
            box.setSpacing(2)
            head = QLabel(title)
            head.setObjectName("PanelTitle")
            box.addWidget(head)
            raw_label.setObjectName(raw_label.objectName() or f"echeCard_{key}")
            raw_label.setVisible(False)
            box.addWidget(raw_label)
            val = QLabel("—")
            val.setObjectName(f"echeCardValue_{key}")
            val.setWordWrap(True)
            box.addWidget(val)
            self._card_values[key] = val
            cards.addWidget(card, 0, col)
            cards.setColumnStretch(col, 1)
            self.status_cards[key] = card
        root.addLayout(cards)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(10)
        gpu_col = QVBoxLayout()
        gpu_col.setContentsMargins(0, 0, 0, 0)
        gpu_col.setSpacing(2)
        gpu_col.addWidget(self.gpu_label)
        gpu_col.addWidget(self.gpu_holder_label)
        gpu_col.addWidget(self.unifier_label)
        bottom.addLayout(gpu_col, 1)

        self.announce_btn = QPushButton("Announce…")
        self.announce_btn.setObjectName("ghost")
        self.announce_btn.setToolTip("Send an announcement through Eche.")
        self.unlock_btn = QPushButton("Unlock memory…")
        self.unlock_btn.setObjectName("ghost")
        self.unlock_btn.setToolTip("Unlock Eche's memory.")
        self.reset_btn = QPushButton("Reset memory…")
        self.reset_btn.setObjectName("danger")
        self.reset_btn.setToolTip("Reset Eche's memory. This cannot be undone.")
        bottom.addWidget(self.announce_btn)
        bottom.addWidget(self.unlock_btn)
        bottom.addWidget(self.reset_btn)
        root.addLayout(bottom)

    def set_card_value(self, key: str, text: str) -> None:
        val = self._card_values.get(key)
        if val is not None:
            val.setText(text)


def create_embedded_widget(host: HostAdapter, parent: QWidget | None = None):
    """Create the embeddable standalone Eche GUI widget configured for a host app."""
    from gui.main import EcheControlWidget

    return EcheControlWidget(host=host, parent=parent)
