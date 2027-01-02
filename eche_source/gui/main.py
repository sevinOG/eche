# gui/main.py — Eche v1 control panel

from __future__ import annotations

import os
import sys
import time
import subprocess
try:
    import psutil
except ImportError:
    psutil = None
import atexit
import traceback

from gui.watchdog import ensure_single_gui_instance, cleanup_lockfile

BOT_STARTED = False

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QTextEdit,
    QPlainTextEdit,
    QLabel,
    QSplitter,
    QCheckBox,
    QFrame,
    QInputDialog,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QFont

from gui.theme import APP_TITLE, APP_VERSION, BG, BG_ELEVATED, apply_theme
from gui.widgets.settingswindow import SettingsWindow
from gui.widgets.unifierpanel import UnifierPanel
from gui.widgets.cogmanager import CogManagerWindow
from gui.widgets.loading import LoadingIndicator
from gui.widgets.logpane import LogPane
from gui.widgets.dialogs import (
    present_failure,
    show_error,
    looks_like_traceback,
    match_config_hint,
)

# Tip jar (Cash App + on-chain Bitcoin)
CASHAPP_TAG = "$reshi7"
CASHAPP_URL = "https://cash.app/$reshi7"
BTC_ADDRESS = "bc1qp989v95u54zpnmw9j75azwp9hrqnd0k6d7jp3lvv6z3yywpfdutszkkhg6"

# --- Path Resolution Logic ---
try:
    from core.paths import is_frozen, user_dir, ensure_user_layout, bundle_file
except ImportError:
    print("WARNING: core.paths module not found. Using fallback path resolution.")

    def is_frozen():
        return bool(getattr(sys, "frozen", False))

    def user_dir_fallback():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.abspath(os.path.join(script_dir, ".."))

    def ensure_user_layout_fallback():
        root = user_dir_fallback()
        os.makedirs(os.path.join(root, "config"), exist_ok=True)
        return root

    is_frozen = is_frozen
    ensure_user_layout = ensure_user_layout_fallback
# --- End Path Resolution Logic ---

PROJECT_ROOT = ensure_user_layout()
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.json")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE_PATH = os.path.join(LOG_DIR, "gui_log.txt")

os.makedirs(LOG_DIR, exist_ok=True)

try:
    from core.paths import bundle_file as _bundle_file
    _resolved_builder = _bundle_file("core", "builder.py")
except Exception:
    _resolved_builder = None
if _resolved_builder:
    BUILDER_FILE_PATH = _resolved_builder
else:
    BUILDER_FILE_PATH = os.path.join(PROJECT_ROOT, "core", "builder.py")


def load_settings():
    from core.secrets import load_all
    return load_all(PROJECT_ROOT)


class BotReaderThread(QThread):
    line_received = Signal(str)

    def __init__(self, process):
        super().__init__()
        self.process = process
        self._running = True

    def run(self):
        while self._running and self.process.poll() is None:
            try:
                line = self.process.stdout.readline()
                if line:
                    self.line_received.emit(line.rstrip("\n"))
            except Exception as e:
                print(f"Error reading from bot process stdout: {e}")
                break

    def stop(self):
        self._running = False


def release_llama_servers(reason: str, log) -> None:
    """Stop llama-servers this window (desktop chat) started, then reap recorded orphans.

    Orphans are servers whose Eche bot is gone. A server another live Eche
    process owns, and anything not named llama-server, is never touched.
    """
    try:
        from core.runtime.manager import peek_manager

        manager = peek_manager()
        if manager is not None and manager.resident_rows():
            log("[INFO] Stopping the desktop chat's llama-server so only one copy of the model runs.")
            manager.stop_all(reason)
    except Exception as e:
        log(f"[WARN] Could not stop the desktop chat's llama-server: {e}")
    try:
        from core.runtime.proc_guard import reap_orphans

        reap_orphans(PROJECT_ROOT, log=log)
    except Exception as e:
        log(f"[WARN] Could not check for leftover llama-servers: {e}")


class LocalChatWorker(QThread):
    finished_ok = Signal(str)
    finished_err = Signal(str)

    def __init__(self, user_text: str, parent=None):
        super().__init__(parent)
        self.user_text = user_text

    def run(self):
        try:
            from core.local_chat import reply_local_sync
            self.finished_ok.emit(reply_local_sync(self.user_text) or "")
        except Exception as e:
            try:
                import asyncio
                from core.local_chat import reply_local
                self.finished_ok.emit(asyncio.run(reply_local(self.user_text)) or "")
            except Exception as e2:
                self.finished_err.emit(str(e2) or str(e))


class LocalChatInput(QPlainTextEdit):
    """Enter sends. Shift+Enter keeps a new line. The window does not label this."""

    submit = Signal()

    def keyPressEvent(self, event):
        key = event.key()
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not shift:
            event.accept()
            self.submit.emit()
            return
        super().keyPressEvent(event)


def apply_provider_env(env: dict, settings: dict) -> dict:
    """Set ECHE_PROVIDER and GROQ_MODEL for the selected backend.

    A host-supplied ECHE_RUNTIME_URL is left untouched. xAI chat reads the
    Imagine key itself, so this function does not add a key variable for it.
    """
    backend = (settings.get("provider_backend") or "cloud").strip().lower()
    if backend == "ollama":
        env["ECHE_PROVIDER"] = "ollama"
        env["GROQ_MODEL"] = (
            settings.get("ollama_model")
            or settings.get("groq_model")
            or "llama3"
        ).strip()
        env.setdefault("GROQ_API_KEY", "ollama")
    elif backend == "openrouter":
        env["ECHE_PROVIDER"] = "openrouter"
        env["GROQ_MODEL"] = (
            settings.get("openrouter_model")
            or settings.get("groq_model")
            or "openrouter/free"
        ).strip()
        or_key = (settings.get("openrouter_api_key") or "").strip()
        if or_key:
            env["OPENROUTER_API_KEY"] = or_key
    elif backend == "xai":
        env["ECHE_PROVIDER"] = "xai"
        env["GROQ_MODEL"] = (settings.get("xai_model") or "").strip()
    elif backend == "meta":
        env["ECHE_PROVIDER"] = "meta"
        env["GROQ_MODEL"] = (settings.get("meta_model") or "").strip()
    elif backend == "gemini":
        env["ECHE_PROVIDER"] = "gemini"
        env["GROQ_MODEL"] = (settings.get("gemini_model") or "gemini-helium").strip()
    elif backend == "llamacpp":
        env["ECHE_PROVIDER"] = "llamacpp"
        env["GROQ_MODEL"] = (settings.get("llamacpp_model") or "").strip()
    else:
        env["ECHE_PROVIDER"] = "cloud"
        env["GROQ_MODEL"] = (
            settings.get("cloud_model")
            or settings.get("groq_model")
            or ""
        ).strip()
    return env


class _EcheControlMixin:
    """Shared standalone & hosted-in-Waerhouse Eche control panel implementation."""

    def _init_control_ui(self, container: QWidget, host=None):
        self.host = host
        self.bot_process: subprocess.Popen | None = None
        self.reader_thread: BotReaderThread | None = None
        self._loading_depth = 0
        self._status_state = "offline"
        self._status_text = None

        self.unifier_window = UnifierPanel()
        self.unifier_window.content_saved.connect(self.on_unifier_content_saved)

        self.cog_manager_window = None
        self.settings_window = None
        self.context_window = None
        self.reasoning_window = None
        self._reasoning_lines: list[str] = []
        self.reasoning_ready.connect(self.note_reasoning)
        from core.gui_bridge import set_reasoning_handler
        set_reasoning_handler(self.reasoning_ready.emit)
        self._tb_buffer: list[str] = []
        self._tb_active = False
        self._local_worker = None

        self._hosted_cogs_dialog = None
        self._feed_pop = None
        self._feed_entries: list[dict] = []
        self._feed_chips: dict[str, QPushButton] = {}
        self._hosted_status = None
        self.settings_form = None
        self.view_stack = None

        outer_layout = QVBoxLayout(container)
        if self.host is not None:
            outer_layout.setContentsMargins(8, 8, 8, 8)
            outer_layout.setSpacing(8)
        else:
            outer_layout.setContentsMargins(16, 16, 16, 16)
            outer_layout.setSpacing(12)

        toolbar = QFrame()
        toolbar.setObjectName("Toolbar")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(10, 8, 10, 8)
        tb.setSpacing(8)

        self.loading = LoadingIndicator()

        if self.host is not None:
            self.dot = QLabel("")
            self.dot.setObjectName("StatusDot")
            self.dot.setFixedSize(8, 8)
            self.title_dot = self.dot
            tb.addWidget(self.dot)

        self.update_button = self._bar_button("Update", "ghost", self.on_update_clicked)
        self.context_button = self._bar_button(
            "Context editor", "ghost", self.open_context_editor
        )
        self.economy_button = self._bar_button(
            "Economy editor", "ghost", self.open_economy_window
        )
        self.cog_manager_button = self._bar_button("Cogs", "ghost", self.on_cog_manager_clicked)
        self.run_button = self._bar_button("Run", "run", self.on_run_clicked)
        self.stop_button = self._bar_button("Stop", "danger", self.on_stop_clicked)
        self.settings_button = self._bar_button("Settings", "primary", self.on_settings_clicked)

        if self.host is not None:
            self.view_control_btn = self._bar_button("Control", "ghost", lambda: self.show_view("control"))
            self.view_control_btn.setObjectName("echeViewControl")
            self.view_control_btn.setCheckable(True)
            self.view_control_btn.setChecked(True)
            self.settings_button.setCheckable(True)
            self.settings_button.setObjectName("echeViewSettings")
            tb.addWidget(self.view_control_btn)
            tb.addWidget(self.settings_button)
            tb.addWidget(self._toolbar_divider())

        for btn in (
            self.update_button,
            self.context_button,
            self.economy_button,
            self.cog_manager_button,
        ):
            tb.addWidget(btn)

        if self.host is not None:
            self.backend_label = QLabel("Groq")
            self.backend_label.setObjectName("echeBackend")
            self.reasoning_toggle = QCheckBox("Reasoning")
            self.reasoning_toggle.setObjectName("echeQuickReasoning")
            self.reasoning_toggle.setToolTip(
                "Turn Eche's model thinking on or off. Applies on the next reply without restarting Eche."
            )
            self.reasoning_toggle.toggled.connect(self._on_hosted_quick_reasoning)
            self.dm_btn = self._bar_button("DM Eche", "ghost", self._on_hosted_dm)
            self.dm_btn.setObjectName("echeDm")
            self.dm_btn.setToolTip("Open a direct message with Eche.")
            tb.addStretch(1)
            tb.addWidget(self.backend_label)
            tb.addWidget(self.reasoning_toggle)
            tb.addWidget(self.dm_btn)
            tb.addWidget(self._toolbar_divider())
            tb.addWidget(self.run_button)
            tb.addWidget(self.stop_button)
            tb.addWidget(self.loading)
        else:
            tb.addStretch(1)
            tb.addWidget(self._toolbar_divider())
            tb.addWidget(self.run_button)
            tb.addWidget(self.stop_button)
            tb.addWidget(self.loading)
            tb.addWidget(self.settings_button)

        outer_layout.addWidget(toolbar)

        accent = QFrame()
        accent.setObjectName("AccentBar")
        accent.setFixedHeight(2)
        outer_layout.addWidget(accent)

        control_page = QWidget()
        main_layout = QVBoxLayout(control_page)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(10)

        if self.host is not None:
            from gui.hosted import HostedStatusStrip

            self._hosted_status = HostedStatusStrip()
            self._hosted_status.announce_btn.clicked.connect(self._on_hosted_announce)
            self._hosted_status.unlock_btn.clicked.connect(self._on_hosted_unlock)
            self._hosted_status.reset_btn.clicked.connect(self._on_hosted_reset)
            main_layout.addWidget(self._hosted_status)

        # Chat (Discord mirror) | Local | Logs
        splitter_vertical = QSplitter(Qt.Orientation.Vertical)
        splitter_top = QSplitter(Qt.Orientation.Horizontal)

        self.chat_output = QTextEdit()
        self.chat_output.setReadOnly(True)
        self.log_output = LogPane()

        splitter_top.addWidget(self._panel("Chat", self.chat_output))
        splitter_top.addWidget(self._build_local_panel())
        splitter_top.setStretchFactor(0, 1)
        splitter_top.setStretchFactor(1, 1)
        splitter_top.setSizes([560, 560])
        self._soften_splitter(splitter_top)

        splitter_vertical.addWidget(splitter_top)
        if self.host is not None:
            splitter_vertical.addWidget(self._build_hosted_feed_panel())
        else:
            splitter_vertical.addWidget(self._panel("Logs", self.log_output))
        splitter_vertical.setStretchFactor(0, 3)
        splitter_vertical.setStretchFactor(1, 1)
        splitter_vertical.setSizes([520, 200])
        self._soften_splitter(splitter_vertical)

        main_layout.addWidget(splitter_vertical, stretch=1)

        self._reload_local_transcript()

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        tools_col = QVBoxLayout()
        tools_col.setSpacing(6)
        self.default_tools_box = self._tool_toggle(
            "Default tools",
            "Thread, lookup, and context. Off, and those tools are left out of chat.",
            self._default_tools_saved_on(),
            self._on_default_tools_toggled,
        )
        self.admin_tools_box = self._tool_toggle(
            "Admin tools",
            "Inject config/admin_tools.md on your turns. "
            "Off, and the bot never sees that file or the admin tools.",
            self._admin_tools_saved_on(),
            self._on_admin_tools_toggled,
        )
        tools_col.addWidget(self.default_tools_box)
        tools_col.addWidget(self.admin_tools_box)
        footer.addLayout(tools_col)
        footer.addStretch()
        self.donate_button = QPushButton("donate")
        self.donate_button.setObjectName("donate")
        self.donate_button.setToolTip("Open the tip jar (optional, no pressure)")
        self.donate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.donate_button.clicked.connect(self.on_donate_clicked)
        footer.addWidget(self.donate_button)
        main_layout.addLayout(footer)

        if self.host is not None:
            self.view_stack = QStackedWidget()
            self.view_stack.setObjectName("echeViewStack")
            self.view_stack.addWidget(control_page)
            self.settings_window = SettingsWindow(main_window=self, host=self.host)
            self.settings_form = self.settings_window
            self.view_stack.addWidget(self.settings_window)
            outer_layout.addWidget(self.view_stack, stretch=1)
        else:
            outer_layout.addWidget(control_page, stretch=1)

        try:
            from core.admin_tools import ensure_admin_tools_file
            ensure_admin_tools_file()
        except Exception:
            pass

        self.set_status("offline")
        self.append_log(f"[INFO] {APP_TITLE} GUI started.")
        self.append_log("[INFO] Open Settings to manage tokens, then Run.")

    def _bar_button(self, text: str, object_name: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName(object_name)
        btn.setMinimumHeight(34)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        btn.clicked.connect(slot)
        return btn

    def _soften_splitter(self, split: QSplitter) -> None:
        """A gap in the window color. The native handle draws a thick bar."""
        split.setHandleWidth(14)
        split.setChildrenCollapsible(False)
        split.setStyleSheet(
            "QSplitter::handle {"
            f"background-color: {BG};"
            "border: none;"
            "}"
            "QSplitter::handle:hover {"
            f"background-color: {BG_ELEVATED};"
            "}"
        )

    def _toolbar_divider(self) -> QFrame:
        line = QFrame()
        line.setObjectName("ToolbarDivider")
        line.setFixedWidth(1)
        line.setMinimumHeight(22)
        return line

    def _tool_toggle(self, text: str, tip: str, checked: bool, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("toolToggle")
        btn.setCheckable(True)
        btn.setToolTip(tip)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setMinimumHeight(28)
        btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        btn.blockSignals(True)
        btn.setChecked(checked)
        btn.blockSignals(False)
        btn.toggled.connect(slot)
        return btn

    def _admin_tools_saved_on(self) -> bool:
        try:
            from core.admin_tools import flag_on
            return flag_on(load_settings().get("admin_tools"), "")
        except Exception:
            return False

    def _default_tools_saved_on(self) -> bool:
        try:
            from core.tools import default_tools_enabled
            return default_tools_enabled()
        except Exception:
            return True

    def _on_default_tools_toggled(self, checked: bool):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "save_settings", None)):
            val = "1" if checked else "0"
            try:
                self.host.save_settings({"default_tools": val}, {})
            except Exception as e:
                self.append_log(f"[WARN] Could not save Default tools toggle: {e}")
            return
        try:
            settings = load_settings()
            settings["default_tools"] = "1" if checked else "0"
            from core.secrets import save_all
            save_all(settings, PROJECT_ROOT)
        except Exception as e:
            self.append_log(f"[WARN] Could not save default tools toggle: {e}")
            self.default_tools_box.blockSignals(True)
            self.default_tools_box.setChecked(not checked)
            self.default_tools_box.blockSignals(False)
            return
        if checked:
            self.append_log("[INFO] Default tools on. Thread, lookup, and context are available.")
        else:
            self.append_log("[INFO] Default tools off. Thread, lookup, and context are left out.")

    def _on_admin_tools_toggled(self, checked: bool):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "save_settings", None)):
            val = "1" if checked else "0"
            try:
                self.host.save_settings({"admin_tools": val}, {})
            except Exception as e:
                self.append_log(f"[WARN] Could not save Admin tools toggle: {e}")
            return
        try:
            settings = load_settings()
            settings["admin_tools"] = "1" if checked else "0"
            from core.secrets import save_all
            save_all(settings, PROJECT_ROOT)
            os.environ["ECHE_ADMIN_TOOLS"] = settings["admin_tools"]
        except Exception as e:
            self.append_log(f"[WARN] Could not save admin tools toggle: {e}")
            self.admin_tools_box.blockSignals(True)
            self.admin_tools_box.setChecked(not checked)
            self.admin_tools_box.blockSignals(False)
            return
        if checked:
            self.append_log(
                "[INFO] Admin tools on. config/admin_tools.md is injected for the owner."
            )
        else:
            self.append_log("[INFO] Admin tools off. The bot will not see that file.")
        settings_box = None
        window = getattr(self, "settings_window", None)
        if window is not None:
            settings_box = getattr(window, "security_admin_box", None)
        if settings_box is not None and settings_box.isChecked() != checked:
            settings_box.blockSignals(True)
            settings_box.setChecked(checked)
            settings_box.blockSignals(False)

    def set_loading(self, busy: bool, message: str = "Working…"):
        """Show the toolbar spinner. A finished job restores the last bot status."""
        try:
            if busy:
                self._loading_depth = getattr(self, "_loading_depth", 0) + 1
                self.loading.set_state("busy", message)
                return
            self._loading_depth = max(0, getattr(self, "_loading_depth", 0) - 1)
            if self._loading_depth == 0:
                self.set_status(
                    getattr(self, "_status_state", "offline"),
                    getattr(self, "_status_text", None),
                )
        except Exception:
            pass

    def _warn_no_provider(self, settings: dict) -> bool:
        from PySide6.QtWidgets import (
            QDialog,
            QVBoxLayout,
            QHBoxLayout,
            QLabel,
            QPushButton,
            QCheckBox,
            QFrame,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle("No SI provider key")
        dlg.setMinimumWidth(440)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        title = QLabel("No inference provider set")
        title.setObjectName("Title")
        lay.addWidget(title)

        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        backend = (settings.get("provider_backend") or "cloud").strip().lower()
        if backend == "openrouter":
            setup = (
                "OpenRouter is selected.\n"
                "1. Open Settings → Provider & Model\n"
                "2. Create a key at openrouter.ai/keys\n"
                "3. Paste it under OpenRouter API Key → Save"
            )
        elif backend == "xai":
            setup = (
                "xAI is selected.\n"
                "Chat uses your Imagine xAI key.\n"
                "1. Open Settings and find the Imagine card\n"
                "2. Add your xAI key there\n"
                "3. Save"
            )
        elif backend == "meta":
            setup = (
                "Meta is selected.\n"
                "1. Open Settings → Provider & Model\n"
                "2. Paste the Meta API key\n"
                "3. Save"
            )
        elif backend == "gemini":
            setup = (
                "Gemini is selected.\n"
                "1. Open Settings → Provider & Model\n"
                "2. Get a key at aistudio.google.com/apikey\n"
                "3. Paste it under Gemini API Key → Save"
            )
        else:
            setup = (
                "Default free setup:\n"
                "1. Open Settings → Provider & Model\n"
                "2. Get a free key at console.groq.com\n"
                "3. Paste it under Provider API Key → Save\n\n"
                "OpenRouter is in the same dropdown if you want that instead."
            )
        body = QLabel(
            "The bot will still start and can run games, bank, music, and other "
            "commands — but it <b>cannot invent chat replies</b> until you add a "
            "provider key.\n\n"
            f"{setup}"
        )
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        cl.addWidget(body)
        lay.addWidget(card)

        dont = QCheckBox("Do not show this warning again")
        lay.addWidget(dont)

        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton("Cancel")
        cancel.setObjectName("ghost")
        cancel.clicked.connect(dlg.reject)
        row.addWidget(cancel)
        cont = QPushButton("Run without SI chat")
        cont.setObjectName("primary")
        cont.clicked.connect(dlg.accept)
        row.addWidget(cont)
        lay.addLayout(row)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            self.append_log("[INFO] Run cancelled (no provider key).")
            return False

        if dont.isChecked():
            try:
                payload = dict(settings)
                payload["suppress_no_provider_warn"] = "1"
                from core.secrets import save_all
                save_all(payload, PROJECT_ROOT)
                self.append_log("[INFO] Will not show the no-provider warning again.")
            except Exception as e:
                self.append_log(f"[WARN] Could not save preference: {e}")

        self.append_log(
            "[WARN] Starting without provider API key — chat inference disabled."
        )
        return True

    def on_donate_clicked(self):
        from PySide6.QtGui import QDesktopServices, QGuiApplication
        from PySide6.QtCore import QUrl
        from PySide6.QtWidgets import (
            QDialog,
            QVBoxLayout,
            QHBoxLayout,
            QLabel,
            QPushButton,
            QLineEdit,
            QFrame,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle(f"{APP_TITLE.split(' v')[0]} — tip jar")
        dlg.setMinimumWidth(480)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        title = QLabel("pls donate, im poor")
        title.setObjectName("Title")
        lay.addWidget(title)
        sub = QLabel("single dad btw...")
        sub.setObjectName("Subtitle")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        cash = QFrame()
        cash.setObjectName("Card")
        cl = QVBoxLayout(cash)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.addWidget(self._donate_section_title("Cash App"))
        tag = QLabel(f"Cashtag: {CASHAPP_TAG}")
        tag.setObjectName("FieldLabel")
        cl.addWidget(tag)
        crow = QHBoxLayout()
        open_cash = QPushButton(f"Open {CASHAPP_TAG}")
        open_cash.setObjectName("primary")
        open_cash.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(CASHAPP_URL))
        )
        crow.addWidget(open_cash)
        copy_cash = QPushButton("Copy cashtag")
        copy_cash.setObjectName("ghost")
        copy_cash.clicked.connect(
            lambda: (
                QGuiApplication.clipboard().setText(CASHAPP_TAG),
                self.append_log(f"[INFO] Copied Cash App {CASHAPP_TAG}"),
            )
        )
        crow.addWidget(copy_cash)
        crow.addStretch()
        cl.addLayout(crow)
        lay.addWidget(cash)

        btc = QFrame()
        btc.setObjectName("Card")
        bl = QVBoxLayout(btc)
        bl.setContentsMargins(14, 12, 14, 12)
        bl.addWidget(self._donate_section_title("Bitcoin (on-chain)"))
        bl.addWidget(
            QLabel(
                "Send BTC to this address from any wallet "
                "(Electrum, BlueWallet, Sparrow, mobile apps, exchange withdraw):"
            )
        )
        addr = QLineEdit(BTC_ADDRESS)
        addr.setReadOnly(True)
        addr.setMinimumHeight(34)
        bl.addWidget(addr)
        brow = QHBoxLayout()
        copy_btc = QPushButton("Copy address")
        copy_btc.setObjectName("primary")
        copy_btc.clicked.connect(
            lambda: (
                QGuiApplication.clipboard().setText(BTC_ADDRESS),
                self.append_log("[INFO] Copied BTC address to clipboard"),
            )
        )
        brow.addWidget(copy_btc)
        brow.addStretch()
        bl.addLayout(brow)
        lay.addWidget(btc)

        close = QPushButton("Close")
        close.setObjectName("ghost")
        close.clicked.connect(dlg.accept)
        lay.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dlg.exec()

    def _donate_section_title(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setObjectName("CardTitle")
        return lab

    def _build_local_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        title_row = QHBoxLayout()
        label = QLabel("LOCAL")
        label.setObjectName("PanelTitle")
        title_row.addWidget(label)
        title_row.addStretch()
        self.local_clear_btn = QPushButton("Clear")
        self.local_clear_btn.setObjectName("ghost")
        self.local_clear_btn.clicked.connect(self._on_local_clear)
        title_row.addWidget(self.local_clear_btn)
        layout.addLayout(title_row)

        self.local_output = QTextEdit()
        self.local_output.setReadOnly(True)
        self.local_output.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.local_output, stretch=1)

        self.local_input = LocalChatInput()
        self.local_input.setPlaceholderText("Local chat — not Discord.")
        self.local_input.setFixedHeight(72)
        self.local_input.submit.connect(self._on_local_send)
        layout.addWidget(self.local_input)

        row = QHBoxLayout()
        row.addStretch()
        self.local_send_btn = QPushButton("Send")
        self.local_send_btn.setObjectName("primary")
        self.local_send_btn.clicked.connect(self._on_local_send)
        row.addWidget(self.local_send_btn)
        layout.addLayout(row)
        return frame

    def _reload_local_transcript(self) -> None:
        if not hasattr(self, "local_output") or self.local_output is None:
            return
        self.local_output.clear()
        try:
            from core.local_chat_memory import load_turns
            turns = load_turns()
        except Exception as e:
            self.local_output.append(f"(could not load local history: {e})")
            return
        for t in turns:
            role = (t.get("role") or "user").lower()
            content = (t.get("content") or "").strip()
            if not content:
                continue
            who = "You" if role == "user" else "Eche"
            self.local_output.append(f"{who}: {content}")
        sb = self.local_output.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _on_local_send(self) -> None:
        text = self.local_input.toPlainText().strip()
        if not text:
            return
        if self._local_worker is not None and self._local_worker.isRunning():
            return

        self.local_input.clear()
        self.local_output.append(f"You: {text}")
        try:
            from core.local_chat_memory import append_turn
            append_turn("user", text)
        except Exception as e:
            self.local_output.append(f"(save user turn failed: {e})")

        self.local_send_btn.setEnabled(False)
        self.local_input.setEnabled(False)

        self._local_worker = LocalChatWorker(text, self)
        self._local_worker.finished_ok.connect(self._on_local_reply)
        self._local_worker.finished_err.connect(self._on_local_err)
        self._local_worker.finished.connect(self._on_local_worker_done)
        self._local_worker.start()

    def _on_local_reply(self, reply: str) -> None:
        reply = (reply or "").strip() or "(empty)"
        self.local_output.append(f"Eche: {reply}")
        try:
            from core.guardrails import is_refusal_text
            from core.local_chat_memory import append_turn
            if not is_refusal_text(reply):
                append_turn("assistant", reply)
        except Exception as e:
            self.local_output.append(f"(save assistant turn failed: {e})")
        sb = self.local_output.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _on_local_err(self, err: str) -> None:
        self.local_output.append(f"(local error: {err})")

    def _on_local_worker_done(self) -> None:
        self.local_send_btn.setEnabled(True)
        self.local_input.setEnabled(True)
        self._local_worker = None

    def _on_local_clear(self) -> None:
        try:
            from core.local_chat_memory import clear_turns
            clear_turns()
        except Exception as e:
            try:
                from core.audit import safe_activity
                safe_activity(
                    "desktop-chat",
                    action="clear-history",
                    outcome="error",
                    error_type=type(e).__name__,
                )
            except Exception:
                pass
            self.local_output.append(f"(clear failed: {e})")
            return
        self.local_output.clear()
        try:
            from core.audit import safe_activity
            safe_activity("desktop-chat", action="clear-history", outcome="success")
        except Exception:
            pass

    def _panel(self, title: str, body: QWidget) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        label = QLabel(title.upper())
        label.setObjectName("PanelTitle")
        layout.addWidget(label)
        body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(body)
        return frame

    def set_status(self, state: str, text: str | None = None):
        labels = {
            "offline": "Offline",
            "online": "Bot online",
            "error": "Error",
            "busy": "Working…",
        }
        msg = text or labels.get(state, "")
        if msg.startswith("● "):
            msg = msg[2:]
        if state not in ("busy", "starting"):
            self._status_state = state
            self._status_text = text
        if getattr(self, "_loading_depth", 0) > 0 and state not in ("busy", "starting"):
            return
        try:
            # Steady states are the light only. A busy job can still name itself.
            # Startup is a spinner with no words.
            if state == "online":
                self.loading.set_state("online", "")
            elif state == "starting":
                self.loading.set_state("busy", "")
            elif state == "busy":
                self.loading.set_state("busy", msg)
            elif state == "error":
                self.loading.set_state("error", "")
            else:
                self.loading.set_state("offline", "")
        except Exception:
            pass

    def _bot_is_running(self) -> bool:
        proc = getattr(self, "bot_process", None)
        return proc is not None and proc.poll() is None

    def _raise_error_light(self) -> None:
        """Show red even if a spinner was covering the light."""
        self._loading_depth = 0
        self.set_status("error")

    def _settle_error_light(self) -> None:
        """After the error window closes, green means the bot is still up."""
        if self._bot_is_running():
            self.set_status("online")

    def _present_failure(self, text: str, **kwargs) -> None:
        self._raise_error_light()
        present_failure(self, text, **kwargs)
        self._settle_error_light()

    def on_run_clicked(self):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "start_bot", None)):
            self.host.start_bot()
            return
        global BOT_STARTED

        if BOT_STARTED:
            self.append_log("[WARN] Bot already started.")
            return

        if self.bot_process and self.bot_process.poll() is None:
            self.append_log("[WARN] Bot process still running.")
            BOT_STARTED = True
            self.set_status("online")
            return

        settings = load_settings()
        token = (settings.get("discord_token") or "").strip()
        if not token:
            token = (os.environ.get("DISCORD_TOKEN") or "").strip()
        if not token:
            self._raise_error_light()
            show_error(
                self,
                "Discord token is missing",
                "No bot token was found in secure storage or the environment.",
                hint="Open Settings → Discord, paste your bot token, then Save and Run again.",
            )
            self.append_log("[ERROR] Discord token not set.")
            self._settle_error_light()
            return

        from core.home_id import parse_home_server_id

        home_raw = (settings.get("home_server_id") or "").strip() or (
            os.environ.get("HOME_SERVER_ID") or ""
        ).strip()
        home_id = parse_home_server_id(home_raw)
        if not home_id:
            self._raise_error_light()
            show_error(
                self,
                "Home Server ID is missing" if not home_raw else "Home Server ID is not a server ID",
                "The bot needs a Discord guild (server) ID for memory and context."
                if not home_raw
                else "That value is not a server ID. A server icon link is ok; other text is not.",
                hint=(
                    "Open Settings → Discord and set Home Server ID.\n"
                    "Discord → Settings → Advanced → Developer Mode, then "
                    "right-click the server name → Copy Server ID."
                ),
            )
            self.append_log("[ERROR] HOME_SERVER_ID not set." if not home_raw else f"[ERROR] HOME_SERVER_ID invalid: {home_raw}")
            self._settle_error_light()
            return
        home = str(home_id)

        backend = (settings.get("provider_backend") or "cloud").strip().lower()
        if backend in ("ollama", "llamacpp"):
            provider_key = "local"
        elif backend == "xai":
            from core.providers.registry import key_for
            provider_key = key_for("xai")
        elif backend == "meta":
            from core.providers.registry import key_for
            provider_key = (settings.get("meta_api_key") or "").strip() or key_for("meta")
        elif backend == "gemini":
            from core.providers.registry import key_for
            provider_key = (settings.get("gemini_api_key") or "").strip() or key_for("gemini")
        elif backend == "openrouter":
            provider_key = (settings.get("openrouter_api_key") or "").strip() or (
                os.environ.get("OPENROUTER_API_KEY") or ""
            ).strip()
        else:
            provider_key = (settings.get("inf_api_key") or "").strip() or (
                os.environ.get("GROQ_API_KEY") or ""
            ).strip()

        # Ollama and llama.cpp do not need a cloud API key.
        if backend not in ("ollama", "llamacpp") and not provider_key:
            suppress = (settings.get("suppress_no_provider_warn") or "").strip() in (
                "1", "true", "yes", "on",
            )
            if not suppress and not self._warn_no_provider(settings):
                return

        # One chat llama-server per install: the bot loads its own, so the one
        # desktop chat started in this window is stopped first. Servers left by
        # an earlier bot that died before cleaning up are stopped too.
        release_llama_servers("bot-start", self.append_log)

        env = os.environ.copy()
        from core.secrets import ENV_MAP
        for key, env_name in ENV_MAP.items():
            val = (settings.get(key) or "").strip()
            if val:
                env[env_name] = val

        # Force backend + model explicitly (after the ENV_MAP loop).
        # ECHE_RUNTIME_URL is copied with the process environment and left as the host set it.
        apply_provider_env(env, settings)

        env["DISCORD_TOKEN"] = token
        env["HOME_SERVER_ID"] = home
        from core.admin_tools import flag_on
        env["ECHE_ADMIN_TOOLS"] = "1" if flag_on(settings.get("admin_tools"), "") else "0"
        env["ECHE_OWNER_ID"] = (settings.get("owner_id") or "").strip()
        env["ECHE_RUNNING"] = "BOT"
        env["ECHE_GUI_BRIDGE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["ECHE_USER_ROOT"] = PROJECT_ROOT
        if not is_frozen():
            env["PYTHONPATH"] = os.pathsep.join(
                p for p in [
                    PROJECT_ROOT,
                    os.path.dirname(PROJECT_ROOT),
                    env.get("PYTHONPATH", ""),
                ] if p
            )

        if is_frozen():
            bot_cmd = [sys.executable, "--bot"]
            launch_label = "Eche.exe --bot"
        else:
            bot_cmd = [sys.executable, "-u", "-m", "core.eche"]
            launch_label = "core.eche"

        self.append_log(f"[INFO] Starting bot ({launch_label})...")
        self.set_status("starting")
        self._tb_buffer.clear()
        self._tb_active = False

        startupinfo = None
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE

        try:
            self.bot_process = subprocess.Popen(
                bot_cmd,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE,
                text=True,
                bufsize=1,
                startupinfo=startupinfo,
            )
            self.append_log(f"[INFO] Bot process started with PID: {self.bot_process.pid}")
            try:
                from core.audit import safe_activity
                safe_activity("bot-run", action="run", outcome="success")
            except Exception:
                pass
        except Exception as e:
            tb = traceback.format_exc()
            self.append_log(f"[ERROR] Failed to start bot: {e}\n{tb}")
            self.set_loading(False)
            self._present_failure(tb, log_fn=None, default_title="Failed to start bot")
            try:
                from core.audit import safe_activity
                safe_activity("bot-run", action="run", outcome="error", error_type=type(e).__name__)
            except Exception:
                pass
            return

        BOT_STARTED = True
        self.reader_thread = BotReaderThread(self.bot_process)
        self.reader_thread.line_received.connect(self.handle_bot_output)
        self.reader_thread.finished.connect(self._on_reader_finished)
        self.reader_thread.start()

        if self.cog_manager_window:
            self.cog_manager_window.set_bot_process(self.bot_process)

    def on_stop_clicked(self):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "stop_bot", None)):
            self.host.stop_bot()
            return
        global BOT_STARTED
        self.append_log("[INFO] Stopping bot...")

        if self.reader_thread:
            try:
                self.reader_thread.stop()
                self.reader_thread.wait(2000)
            except Exception as e:
                self.append_log(f"[WARN] Error stopping reader thread: {e}")
            self.reader_thread = None

        # Snapshot the bot's llama-servers first. terminate() on Windows skips the
        # bot's atexit, and a child that outlives its parent loses its parent link.
        llama_left = []
        try:
            from core.runtime.proc_guard import llama_children

            if self.bot_process is not None:
                llama_left = llama_children(getattr(self.bot_process, "pid", None))
        except Exception as e:
            self.append_log(f"[WARN] Could not list the bot's llama-server processes: {e}")

        if self.bot_process and self.bot_process.poll() is None:
            try:
                self.bot_process.terminate()
            except Exception as e:
                self.append_log(f"[WARN] Error terminating bot process: {e}")
            try:
                self.bot_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.append_log("[WARN] Bot process did not terminate, killing...")
                try:
                    self.bot_process.kill()
                except Exception as e:
                    self.append_log(f"[WARN] Error killing bot process: {e}")

        bot_markers = (
            "-m core.eche", "core\\eche.py", "core/eche.py",
            "run\\run_bot.py", "run/run_bot.py", "--bot", "Eche.exe", "Eche_app.exe"
        )
        for proc in (psutil.process_iter(["pid", "name", "cmdline"]) if psutil is not None else []):
            try:
                if proc.pid == os.getpid():
                    continue
                cmd = proc.info["cmdline"]
                if not cmd:
                    continue
                cmd_str = " ".join(cmd).lower()
                is_bot_cmd = any(marker in cmd_str for marker in bot_markers)
                if is_bot_cmd:
                    self.append_log(
                        f"[INFO] Killing stray bot process PID: {proc.pid} ({' '.join(cmd)})"
                    )
                    proc.kill()
            except Exception as e:
                self.append_log(f"[WARN] Could not kill process PID {proc.pid}: {e}")

        try:
            from core.runtime.proc_guard import reap_orphans, stop_processes

            # Normally the kill-on-close job already ended them with the bot.
            stop_processes(llama_left, log=self.append_log)
            # Servers recorded by a bot that is gone now (this one or an earlier one).
            reap_orphans(PROJECT_ROOT, log=self.append_log)
        except Exception as e:
            self.append_log(f"[WARN] Could not stop the bot's llama-server: {e}")

        self.bot_process = None
        BOT_STARTED = False
        self.set_status("offline")
        self.append_log("[INFO] Bot stopped.")
        try:
            from core.audit import safe_activity
            safe_activity("bot-run", action="stop", outcome="success")
        except Exception:
            pass

    def shutdown_for_update(self):
        """Stop the bot and quit so the detached update script can replace Eche.exe."""
        try:
            from core.audit import safe_activity, close as close_audit
            safe_activity("shutdown", kind="gui-update", outcome="success")
            close_audit()
        except Exception:
            pass
        self.append_log("[update] Closing Eche so the update can replace the running files.")
        try:
            self.on_stop_clicked()
        except Exception as e:
            self.append_log(f"[WARN] Error stopping bot before update: {e}")
        # A llama-server holding Eche's DLLs blocks the update's file swap.
        release_llama_servers("update", self.append_log)
        app = QApplication.instance()
        if app is not None:
            QTimer.singleShot(400, app.quit)

    def prepare_for_update(self):
        global BOT_STARTED
        self._bot_was_running_before_update = bool(
            self.bot_process and self.bot_process.poll() is None
        )
        self.append_log("[INFO] Preparing for update: stopping bot if running.")
        self.set_status("starting")
        try:
            self.on_stop_clicked()
        except Exception as e:
            self.append_log(f"[WARN] Error stopping bot before update: {e}")

        try:
            from gui.widgets.terminalwindow import TerminalWindow
            self.term_win = TerminalWindow(title="Eche Updater & Builder")
            self.term_win.show()
            self.term_win.raise_()
            self.term_win.activateWindow()
            self.term_win.append_line("[INFO] Starting update and build process...")
        except Exception as e:
            self.append_log(f"[WARN] Could not open terminal window: {e}")

        try:
            if self.settings_window:
                self.settings_window.close()
                self.settings_window = None
        except Exception:
            pass

        try:
            if self.cog_manager_window:
                self.cog_manager_window.close()
                self.cog_manager_window = None
        except Exception:
            pass

        try:
            if self.context_window:
                self.context_window.close()
                self.context_window = None
        except Exception:
            pass

        try:
            if self.reasoning_window:
                self.reasoning_window.close()
                self.reasoning_window = None
        except Exception:
            pass

        try:
            self.hide()
        except Exception:
            pass

    def finish_update_restart(self):
        if getattr(self, "_bot_was_running_before_update", False):
            self.append_log("[INFO] Update complete: restarting bot.")
            try:
                self.on_run_clicked()
            except Exception as e:
                self.append_log(f"[WARN] Error restarting bot after update: {e}")
        else:
            self.append_log("[INFO] Update complete (bot was not running).")

    def handle_bot_output(self, line: str):
        try:
            raw = "" if line is None else str(line).rstrip("\n")
            if not raw.strip():
                if self._tb_active:
                    self._flush_traceback_buffer()
                return

            event = None
            data = {}
            stripped = raw.lstrip()
            if stripped.startswith("{"):
                try:
                    import json
                    obj = json.loads(stripped)
                    if isinstance(obj, dict) and "event" in obj:
                        event = obj.get("event")
                        data = obj.get("data") or {}
                except Exception:
                    event = None

            if event is None:
                self._handle_plain_line(raw)
                return

            if event == "tool":
                self.append_tool_log(
                    str(data.get("name") or "tool"),
                    str(data.get("user") or "someone"),
                    str(data.get("detail") or ""),
                )
            elif event == "log":
                msg = data.get("message", "")
                channel = data.get("channel", "")
                text = f"[{channel}] {msg}" if channel else str(msg)
                self.append_log(text)
                if looks_like_traceback(str(msg)) or match_config_hint(str(msg)):
                    self._present_failure(str(msg), log_fn=None)
            elif event == "error":
                msg = str(data.get("message") or "")
                self.append_log(f"[ERROR] {msg}")
                if msg:
                    self._present_failure(msg, log_fn=None)
            elif event == "fatal":
                msg = str(data.get("message") or "Bot failed to start")
                self.append_log(f"[FATAL] {msg}")
                self.set_loading(False)
                self._present_failure(msg, log_fn=None)
            elif event == "ready":
                user = data.get("user", "")
                label = f"Bot online · {user}" if user else "Bot online"
                self.set_status("online", label)
                self.append_log(
                    f"[INFO] Bot ready as {user}." if user else "[INFO] Bot ready."
                )
            elif event == "chat":
                self._append_panel(self.chat_output, data.get("text", ""))
            elif event == "reasoning":
                self.note_reasoning(
                    str(data.get("provider") or ""),
                    str(data.get("model") or ""),
                    str(data.get("text") or ""),
                )
            elif event in ("cog_list", "status"):
                loaded = data.get("loaded")
                if (
                    loaded is not None
                    and self.cog_manager_window
                    and hasattr(self.cog_manager_window, "apply_cog_list")
                ):
                    self.cog_manager_window.apply_cog_list(loaded)
            elif event == "gpu_queue":
                # core/local_queue status: {"running": {model, label} | None, "waiting": n, "loaded": [...]}.
                # Kept for a status widget; the notable moments already arrive as [gpu] log lines.
                self.gpu_queue_status = dict(data or {})
            elif event == "unifier_update":
                # The chat pane is the conversation. The prompt stays out of it.
                pass
            else:
                self.append_log(raw)
        except Exception as e:
            try:
                self.append_log(f"[WARN] Error handling bot output: {e}")
            except Exception:
                pass

    def _handle_plain_line(self, raw: str) -> None:
        if raw.startswith("Traceback (most recent call last)"):
            self._tb_active = True
            self._tb_buffer = [raw]
            self.append_log(raw)
            return

        if self._tb_active:
            self._tb_buffer.append(raw)
            self.append_log(raw)
            stripped = raw.strip()
            if (
                stripped
                and not stripped.startswith("File ")
                and not stripped.startswith("~")
                and not raw.startswith(" ")
                and not raw.startswith("\t")
                and (
                    "Error" in stripped
                    or "Exception" in stripped
                    or "Error:" in stripped
                    or stripped.endswith("Error")
                )
            ):
                self._flush_traceback_buffer()
            return

        self.append_log(raw)
        if "HOME_SERVER_ID is not set" in raw or "DISCORD_TOKEN missing" in raw:
            self._present_failure(raw, log_fn=None)

    def _flush_traceback_buffer(self) -> None:
        if not self._tb_buffer:
            self._tb_active = False
            return
        text = "\n".join(self._tb_buffer)
        self._tb_buffer.clear()
        self._tb_active = False
        self._present_failure(text, log_fn=None, default_title="Code error")

    def _append_panel(self, widget, text: str):
        if widget is None or text is None:
            return
        try:
            from core.secrets import scrub_text
            text = scrub_text(str(text), PROJECT_ROOT)
        except Exception:
            text = str(text)
        text = text.rstrip("\n")
        if not text:
            return
        ts = time.strftime("%H:%M:%S")
        widget.append(f"[{ts}] {text}")
        sb = widget.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _on_reader_finished(self):
        global BOT_STARTED
        if self._tb_active:
            self._flush_traceback_buffer()
        if self.bot_process and self.bot_process.poll() is not None:
            code = self.bot_process.returncode
            self.append_log(f"[INFO] Bot process exited with code: {code}.")
            self.bot_process = None
            BOT_STARTED = False
            self.set_status("offline" if code == 0 else "error")
            self.set_loading(False)
        else:
            self.append_log("[INFO] Bot output reader finished.")
            self.set_loading(False)

    def show_view(self, view: str = "control", page: str | None = None) -> None:
        if self.view_stack is None:
            return
        is_settings = (view == "settings")
        self.view_stack.setCurrentIndex(1 if is_settings else 0)
        if hasattr(self, "view_control_btn"):
            self.view_control_btn.setChecked(not is_settings)
        if hasattr(self, "settings_button") and self.settings_button.isCheckable():
            self.settings_button.setChecked(is_settings)
        if is_settings and page is not None and self.settings_window is not None:
            self.settings_window.show_page(page)

    def on_settings_clicked(self, page=None):
        # A normal click passes False. Only a page name changes the opening tab.
        if not isinstance(page, str):
            page = None
        if getattr(self, "host", None) is not None and self.view_stack is not None:
            if page is None and self.view_stack.currentIndex() == 1:
                self.show_view("control")
                return
            self.show_view("settings", page=page)
            return
        self.settings_window = SettingsWindow(main_window=self)
        if page:
            self.settings_window.show_page(page)
        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()

    def on_update_clicked(self):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "update_backend", None)):
            self.host.update_backend()
            return
        self.on_settings_clicked("updates")

    def open_economy_window(self):
        if not getattr(self, "economy_window", None):
            from gui.widgets.economywindow import EconomyWindow
            self.economy_window = EconomyWindow(main_window=self)
        self.economy_window.show()
        self.economy_window.raise_()
        self.economy_window.activateWindow()

    def on_unifier_clicked(self):
        try:
            from core.paths import readable_core_file
            path = readable_core_file("builder.py")
        except Exception:
            path = BUILDER_FILE_PATH
        self.append_log(f"[INFO] Opening Unifier: {path}")
        try:
            self.unifier_window.load_file_content(path)
            self.unifier_window.show()
            self.unifier_window.raise_()
            self.unifier_window.activateWindow()
        except Exception as e:
            error_msg = f"[ERROR] Failed to open Unifier: {e}\n{traceback.format_exc()}"
            self.append_log(error_msg)
            self._present_failure(error_msg, log_fn=None)

    def on_cog_manager_clicked(self):
        if getattr(self, "host", None) is not None and callable(getattr(self.host, "send_command", None)):
            from gui.hosted import HostedCogsDialog

            if self._hosted_cogs_dialog is None:
                self._hosted_cogs_dialog = HostedCogsDialog(
                    self.host.send_command,
                    self._hosted_known_cogs,
                    parent=self,
                )
            self._hosted_cogs_dialog.show()
            self._hosted_cogs_dialog.raise_()
            self._hosted_cogs_dialog.activateWindow()
            self.host.send_command("LIST_COGS")
            return
        if not self.cog_manager_window:
            self.cog_manager_window = CogManagerWindow(
                bot_process=self.bot_process,
                main_window=self,
            )
        else:
            self.cog_manager_window.set_bot_process(self.bot_process)

        if not self.bot_process or self.bot_process.poll() is not None:
            self.append_log(
                "[INFO] Cog browser opened (bot offline — toggles disabled until Run)."
            )

        self.cog_manager_window.show()
        self.cog_manager_window.raise_()
        self.cog_manager_window.activateWindow()

    def open_context_editor(self):
        if not self.context_window:
            from gui.widgets.contexteditor import ContextEditorWindow
            self.context_window = ContextEditorWindow(main_window=self)
        self.context_window.show()
        self.context_window.raise_()
        self.context_window.activateWindow()

    def note_reasoning(self, provider: str, model: str, text: str) -> None:
        body = str(text or "").strip()
        if not body:
            return
        from datetime import datetime
        stamp = datetime.now().strftime("%H:%M:%S")
        who = " · ".join(
            part for part in (str(provider or "").strip(), str(model or "").strip()) if part
        )
        head = f"{stamp}  {who}".rstrip()
        self._reasoning_lines.append(f"{head}\n{body}")
        self._reasoning_lines = self._reasoning_lines[-40:]
        window = self.reasoning_window
        if window is not None:
            try:
                window.set_entries(self._reasoning_lines)
            except Exception:
                self.reasoning_window = None

    def clear_reasoning(self) -> None:
        self._reasoning_lines = []
        window = self.reasoning_window
        if window is not None:
            window.set_entries([])

    def open_reasoning_window(self):
        if not self.reasoning_window:
            from gui.widgets.reasoningwindow import ReasoningWindow
            self.reasoning_window = ReasoningWindow(on_clear=self.clear_reasoning)
        self.reasoning_window.set_entries(self._reasoning_lines)
        self.reasoning_window.show()
        self.reasoning_window.raise_()
        self.reasoning_window.activateWindow()

    def on_unifier_content_saved(self, path: str, content: str):
        self.append_log(f"[INFO] Content saved to: {path}")
        if path == BUILDER_FILE_PATH:
            self.append_log(
                "[INFO] Builder file updated. Bot may need to be restarted for changes to take effect."
            )

    def append_log(self, text: str):
        try:
            from core.secrets import scrub_text
            text = scrub_text(str(text), PROJECT_ROOT)
        except Exception:
            pass

        self.log_output.append_line(text)
        self._write_log_file(text)

    def append_tool_log(self, name: str, user: str, detail: str):
        name = " ".join(str(name or "tool").split()) or "tool"
        user = " ".join(str(user or "someone").split()) or "someone"
        summary = f"Eche used tool {name} for {user}"
        detail = str(detail or "").strip() or "(no output)"
        try:
            from core.secrets import scrub_text
            summary = scrub_text(summary, PROJECT_ROOT)
            detail = scrub_text(detail, PROJECT_ROOT)
        except Exception:
            pass
        self.log_output.append_tool(summary, detail)
        self._write_log_file(summary + "\n" + detail)

    def _write_log_file(self, text: str) -> None:
        try:
            with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception as e:
            print(f"FATAL ERROR: Could not write to log file {LOG_FILE_PATH}: {e}")
            print(f"Log write failure: {text}", file=sys.stderr)

    def save_logs_to_file(self):
        log_content = self.log_output.plain_text()
        try:
            with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
                f.write(log_content)
            print(f"GUI logs saved to {LOG_FILE_PATH}")
        except Exception as e:
            print(f"FATAL ERROR: Could not save GUI logs to {LOG_FILE_PATH}: {e}")

    # ---- Hosted (Waerhouse) helpers ----------------------------------
    def _build_hosted_feed_panel(self) -> QFrame:
        from gui.hosted import FEED_CHIPS

        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)
        lbl = QLabel("LOGS / FEED")
        lbl.setObjectName("PanelTitle")
        bar.addWidget(lbl)
        for name in FEED_CHIPS:
            chip = QPushButton(name)
            chip.setObjectName("echeChip" + name[:1].upper() + name[1:])
            chip.setCheckable(True)
            chip.setChecked(True)
            chip.toggled.connect(lambda _checked: self._render_hosted_feed())
            self._feed_chips[name] = chip
            bar.addWidget(chip)
        bar.addStretch(1)
        self.float_btn = QPushButton("Pop out")
        self.float_btn.setObjectName("echePopOut")
        self.float_btn.setToolTip("Open the live feed in its own window.")
        self.float_btn.clicked.connect(self._pop_feed)
        bar.addWidget(self.float_btn)
        layout.addLayout(bar)

        self._feed_home = QVBoxLayout()
        self._feed_home.setContentsMargins(0, 0, 0, 0)
        self._feed_home.addWidget(self.log_output)
        layout.addLayout(self._feed_home, 1)
        return frame

    def _pop_feed(self) -> None:
        from gui.hosted import FeedPopDialog

        if self._feed_pop is not None:
            self._feed_pop.raise_()
            self._feed_pop.activateWindow()
            return
        self._feed_home.removeWidget(self.log_output)
        pop = FeedPopDialog(self._return_feed, parent=self)
        pop.box.addWidget(self.log_output)
        self._feed_pop = pop
        self.float_btn.setText("Docked in window")
        self.float_btn.setEnabled(False)
        pop.show()

    def _return_feed(self) -> None:
        pop = self._feed_pop
        self._feed_pop = None
        if pop is not None:
            pop.box.removeWidget(self.log_output)
        self._feed_home.addWidget(self.log_output)
        self.log_output.show()
        if hasattr(self, "float_btn"):
            self.float_btn.setText("Pop out")
            self.float_btn.setEnabled(True)

    def _render_hosted_feed(self) -> None:
        active = {name for name, chip in self._feed_chips.items() if chip.isChecked()}
        lines = [entry["text"] for entry in self._feed_entries if entry["chip"] in active]
        self.log_output.clear()
        for line in lines[-2000:]:
            self.log_output.append_line(line)

    def _append_hosted_feed(self, text: str, chip: str = "log") -> None:
        self._feed_entries.append({"chip": chip, "text": text})
        if len(self._feed_entries) > 2000:
            self._feed_entries = self._feed_entries[-2000:]
        btn = self._feed_chips.get(chip)
        if btn is None or btn.isChecked():
            self.log_output.append_line(text)

    def _hosted_known_cogs(self) -> list[str]:
        root_fn = getattr(self.host, "backend_root", None) if self.host is not None else None
        root = root_fn() if callable(root_fn) else None
        if not root:
            return []
        folder = os.path.join(str(root), "cogs")
        if not os.path.isdir(folder):
            return []
        found = []
        for dirpath, _dirnames, filenames in os.walk(folder):
            for fname in sorted(filenames):
                if not fname.endswith(".py") or fname == "__init__.py":
                    continue
                rel = os.path.relpath(os.path.join(dirpath, fname), folder)
                mod = "cogs." + os.path.splitext(rel)[0].replace(os.sep, ".")
                low = mod.lower()
                if "relay" in low or "launcher" in low:
                    continue
                try:
                    from core.media_scan import module_is_blocked
                    from core.denied_modules import is_denied_module
                    if module_is_blocked(mod) or is_denied_module(mod):
                        continue
                except Exception:
                    pass
                if False:
                    continue
                found.append(mod)
        return sorted(set(found))

    def _on_hosted_dm(self) -> None:
        if self.host is not None and callable(getattr(self.host, "open_dm", None)):
            self.host.open_dm()

    def _on_hosted_quick_reasoning(self, checked: bool) -> None:
        if self.settings_window is not None and hasattr(self.settings_window, "reasoning_box"):
            box = self.settings_window.reasoning_box
            if box.isChecked() != checked:
                box.blockSignals(True)
                box.setChecked(checked)
                box.blockSignals(False)
        if self.host is not None and callable(getattr(self.host, "save_settings", None)):
            backend = "cloud"
            if self.settings_window is not None and hasattr(self.settings_window, "provider_combo"):
                backend = self.settings_window.provider_combo.currentData() or "cloud"
            key_map = {
                "cloud": "cloud_reasoning",
                "ollama": "ollama_reasoning",
                "openrouter": "openrouter_reasoning",
                "xai": "xai_reasoning",
                "meta": "meta_reasoning",
                "gemini": "cloud_reasoning",
                "llamacpp": "ollama_reasoning",
            }
            key = key_map.get(backend, "cloud_reasoning")
            try:
                self.host.save_settings({key: "1" if checked else "0"}, {})
            except Exception as exc:
                self._append_hosted_feed(f"[WARN] Could not save reasoning toggle: {exc}", "errors")

    def _on_hosted_announce(self) -> None:
        if self.host is None or not callable(getattr(self.host, "send_command", None)):
            return
        text, ok = QInputDialog.getText(self, "Announce", "Message to announce through Eche:")
        if ok and text.strip():
            self.host.send_command("ANNOUNCE " + text.strip())

    def _on_hosted_unlock(self) -> None:
        if self.host is None or not callable(getattr(self.host, "send_command", None)):
            return
        reply = QMessageBox.question(
            self,
            "Unlock memory",
            "Unlock Eche's memory?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.host.send_command("UNLOCK_MEMORY")

    def _on_hosted_reset(self) -> None:
        if self.host is None or not callable(getattr(self.host, "send_command", None)):
            return
        text, ok = QInputDialog.getText(
            self,
            "Reset memory",
            "This wipes Eche's conversation memory and cannot be undone.\nType RESET to confirm:",
        )
        if ok and text.strip() == "RESET":
            self.host.send_command("RESET_MEMORY")

    def set_hosted_backend_label(self, text: str) -> None:
        if hasattr(self, "backend_label"):
            self.backend_label.setText(str(text or ""))

    def set_hosted_gpu_holder(self, text: str) -> None:
        if self._hosted_status is not None:
            self._hosted_status.gpu_holder_label.setText(str(text or "GPU: —"))

    def take_event(self, event: dict) -> None:
        """Accept a structured event dict from Waerhouse's EcheProcess stream."""
        if not isinstance(event, dict):
            return
        kind = str(event.get("event") or "log")
        data = event.get("data")
        st = self._hosted_status

        if kind == "ready" and isinstance(data, dict):
            guilds = data.get("guilds", "—")
            latency = data.get("latency_ms", "—")
            if st is not None:
                st.ready_label.setText("Ready: online")
                st.guilds_label.setText(f"Guilds: {guilds}")
                st.latency_label.setText(f"Latency: {latency} ms")
                st.set_card_value("discord", "Online")
                st.set_card_value("guilds", f"{guilds} guilds")
                st.set_card_value("latency", f"{latency} ms")
            self.set_status("online")
            self._append_hosted_feed(f"[READY] {guilds} guilds, {latency} ms", "log")
            return

        if kind == "music" and isinstance(data, dict):
            title = str(data.get("title") or data.get("state") or "—")
            if st is not None:
                st.music_label.setText(f"Music: {title}")
                st.set_card_value("music", title)
            self._append_hosted_feed(f"[MUSIC] {title}", "log")
            return

        if kind == "gpu_queue" and isinstance(data, dict):
            running = data.get("running")
            run = str(running.get("label") or running.get("model") or "running") if isinstance(running, dict) else (str(running) if running else "idle")
            waiting = data.get("waiting", 0)
            loaded = data.get("loaded") or []
            count = len(loaded) if isinstance(loaded, list) else loaded
            notice = " ".join(str(data.get("notice") or "").split())
            summary = f"{run}, waiting {waiting}, loaded {count}" + (f". {notice}" if notice else "")
            if st is not None:
                st.gpu_label.setText(f"GPU queue: {summary}")
            return

        if kind == "unifier" and isinstance(data, dict):
            msg = str(data.get("text") or data.get("status") or "").strip()
            if st is not None:
                st.unifier_label.setText(msg)
            return

        if kind == "cogs" and isinstance(data, dict):
            loaded = list(data.get("loaded") or [])
            if self._hosted_cogs_dialog is not None:
                self._hosted_cogs_dialog.render_cogs(loaded)
            return

        if kind == "chat":
            if isinstance(data, dict):
                author = str(data.get("author") or data.get("user") or "").strip()
                text = str(data.get("text") or data.get("message") or "").strip()
                line = f"{author}: {text}" if author else text
            else:
                line = str(data or "")
            if line:
                self._append_panel(self.chat_output, line)
                self._append_hosted_feed(line, "chat")
            return

        if kind == "tool":
            if isinstance(data, dict):
                name = str(data.get("name") or "tool")
                detail = str(data.get("detail") or data.get("text") or "").strip()
                line = f"[TOOL] {name}" + (f" — {detail}" if detail else "")
            else:
                line = f"[TOOL] {data}"
            self._append_hosted_feed(line, "tool")
            return

        if kind == "reasoning":
            text = str(data.get("text") or data.get("message") or "") if isinstance(data, dict) else str(data or "")
            if text:
                self._append_hosted_feed(f"[REASONING] {text}", "reasoning")
            return

        if kind in ("error", "errors"):
            text = str(data.get("message") or data.get("text") or "") if isinstance(data, dict) else str(data or "")
            if text:
                self._append_hosted_feed(f"[ERROR] {text}", "errors")
            self.set_status("error")
            return

        text = str(data.get("text") or data.get("message") or "") if isinstance(data, dict) else str(data or "")
        if text:
            self._append_hosted_feed(text, "log")

    def closeEvent(self, event):
        if getattr(self, "host", None) is not None:
            if self._feed_pop is not None:
                self._feed_pop.close()
            event.accept()
            return
        try:
            from core.audit import safe_activity, close as close_audit
            safe_activity("shutdown", kind="gui-close", outcome="success")
            close_audit()
        except Exception:
            pass
        self.append_log("[INFO] GUI closing...")
        try:
            self.save_logs_to_file()
            self.on_stop_clicked()
        except Exception as e:
            self.append_log(
                f"[ERROR] Error during closeEvent: {e}\n{traceback.format_exc()}"
            )
        event.accept()


class EcheControlWidget(_EcheControlMixin, QWidget):
    """Embeddable standalone Eche control panel QWidget (supports hosted mode)."""

    reasoning_ready = Signal(str, str, str)

    def __init__(self, host=None, parent=None):
        super().__init__(parent)
        self.setObjectName("echeControlWidget")
        self._init_control_ui(self, host=host)


class MainWindow(_EcheControlMixin, QMainWindow):
    """Standalone top-level Eche window."""

    reasoning_ready = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1200, 780)
        self.setMinimumSize(900, 560)
        self.move(80, 60)

        try:
            from gui.theme import brand_icon
            icon = brand_icon()
            if not icon.isNull():
                self.setWindowIcon(icon)
        except Exception:
            pass

        central = QWidget()
        self.setCentralWidget(central)
        self._init_control_ui(central, host=None)


def launch_gui():
    """Initializes and runs the PySide6 application."""
    if not ensure_single_gui_instance():
        sys.exit(0)
    atexit.register(cleanup_lockfile)
    os.environ["ECHE_RUNNING"] = "GUI"

    app = QApplication(sys.argv)
    apply_theme(app)
    from gui.widgets.wheel_guard import install as install_wheel_guard

    install_wheel_guard(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch_gui()