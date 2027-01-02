# gui/widgets/settingswindow.py
# Multi-page settings: Discord | Provider | Media | Memory | Economy | Security | Updates
# Cloud, OpenRouter, and Ollama: hide unused fields; each mode keeps its own model.

from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt, QUrl, QTimer, QProcess, QThread, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QProgressBar,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QMessageBox,
    QCheckBox,
    QScrollArea,
    QFrame,
    QSizePolicy,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QComboBox,
    QRadioButton,
    QButtonGroup,
    QSpinBox,
)

from gui.theme import APP_NAME, APP_STYLESHEET, APP_VERSION
from gui.widgets.providerwindow import ProviderWindow
from gui.widgets.personalitywindow import PersonalityWindow
from gui.widgets.loading import LoadingIndicator
from gui.widgets.dialogs import show_error, show_info, present_failure
from gui.widgets.settings_help import FIELD_HELP
from gui.widgets.settings_workers import MemoryAccessWorker, MemoryWipeWorker, SettingsSaveWorker, UpdatePrepareWorker

UNSPLASH_DEV_URL = "https://unsplash.com/developers"
UNSPLASH_APPS_URL = "https://unsplash.com/oauth/applications"
OPENROUTER_KEYS_URL = "https://openrouter.ai/keys"
OPENROUTER_MODELS_URL = "https://openrouter.ai/models"
GEMINI_KEYS_URL = "https://aistudio.google.com/apikey"

_CLOUD_DEFAULT = "qwen/qwen3.8-27b"
_OLLAMA_DEFAULT = "llama3"
_OPENROUTER_DEFAULT = "openrouter/free"
_GEMINI_DEFAULT = "gemini-helium"
_GEMINI_PRESETS = (
    "gemini-helium",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
_REASONING_KEYS = {
    "cloud": "reasoning_cloud",
    "openrouter": "reasoning_openrouter",
    "ollama": "reasoning_ollama",
    "xai": "reasoning_cloud",
    "meta": "reasoning_cloud",
    "gemini": "reasoning_cloud",
    "llamacpp": "reasoning_ollama",
}
_PROVIDER_IDS = ("cloud", "openrouter", "xai", "meta", "gemini", "llamacpp", "ollama")
_MODEL_SLOT = {
    "cloud": "groq",
    "openrouter": "openrouter",
    "xai": "xai",
    "meta": "meta",
    "gemini": "gemini",
}
_PLACEHOLDER_MODELS = (
    "No local models found.",
    "No GGUF models found. Add a folder in Settings -> Local runtime",
    "No models found. Check the key, then Refresh.",
)
_MODEL_EMPTY = "No models found. Check the key, then Refresh."
_MODEL_REFUSED = "The provider refused this key."
_MODEL_FAILED = "The model list could not be fetched. Try again."
_OLLAMA_PLACEHOLDER_PREFIXES = ("Fetching", "Ollama not", "No local")

try:
    from core.paths import ensure_user_layout, resolve_source_root, is_source_tree, package_root
    PROJECT_ROOT = ensure_user_layout()
except Exception:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    def resolve_source_root(stored=None):
        return PROJECT_ROOT

    def is_source_tree(path):
        return bool(path and os.path.isdir(path))

    def package_root():
        return PROJECT_ROOT


class ProviderModelWorker(QThread):
    """Fetch /models off the UI thread. The signal carries ids and a plain error."""

    done = Signal(str, list, str)

    def __init__(self, slot_id: str, key: str):
        super().__init__()
        self._slot_id = slot_id
        self._key = key

    def run(self) -> None:
        import requests
        from core.providers.registry import models_for

        session = requests.Session()
        session.trust_env = False
        try:
            view = models_for(self._slot_id, self._key, session, refresh=True)
        except Exception:
            self.done.emit(self._slot_id, [], "The model list could not be fetched. Try again.")
            return
        models = [str(item) for item in (view.get("models") or []) if isinstance(item, str)]
        error = str(view.get("error") or "")
        if not (self._key or "").strip() and not error:
            error = "Add a key, then refresh the list."
        self.done.emit(self._slot_id, models, error)


def load_settings():
    from core.secrets import load_all
    return load_all(PROJECT_ROOT)


def save_settings(data: dict):
    from core.secrets import save_all
    save_all(data, PROJECT_ROOT)


def _make_secret_edit() -> QLineEdit:
    edit = QLineEdit()
    edit.setEchoMode(QLineEdit.EchoMode.Password)
    edit.setPlaceholderText("Saved securely — leave blank to keep")
    edit.setClearButtonEnabled(True)
    edit.setMinimumHeight(34)
    return edit


def _make_plain_edit(placeholder: str = "") -> QLineEdit:
    edit = QLineEdit()
    if placeholder:
        edit.setPlaceholderText(placeholder)
    edit.setClearButtonEnabled(True)
    edit.setMinimumHeight(34)
    return edit


def _valid_ollama_selection(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return not any(t.startswith(p) for p in _OLLAMA_PLACEHOLDER_PREFIXES)


class SettingsWindow(QWidget):
    """Sidebar navigation + stacked pages for each settings category."""

    PAGES = (
        ("Discord", "discord"),
        ("Voice", "voice"),
        ("Provider & Model", "ai"),
        ("Media APIs", "media"),
        ("Memory & Prompts", "memory"),
        ("Economy", "economy"),
        ("Security", "security"),
        ("Updates", "updates"),
    )

    def __init__(self, main_window=None, host=None):
        super().__init__()
        self.main_window = main_window
        self.host = host
        self._hosted_secrets_set: dict[str, bool] = {}
        self._runtime_state: dict = {"enabled": False, "aliases": [], "previous": {}, "selected": ""}
        self.setWindowTitle(f"{APP_NAME} — Settings")
        self.resize(780, 640)
        self.setMinimumSize(640, 480)
        if self.host is not None:
            self.setStyleSheet(APP_STYLESHEET)
        self._update_worker = None
        self._save_worker = None
        self._save_spin_token = 0
        self._cloud_only: list = []
        self._ollama_only: list = []
        self._openrouter_only: list = []
        self._xai_only: list = []
        self._meta_only: list = []
        self._gemini_only: list = []
        self._llamacpp_only: list = []
        self._model_worker = None
        self._model_combos: dict[str, QComboBox] = {}
        self._model_errors: dict[str, QLabel] = {}
        self._refresh_buttons: list = []
        self._pending_ollama_model = _OLLAMA_DEFAULT
        self._ollama_process: QProcess | None = None
        self._reasoning_flags = {name: False for name in _REASONING_KEYS}
        self._reasoning_models: dict[str, str] = {}

        if self.host is not None and callable(getattr(self.host, "read_settings", None)):
            self.data = {}
        else:
            try:
                self.data = load_settings()
            except Exception:
                self.data = {}
        self._secret_edits: dict[str, QLineEdit] = {}
        self._public_edits: dict[str, QLineEdit] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Settings")
        title.setObjectName("Title")
        titles.addWidget(title)
        subtitle = QLabel(
            f"v{APP_VERSION} · Portable paths · ℹ teaches each SI option"
        )
        subtitle.setObjectName("Subtitle")
        subtitle.setWordWrap(True)
        titles.addWidget(subtitle)
        header.addLayout(titles, stretch=1)
        self.save_loader = LoadingIndicator()
        self.save_loader.set_state("offline")
        self.save_loader.setToolTip("Spins when a settings or prompt file is saving")
        header.addWidget(self.save_loader, alignment=Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(12)

        nav_frame = QFrame()
        nav_frame.setObjectName("Panel")
        nav_frame.setFixedWidth(168)
        nav_l = QVBoxLayout(nav_frame)
        nav_l.setContentsMargins(8, 10, 8, 10)
        nav_l.setSpacing(4)
        nav_title = QLabel("CATEGORIES")
        nav_title.setObjectName("PanelTitle")
        nav_l.addWidget(nav_title)
        self.nav = QListWidget()
        self.nav.setObjectName("SettingsNav")
        self.nav.setSpacing(2)
        for label, _key in self.PAGES:
            self.nav.addItem(QListWidgetItem(label))
        self.nav.currentRowChanged.connect(self._on_nav)
        nav_l.addWidget(self.nav, stretch=1)
        body.addWidget(nav_frame)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._wrap_scroll(self._page_discord()))
        self.stack.addWidget(self._wrap_scroll(self._page_voice()))
        self.stack.addWidget(self._wrap_scroll(self._page_ai()))
        self.stack.addWidget(self._wrap_scroll(self._page_media()))
        self.stack.addWidget(self._wrap_scroll(self._page_memory()))
        self.stack.addWidget(self._wrap_scroll(self._page_economy()))
        self.stack.addWidget(self._wrap_scroll(self._page_security()))
        self.stack.addWidget(self._wrap_scroll(self._page_updates()))
        body.addWidget(self.stack, stretch=1)
        root.addLayout(body, stretch=1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.clear_secrets_btn = QPushButton("Clear Secrets")
        self.clear_secrets_btn.setObjectName("danger")
        self.clear_secrets_btn.setMinimumHeight(38)
        self.clear_secrets_btn.clicked.connect(self.clear_secrets)
        if self.host is not None:
            self.clear_secrets_btn.setVisible(False)
        footer.addWidget(self.clear_secrets_btn)
        self.notice = QLabel("")
        self.notice.setObjectName("echeSettingsNotice")
        self.notice.setWordWrap(True)
        footer.addWidget(self.notice, 1)
        self.save_btn = QPushButton("Save Settings")
        self.save_btn.setObjectName("primary")
        self.save_btn.setMinimumHeight(38)
        self.save_btn.setMinimumWidth(150)
        self.save_btn.clicked.connect(self.save)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

        self._populate_fields()
        self.nav.setCurrentRow(0)

    def show_page(self, key: str) -> None:
        """Open one settings category. `key` matches PAGES, for example `updates`."""
        for index, (_label, page_key) in enumerate(self.PAGES):
            if page_key == key:
                self.nav.setCurrentRow(index)
                return

    def _wrap_scroll(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def _page_discord(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        body = QVBoxLayout()
        body.setSpacing(12)
        body.addLayout(self._field_block(
            "Discord Token", "Bot token from Discord Developer Portal",
            secret=True, key="discord_token", help_key="discord_token",
        ))
        body.addLayout(self._field_block(
            "Home Server ID", "Guild used for memory / context home",
            secret=False, key="home_server_id", help_key="home_server_id",
        ))
        self.show_secrets = QCheckBox("Show secrets (all pages)")
        self.show_secrets.setMinimumHeight(28)
        self.show_secrets.toggled.connect(self._toggle_secret_visibility)
        body.addWidget(self.show_secrets)
        layout.addWidget(self._card(
            "Discord connection",
            "Platform front-end for the bot. Secrets stay DPAPI-encrypted.",
            body,
        ))
        layout.addStretch(1)
        return page

    def _page_voice(self) -> QWidget:
        from gui.widgets.voicecard import VoiceSettingsCard

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        self.voice_card = VoiceSettingsCard()
        if self.host is not None and callable(getattr(self.host, "voice_request", None)):
            self.voice_card.bind(
                self.host.voice_request,
                getattr(self.host, "voice_runner", None),
            )
        layout.addWidget(self.voice_card)
        layout.addStretch(1)
        return page

    def _page_ai(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        body = QVBoxLayout()
        body.setSpacing(12)

        self._cloud_only = []
        self._ollama_only = []
        self._openrouter_only = []
        self._xai_only = []
        self._meta_only = []
        self._gemini_only = []
        self._llamacpp_only = []

        be_block = QVBoxLayout()
        be_block.setSpacing(8)
        be_top = QHBoxLayout()
        be_lab = QLabel("Provider backend")
        be_lab.setObjectName("FieldLabel")
        be_top.addWidget(be_lab)
        be_top.addStretch()
        be_top.addWidget(self._info_button("provider_backend"))
        be_block.addLayout(be_top)
        be_hint = QLabel(
            "Groq is the default cloud. OpenRouter, xAI, Meta, and Gemini each keep a key and a model. "
            "llama.cpp and Ollama run on this PC. Only fields for the selected mode are shown."
        )
        be_hint.setObjectName("FieldHint")
        be_hint.setWordWrap(True)
        be_block.addWidget(be_hint)
        self.provider_combo = QComboBox()
        self.provider_combo.setMinimumHeight(34)
        self.provider_combo.addItem("Cloud — Groq (default)", "cloud")
        self.provider_combo.addItem("OpenRouter", "openrouter")
        self.provider_combo.addItem("xAI", "xai")
        self.provider_combo.addItem("Meta", "meta")
        self.provider_combo.addItem("Gemini", "gemini")
        self.provider_combo.addItem("llama.cpp", "llamacpp")
        self.provider_combo.addItem("Local — Ollama", "ollama")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_backend_changed)
        be_block.addWidget(self.provider_combo)
        body.addLayout(be_block)

        # Cloud-only: API key
        api_inner = QVBoxLayout()
        api_inner.setContentsMargins(0, 0, 0, 0)
        api_inner.addLayout(self._field_block(
            "Provider API Key",
            "From console.groq.com — Cloud only (hidden for Ollama)",
            secret=True, key="inf_api_key", help_key="inf_api_key",
        ))
        api_wrap = QWidget()
        api_wrap.setLayout(api_inner)
        self._cloud_only.append(api_wrap)
        body.addWidget(api_wrap)

        cloud_models = self._install_model_combo(
            "Model ID (Cloud)",
            f"Default: {_CLOUD_DEFAULT}. Type an id or refresh the list.",
            "cloud_model",
            "groq",
            "groq_model",
        )
        self._cloud_only.append(cloud_models)
        body.addWidget(cloud_models)

        # Ollama-only
        ol_wrap = QWidget()
        ol_l = QVBoxLayout(ol_wrap)
        ol_l.setContentsMargins(0, 0, 0, 0)
        ol_l.setSpacing(12)
        ol_top = QHBoxLayout()
        ol_lab = QLabel("Local Ollama Model")
        ol_lab.setObjectName("FieldLabel")
        ol_top.addWidget(ol_lab)
        ol_top.addStretch()
        ol_top.addWidget(self._info_button("provider_backend"))
        ol_l.addLayout(ol_top)
        ol_hint = QLabel("Pick a model from `ollama list`. No API key required.")
        ol_hint.setObjectName("FieldHint")
        ol_hint.setWordWrap(True)
        ol_l.addWidget(ol_hint)
        self.ollama_model_combo = QComboBox()
        self.ollama_model_combo.setMinimumHeight(34)
        self.ollama_model_combo.setPlaceholderText("Select a local model…")
        ol_l.addWidget(self.ollama_model_combo)
        self.refresh_ollama_btn = QPushButton("Refresh Local Models")
        self.refresh_ollama_btn.setObjectName("ghost")
        self.refresh_ollama_btn.setMinimumHeight(34)
        self.refresh_ollama_btn.clicked.connect(self._refresh_ollama_models)
        ol_l.addWidget(self.refresh_ollama_btn)
        self._ollama_only.append(ol_wrap)
        body.addWidget(ol_wrap)

        or_wrap = QWidget()
        or_l = QVBoxLayout(or_wrap)
        or_l.setContentsMargins(0, 0, 0, 0)
        or_l.setSpacing(12)
        or_l.addLayout(self._field_block(
            "OpenRouter API Key",
            "From openrouter.ai/keys — stored separately from the Groq key",
            secret=True, key="openrouter_api_key", help_key="openrouter_api_key",
        ))
        or_l.addWidget(self._install_model_combo(
            "Model ID (OpenRouter)",
            f"Default: {_OPENROUTER_DEFAULT}. Type an id or refresh the list.",
            "openrouter_model",
            "openrouter",
            "openrouter_model",
        ))
        or_links = QHBoxLayout()
        or_links.setSpacing(8)
        or_keys = QPushButton("OpenRouter keys")
        or_keys.setObjectName("link")
        or_keys.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(OPENROUTER_KEYS_URL)))
        or_links.addWidget(or_keys)
        or_models = QPushButton("OpenRouter models")
        or_models.setObjectName("link")
        or_models.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(OPENROUTER_MODELS_URL)))
        or_links.addWidget(or_models)
        or_links.addStretch()
        or_l.addLayout(or_links)
        self._openrouter_only.append(or_wrap)
        body.addWidget(or_wrap)

        xai_wrap = QWidget()
        xai_l = QVBoxLayout(xai_wrap)
        xai_l.setContentsMargins(0, 0, 0, 0)
        xai_l.setSpacing(8)
        xai_key_lab = QLabel("Grok (xAI) API key")
        xai_key_lab.setObjectName("FieldLabel")
        xai_l.addWidget(xai_key_lab)
        xai_note = QLabel("One stored key: the same key Imagine uses. Changing it here changes it there.")
        xai_note.setObjectName("FieldHint")
        xai_note.setWordWrap(True)
        xai_l.addWidget(xai_note)
        # Mirror of the Imagine "xai_api_key" field. Only that field is in _secret_edits, so the
        # key is saved once; _link_xai_key_edits keeps the two in step both ways.
        self.grok_key_edit = _make_secret_edit()
        self.grok_key_edit.setObjectName("grok_api_key_mirror")
        xai_l.addWidget(self.grok_key_edit)
        xai_l.addWidget(self._install_model_combo(
            "Model ID (xAI)",
            "Leave blank until you pick one. Refresh fills the list.",
            "xai_model",
            "xai",
            "provider_backend",
        ))
        self._xai_only.append(xai_wrap)
        body.addWidget(xai_wrap)

        meta_wrap = QWidget()
        meta_l = QVBoxLayout(meta_wrap)
        meta_l.setContentsMargins(0, 0, 0, 0)
        meta_l.setSpacing(12)
        meta_l.addLayout(self._field_block(
            "Meta API Key",
            "Paste the Meta key. It is stored separately from the Groq key.",
            secret=True, key="meta_api_key", help_key="provider_backend",
        ))
        meta_l.addWidget(self._install_model_combo(
            "Model ID (Meta)",
            "Leave blank until you pick one. Refresh fills the list.",
            "meta_model",
            "meta",
            "provider_backend",
        ))
        self._meta_only.append(meta_wrap)
        body.addWidget(meta_wrap)

        gem_wrap = QWidget()
        gem_l = QVBoxLayout(gem_wrap)
        gem_l.setContentsMargins(0, 0, 0, 0)
        gem_l.setSpacing(12)
        gem_key_lab = QLabel("Gemini API Key")
        gem_key_lab.setObjectName("FieldLabel")
        gem_l.addWidget(gem_key_lab)
        gem_note = QLabel(
            "From aistudio.google.com — shared with Gemini web search. Stored securely."
        )
        gem_note.setObjectName("FieldHint")
        gem_note.setWordWrap(True)
        gem_l.addWidget(gem_note)
        # Mirror of the Web Search "gemini_api_key" field. Only that field is in _secret_edits,
        # so the key is saved once; _link_gemini_key_edits keeps the two in step both ways.
        self.gemini_chat_key_edit = _make_secret_edit()
        self.gemini_chat_key_edit.setObjectName("gemini_api_key_mirror")
        gem_l.addWidget(self.gemini_chat_key_edit)
        gem_l.addWidget(self._install_model_combo(
            "Model ID (Gemini)",
            f"Default: {_GEMINI_DEFAULT}. Pick a preset, type an id, or refresh the list.",
            "gemini_model",
            "gemini",
            "provider_backend",
        ))
        gem_links = QHBoxLayout()
        gem_links.setSpacing(8)
        gem_keys = QPushButton("Google AI Studio keys")
        gem_keys.setObjectName("link")
        gem_keys.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(GEMINI_KEYS_URL)))
        gem_links.addWidget(gem_keys)
        gem_links.addStretch()
        gem_l.addLayout(gem_links)
        self._gemini_only.append(gem_wrap)
        body.addWidget(gem_wrap)

        lc_wrap = QWidget()
        lc_l = QVBoxLayout(lc_wrap)
        lc_l.setContentsMargins(0, 0, 0, 0)
        lc_l.setSpacing(8)
        lc_top = QHBoxLayout()
        lc_lab = QLabel("llama.cpp model")
        lc_lab.setObjectName("FieldLabel")
        lc_top.addWidget(lc_lab)
        lc_top.addStretch()
        lc_top.addWidget(self._info_button("provider_backend"))
        lc_l.addLayout(lc_top)
        lc_hint = QLabel("GGUF models already on this PC. No cloud key.")
        lc_hint.setObjectName("FieldHint")
        lc_hint.setWordWrap(True)
        lc_l.addWidget(lc_hint)
        self.llamacpp_model_combo = QComboBox()
        self.llamacpp_model_combo.setEditable(True)
        self.llamacpp_model_combo.setMinimumHeight(34)
        lc_line = self.llamacpp_model_combo.lineEdit()
        lc_line.setPlaceholderText("No local models found.")
        lc_line.setClearButtonEnabled(True)
        self._public_edits["llamacpp_model"] = lc_line
        lc_l.addWidget(self.llamacpp_model_combo)
        lc_row = QHBoxLayout()
        lc_row.setSpacing(6)
        self.extra_folders_btn = QPushButton("Additional model folders")
        self.extra_folders_btn.setObjectName("ghost")
        self.extra_folders_btn.setToolTip(
            "Eche scans its own models folder and ~/models. Add other folders with GGUF files here."
        )
        self.extra_folders_btn.clicked.connect(self.open_extra_folders)
        lc_row.addWidget(self.extra_folders_btn)
        lc_row.addStretch(1)
        lc_l.addLayout(lc_row)
        self.runtime_status = QLabel("")
        self.runtime_status.setObjectName("FieldHint")
        self.runtime_status.setWordWrap(True)
        lc_l.addWidget(self.runtime_status)
        self._llamacpp_only.append(lc_wrap)
        body.addWidget(lc_wrap)

        prov_row = QHBoxLayout()
        prov_row.setSpacing(6)
        self.prov_btn = QPushButton("Edit Provider (client.py)")
        self.prov_btn.setObjectName("ghost")
        self.prov_btn.setMinimumHeight(40)
        self.prov_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.prov_btn.clicked.connect(self.open_provider_window)
        prov_row.addWidget(self.prov_btn, stretch=1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("ghost")
        self.refresh_btn.setMinimumHeight(40)
        self.refresh_btn.setToolTip(
            "Rescan llama-server and the model folders. Offers the pinned llama-server install if it is missing."
        )
        self.refresh_btn.clicked.connect(self.refresh_runtime)
        prov_row.addWidget(self.refresh_btn)
        prov_row.addWidget(self._info_button("provider"))
        body.addLayout(prov_row)

        reason_hint = QLabel(
            "Follows the provider selected above. Off asks for the reply only. "
            "On lets that provider think. The trace stays out of chat."
        )
        reason_hint.setObjectName("FieldHint")
        reason_hint.setWordWrap(True)
        body.addWidget(reason_hint)
        self.reasoning_box = QCheckBox("Reasoning")
        self.reasoning_box.setToolTip(
            "On, the selected provider may think. The trace opens in Reasoning output."
        )
        self.reasoning_box.toggled.connect(self._on_reasoning_toggled)
        body.addWidget(self.reasoning_box)
        samp_row = QHBoxLayout()
        samp_row.setSpacing(8)
        for label, key, hint in (
            ("Temperature", "reasoning_temperature", "Blank: 0.6 for Qwen"),
            ("Top P", "reasoning_top_p", "Blank: 0.95 for Qwen"),
            ("Top K", "reasoning_top_k", "Blank: 20 for Qwen"),
        ):
            samp_row.addLayout(self._field_block(
                f"Thinking {label}", hint, secret=False, key=key,
                help_key="reasoning_sampling",
            ))
        samp_wrap = QWidget()
        samp_wrap.setLayout(samp_row)
        self._ollama_only.append(samp_wrap)
        body.addWidget(samp_wrap)
        mode_wrap = QWidget()
        mode_l = QVBoxLayout(mode_wrap)
        mode_l.setContentsMargins(0, 0, 0, 0)
        mode_l.setSpacing(4)
        mode_top = QHBoxLayout()
        mode_lab = QLabel("Reasoning for this model")
        mode_lab.setObjectName("FieldLabel")
        mode_top.addWidget(mode_lab)
        mode_top.addStretch()
        mode_top.addWidget(self._info_button("reasoning_models"))
        mode_l.addLayout(mode_top)
        mode_hint = QLabel(
            "Saved per Ollama tag. Auto thinks only when the model supports it."
        )
        mode_hint.setObjectName("FieldHint")
        mode_hint.setWordWrap(True)
        mode_l.addWidget(mode_hint)
        self.reasoning_mode_combo = QComboBox()
        self.reasoning_mode_combo.setMinimumHeight(34)
        for label, value in (
            ("Follow the Reasoning switch", ""),
            ("Auto (if the model can think)", "auto"),
            ("On", "on"),
            ("Off", "off"),
            ("On — low effort", "low"),
            ("On — medium effort", "medium"),
            ("On — high effort", "high"),
        ):
            self.reasoning_mode_combo.addItem(label, value)
        self.reasoning_mode_combo.activated.connect(self._on_reasoning_mode_picked)
        mode_l.addWidget(self.reasoning_mode_combo)
        self._ollama_only.append(mode_wrap)
        body.addWidget(mode_wrap)
        self.ollama_model_combo.currentTextChanged.connect(
            lambda _text: self._sync_reasoning_mode()
        )
        reason_row = QHBoxLayout()
        reason_row.setSpacing(6)
        self.reasoning_btn = QPushButton("Reasoning output")
        self.reasoning_btn.setObjectName("ghost")
        self.reasoning_btn.setMinimumHeight(40)
        self.reasoning_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.reasoning_btn.clicked.connect(self.open_reasoning_window)
        reason_row.addWidget(self.reasoning_btn, stretch=1)
        reason_row.addWidget(self._info_button("reasoning"))
        body.addLayout(reason_row)

        layout.addWidget(self._card(
            "Provider & model",
            "Provider = who runs the SI. Groq, OpenRouter, xAI, Meta, Gemini, llama.cpp, and Ollama each keep their own fields.",
            body,
        ))
        token_body = QVBoxLayout()
        token_body.setSpacing(12)
        token_body.addLayout(self._token_block(
            "Channel output tokens",
            "One mention or reply in the channel. Default 64. Two or three sentences.",
            "channel_completion_tokens",
            "channel_completion_tokens",
        ))
        token_body.addLayout(self._token_block(
            "Thread output tokens",
            "One post inside a thread. Default 316.",
            "thread_completion_tokens",
            "thread_completion_tokens",
        ))
        from core.ollama_thinking import (
            DEFAULT_NUM_CTX, NUM_CTX_MAX, NUM_CTX_MIN,
            DEFAULT_THINK_BUDGET, THINK_BUDGET_MAX, THINK_BUDGET_MIN,
        )
        token_body.addLayout(self._int_setting_block(
            "Thinking budget",
            "Extra tokens for a thinking trace when reasoning is on. Default 1024.",
            "reasoning_budget",
            THINK_BUDGET_MIN, THINK_BUDGET_MAX, DEFAULT_THINK_BUDGET, 128,
        ))
        token_body.addLayout(self._int_setting_block(
            "Context window",
            "Memory and history scale with this.",
            "chat_ctx",
            NUM_CTX_MIN, NUM_CTX_MAX, DEFAULT_NUM_CTX, 256,
        ))
        layout.addWidget(self._card(
            "Output tokens",
            "How long a reply can run. Save applies on the next message.",
            token_body,
        ))
        if self.host is not None:
            rt_body = QVBoxLayout()
            rt_body.setSpacing(8)
            self.use_runtime = QCheckBox("Use Waerhouse's runtime for Eche's Ollama slot")
            self.use_runtime.setObjectName("echeUseRuntime")
            self.use_runtime.setToolTip(
                "Point Eche's Ollama provider at Waerhouse's local runtime so both share one model slot."
            )
            self.runtime_model = QComboBox()
            self.runtime_model.setObjectName("echeRuntimeModel")
            self.runtime_model.setMinimumHeight(34)
            self.runtime_model.setEnabled(False)
            self.use_runtime.toggled.connect(self.runtime_model.setEnabled)
            rt_note = QLabel("Eche's image check still uses Ollama on 11434 (or its cloud checker).")
            rt_note.setObjectName("FieldHint")
            rt_note.setWordWrap(True)
            rt_body.addWidget(self.use_runtime)
            rt_body.addWidget(self.runtime_model)
            rt_body.addWidget(rt_note)
            layout.addWidget(self._card(
                "Waerhouse runtime",
                "Optional: route Eche's Ollama slot through Waerhouse's managed local runtime.",
                rt_body,
            ))
        layout.addStretch(1)
        return page

    def _page_media(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        body = QVBoxLayout()
        body.setSpacing(12)
        body.addLayout(self._field_block(
            "Unsplash Access Token",
            "Optional — for photo search commands only",
            secret=True, key="us_access_token", help_key="us_access_token",
        ))
        body.addLayout(self._field_block(
            "Unsplash Secret Token",
            "Optional companion secret (most simple searches only need Access)",
            secret=True, key="us_secret_token", help_key="us_secret_token",
        ))
        link_row = QHBoxLayout()
        link_row.setSpacing(8)
        dev_btn = QPushButton("Unsplash developers")
        dev_btn.setObjectName("link")
        dev_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(UNSPLASH_DEV_URL)))
        link_row.addWidget(dev_btn)
        apps_btn = QPushButton("Your applications")
        apps_btn.setObjectName("link")
        apps_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(UNSPLASH_APPS_URL)))
        link_row.addWidget(apps_btn)
        link_row.addStretch()
        body.addLayout(link_row)
        layout.addWidget(self._card(
            "Media & tool APIs",
            "Optional photo search via Unsplash (free developer keys).",
            body,
        ))
        search_body = QVBoxLayout()
        search_body.setSpacing(12)
        provider_lab = QLabel("Search provider")
        provider_lab.setObjectName("FieldLabel")
        search_body.addWidget(provider_lab)
        provider_hint = QLabel(
            "Grok (default) searches the web and X with the xAI API key below in ?asset. "
            "Gemini uses Google Search on the free tier with the Gemini key."
        )
        provider_hint.setObjectName("FieldHint")
        provider_hint.setWordWrap(True)
        search_body.addWidget(provider_hint)
        self.search_provider_combo = QComboBox()
        self.search_provider_combo.setObjectName("search_provider")
        self.search_provider_combo.setMinimumHeight(34)
        self.search_provider_combo.addItem("Grok (xAI) — web + X", "grok")
        self.search_provider_combo.addItem("Gemini — Google Search (free tier)", "gemini")
        search_body.addWidget(self.search_provider_combo)
        search_body.addWidget(self._info_button("search_provider"))
        search_body.addLayout(self._field_block(
            "Gemini API key",
            "Only for the Gemini provider. Free-tier Google Search grounding. "
            "Blank leaves Gemini search off.",
            secret=True, key="gemini_api_key", help_key="gemini_api_key",
        ))
        self._link_gemini_key_edits()
        layout.addWidget(self._card(
            "Web search",
            "Lookups in chat and threads. The key is stored encrypted and never logged.",
            search_body,
        ))
        asset_body = QVBoxLayout()
        asset_body.setSpacing(12)
        asset_body.addLayout(self._field_block(
            "xAI API key",
            "Required for ?asset. There is no fallback generator.",
            secret=True, key="xai_api_key", help_key="xai_api_key",
        ))
        self._link_xai_key_edits()
        self.asset_enabled_box = QCheckBox("Enable ?asset")
        self.asset_enabled_box.setObjectName("asset_enabled")
        self.asset_enabled_box.setToolTip(
            "Off by default. Only an owner can turn asset generation on."
        )
        self.asset_owner_only_box = QCheckBox("Owner only")
        self.asset_owner_only_box.setObjectName("asset_owner_only")
        self.asset_owner_only_box.setToolTip(
            "On by default. Uncheck only if every member of the server should be able to use ?asset once it is enabled."
        )
        self.asset_adult_box = QCheckBox("18+ (age-restricted channels only)")
        self.asset_adult_box.setObjectName("asset_adult_enabled")
        self.asset_adult_box.setToolTip(
            "Off by default, settings-only. When it is on, any user in a Discord "
            "age-restricted channel can use 18+ ?asset, not just the owner. "
            "Owner approval is a separate toggle. Every minors check stays on. "
            "18+ rules apply only in age-restricted channels; elsewhere ?asset "
            "runs under the normal SFW rules. ?asset is refused in DMs."
        )
        self.asset_approval_box = QCheckBox("Require owner approval")
        self.asset_approval_box.setObjectName("asset_approval_enabled")
        self.asset_approval_box.setToolTip(
            "On by default. Turning it off skips your review of each asset. The hourly "
            "caps stay the same either way: 10 images and 5 videos per user, 40 images "
            "and 15 videos per server (you have none). "
            "Without 18+ it also makes ?asset owner-only. 18+ can run with approval off."
        )
        self.asset_adult_box.toggled.connect(self._sync_asset_toggles)
        self.asset_approval_box.toggled.connect(self._sync_asset_toggles)
        asset_body.addWidget(self.asset_enabled_box)
        asset_body.addWidget(self.asset_owner_only_box)
        asset_body.addWidget(self.asset_adult_box)
        asset_body.addWidget(self.asset_approval_box)
        asset_body.addWidget(self._info_button("asset_enabled"))
        layout.addWidget(self._card(
            "Asset generation",
            "Grok Imagine via xAI. Off until an owner enables it. No other generator is used.",
            asset_body,
        ))
        layout.addStretch(1)
        return page

    def _sync_asset_toggles(self, *_args) -> None:
        """Approval-off without 18+ forces owner-only. 18+ and approval are independent."""
        if not hasattr(self, "asset_adult_box"):
            return
        adult = self.asset_adult_box.isChecked()
        approval = self.asset_approval_box.isChecked()
        if (not approval) and (not adult) and not self.asset_owner_only_box.isChecked():
            self.asset_owner_only_box.blockSignals(True)
            self.asset_owner_only_box.setChecked(True)
            self.asset_owner_only_box.blockSignals(False)

    def _page_memory(self) -> QWidget:

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        id_body = QVBoxLayout()
        id_body.setSpacing(12)
        id_body.addLayout(self._field_block(
            "Bot name",
            "Default: Eche · Eche spellings, pronunciation hint, and Echelon turn off automatically for other names",
            secret=False, key="bot_name", help_key="bot_name",
        ))
        if "bot_name" in self._public_edits:
            self._public_edits["bot_name"].setPlaceholderText("Eche")
        id_body.addLayout(self._field_block(
            "Extra names",
            "Comma-separated generic wake words (default: bot, robot). Clear to disable.",
            secret=False, key="bot_extra_names", help_key="bot_extra_names",
        ))
        if "bot_extra_names" in self._public_edits:
            self._public_edits["bot_extra_names"].setPlaceholderText("bot, robot")
        layout.addWidget(self._card(
            "Bot identity",
            "Used in prompts, tool announcements, Whisper STT, and voice wake detection. Applies live on Save.",
            id_body,
        ))
        sum_body = QVBoxLayout()
        sum_body.setSpacing(12)
        sum_body.addLayout(self._field_block(
            "Summarizer model",
            "Optional — blank uses the same Model ID as chat",
            secret=False, key="summarizer_model", help_key="summarizer_model",
        ))
        sum_body.addLayout(self._field_block(
            "Summarizer prompt file",
            "Blank = config/summarizer_prompt.txt · or a custom path",
            secret=False, key="summarizer_prompt_path", help_key="summarizer_prompt",
        ))
        sum_row = QHBoxLayout()
        sum_btn = QPushButton("Edit Summarizer Prompt")
        sum_btn.setObjectName("ghost")
        sum_btn.setMinimumHeight(40)
        sum_btn.clicked.connect(self.open_summarizer_window)
        sum_row.addWidget(sum_btn, stretch=1)
        sum_row.addWidget(self._info_button("summarizer_prompt"))
        sum_body.addLayout(sum_row)
        layout.addWidget(self._card(
            "Memory summarizer",
            "When Discord memory fills up, this prompt + model compress old lines.",
            sum_body,
        ))
        prompt_body = QVBoxLayout()
        prompt_body.setSpacing(8)
        from core.tools import PROMPT_TOOLS
        self._prompt_tool_boxes = {}
        for name, label in PROMPT_TOOLS:
            box = QCheckBox(label)
            box.setObjectName(f"tool_{name}")
            box.setToolTip("Off, and this tool is left out of the prompt.")
            self._prompt_tool_boxes[name] = box
            prompt_body.addWidget(box)
        self.prompt_episodic_box = QCheckBox("Episodic memory")
        self.prompt_episodic_box.setObjectName("prompt_episodic")
        self.prompt_episodic_box.setToolTip(
            "Off, and this server's episode is left out of the prompt. Eche still stores it."
        )
        prompt_body.addWidget(self.prompt_episodic_box)
        prompt_body.addWidget(self._info_button("prompt_tools"))
        layout.addWidget(self._card(
            "In the prompt",
            "Each box is one tool. The main window Default tools switch still turns the whole set off. "
            "Episodic memory is separate. Admin tools stay on the Security page.",
            prompt_body,
        ))
        layout.addWidget(self._memory_access_card())
        layout.addWidget(self._reset_memory_card())
        layout.addWidget(self._content_card())
        body = QVBoxLayout()
        body.setSpacing(10)
        hint = QLabel(
            "Deeper editors: system personality, the unifier, and the context pins."
        )
        hint.setObjectName("FieldHint")
        hint.setWordWrap(True)
        body.addWidget(hint)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        editors = [
            ("Edit Personality", "personality", self.open_personality_window),
            ("Unifier", "unifier", self.open_unifier_window),
            ("Context editor", "context_editor", self.open_context_editor),
        ]
        for i, (text, help_key, slot) in enumerate(editors):
            cell = QHBoxLayout()
            cell.setSpacing(6)
            btn = QPushButton(text)
            btn.setObjectName("ghost")
            btn.setMinimumHeight(40)
            btn.clicked.connect(slot)
            cell.addWidget(btn, stretch=1)
            cell.addWidget(self._info_button(help_key))
            wrap = QWidget()
            wrap.setLayout(cell)
            grid.addWidget(wrap, i // 2, i % 2)
        body.addLayout(grid)
        layout.addWidget(self._card("Personality & context editors", None, body))
        layout.addStretch(1)
        return page

    def _content_card(self) -> QFrame:
        from core.blocklist import BLOCKED_WORDS

        body = QVBoxLayout()
        body.setSpacing(10)
        built_in = QLabel(
            "Pictures and videos: always blocked (built in, not editable): "
            + ", ".join(BLOCKED_WORDS)
            + ", ages under 18, and baby in a sexual message."
        )
        built_in.setObjectName("CardHint")
        built_in.setWordWrap(True)
        body.addWidget(built_in)
        row = QHBoxLayout()
        self.mask_slurs_box = QCheckBox("Mask slurs in memory")
        stored = str(self.data.get("memory_mask_slurs") or "").strip().lower()
        self.mask_slurs_box.setChecked((not stored) or stored in ("1", "true", "yes", "on"))
        row.addWidget(self.mask_slurs_box)
        row.addStretch()
        row.addWidget(self._info_button("memory_mask_slurs"))
        body.addLayout(row)
        return self._card(
            "Content",
            "Image and video requests involving minors are refused before any model or "
            "API is called. The image and asset safety checks are built in, have no "
            "settings, and cannot be turned off.",
            body,
        )

    def _memory_access_card(self) -> QFrame:
        body = QVBoxLayout()
        row = QHBoxLayout()
        self.memory_access_btn = QPushButton("Let users see their memory")
        self.memory_access_btn.setMinimumHeight(36)
        self.memory_access_btn.clicked.connect(self._confirm_memory_access)
        row.addWidget(self.memory_access_btn)
        row.addStretch()
        row.addWidget(self._info_button("memory_access"))
        body.addLayout(row)
        return self._card(
            "Let users see their memory",
            "Gives each person read-only access to their own user channel and its "
            "context thread on the home server. Only people already on that server "
            "can be given access.",
            body,
        )

    def _confirm_memory_access(self) -> None:
        answer = QMessageBox.question(
            self,
            "Let users see their memory?",
            "Each person on the home server gets read-only access to their own "
            "user-<id> channel in \"bot memory\". They can read it but not post, "
            "react, or start threads. Other people's channels and #bot stay hidden.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            from core.audit import safe_activity
            safe_activity("memory-access", action="request", outcome="success")
        except Exception:
            pass
        main = self.main_window
        running = bool(main and hasattr(main, "_bot_is_running") and main._bot_is_running())
        if running:
            try:
                main.bot_process.stdin.write("UNLOCK_MEMORY\n")
                main.bot_process.stdin.flush()
            except Exception as exc:
                show_error(self, "Let users see their memory", f"Could not reach the bot: {exc}")
                return
            if hasattr(main, "append_log"):
                main.append_log("[memory] Memory access sent to the bot. The report follows in the log.")
            show_info(self, "Let users see their memory", "The bot is doing it now. The report shows in the log.")
            return
        self.memory_access_btn.setEnabled(False)
        self.memory_access_btn.setText("Working…")
        self._memory_access_worker = MemoryAccessWorker()
        self._memory_access_worker.finished_ok.connect(self._on_memory_access_done)
        self._memory_access_worker.start()

    def _on_memory_access_done(self, ok: bool, message: str) -> None:
        self.memory_access_btn.setEnabled(True)
        self.memory_access_btn.setText("Let users see their memory")
        main = self.main_window
        if main and hasattr(main, "append_log"):
            for line in message.splitlines():
                if line.strip():
                    main.append_log(f"[memory] {line}")
        if ok:
            show_info(self, "Let users see their memory", message)
        else:
            show_error(self, "Let users see their memory", message)

    def _reset_memory_card(self) -> QFrame:
        body = QVBoxLayout()
        row = QHBoxLayout()
        self.reset_memory_btn = QPushButton("Reset all memory")
        self.reset_memory_btn.setObjectName("danger")
        self.reset_memory_btn.setMinimumHeight(36)
        self.reset_memory_btn.clicked.connect(self._confirm_reset_memory)
        row.addWidget(self.reset_memory_btn)
        row.addStretch()
        row.addWidget(self._info_button("reset_memory"))
        body.addLayout(row)
        return self._card(
            "Reset all memory",
            "Empties every person's memory pins and every server episode on the home "
            "server, and clears the local buffers. Pins are edited, not deleted. "
            "This cannot be undone.",
            body,
        )

    def _confirm_reset_memory(self) -> None:
        answer = QMessageBox.question(
            self,
            "Reset all memory?",
            "This empties every Context for, Eche with, and Episodic pin on the home "
            "server and clears the local memory buffers.\n\n"
            "Eche starts fresh with everyone. This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            from core.audit import safe_activity
            safe_activity("memory-wipe", action="request", outcome="success")
        except Exception:
            pass
        main = self.main_window
        running = bool(main and hasattr(main, "_bot_is_running") and main._bot_is_running())
        if running:
            # The bot does it on its own connection and drops its caches.
            try:
                main.bot_process.stdin.write("RESET_MEMORY\n")
                main.bot_process.stdin.flush()
            except Exception as exc:
                show_error(self, "Reset all memory", f"Could not reach the bot: {exc}")
                return
            if hasattr(main, "append_log"):
                main.append_log("[memory] Reset all memory sent to the bot. Counts follow in the log.")
            show_info(self, "Reset all memory", "The bot is resetting memory now. The counts show in the log.")
            return
        self.reset_memory_btn.setEnabled(False)
        self.reset_memory_btn.setText("Resetting…")
        self._memory_wipe_worker = MemoryWipeWorker()
        self._memory_wipe_worker.finished_ok.connect(self._on_reset_memory_done)
        self._memory_wipe_worker.start()

    def _on_reset_memory_done(self, ok: bool, message: str) -> None:
        self.reset_memory_btn.setEnabled(True)
        self.reset_memory_btn.setText("Reset all memory")
        main = self.main_window
        if main and hasattr(main, "append_log"):
            main.append_log(f"[memory] {message}")
        if ok:
            show_info(self, "Reset all memory", message)
        else:
            show_error(self, "Reset all memory", message)

    def _page_economy(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        bank_body = QVBoxLayout()
        bank_hint = QLabel(
            "Browse opted-in users by Discord server and edit the pinned BANK DATA "
            "message (balance). Changes write straight to Discord."
        )
        bank_hint.setObjectName("FieldHint")
        bank_hint.setWordWrap(True)
        bank_body.addWidget(bank_hint)
        brow = QHBoxLayout()
        open_bank = QPushButton("Open bank browser")
        open_bank.setObjectName("primary")
        open_bank.setMinimumHeight(40)
        open_bank.clicked.connect(self.open_economy_window)
        brow.addWidget(open_bank)
        brow.addWidget(self._info_button("economy"))
        brow.addStretch()
        bank_body.addLayout(brow)
        layout.addWidget(self._card("Bank balances", None, bank_body))
        shops_body = QVBoxLayout()
        coming = QLabel("Coming soon!")
        coming.setObjectName("Title")
        shops_body.addWidget(coming)
        shops_hint = QLabel(
            "Player shops, listings, and buy/sell tools will land here. "
            "The shops cog still works in Discord for now."
        )
        shops_hint.setObjectName("FieldHint")
        shops_hint.setWordWrap(True)
        shops_body.addWidget(shops_hint)
        layout.addWidget(self._card("Shops", None, shops_body))
        layout.addStretch(1)
        return page

    def _page_security(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        o_body = QVBoxLayout()
        o_body.setSpacing(12)
        o_body.addLayout(self._field_block(
            "Owner IDs",
            "Discord user ids for owner-only commands and for mute, timeout, kick, and ban. "
            "Separate more than one with a comma. "
            "Developer Mode, then right-click a name → Copy User ID. "
            "Leave blank to use the Discord application owner.",
            secret=False,
            key="owner_id",
            help_key="owner_id",
        ))
        self.security_admin_box = QCheckBox("Admin tools")
        self.security_admin_box.setToolTip(
            "Same switch as the main window. Off, and Eche never sees mute, timeout, kick, or ban."
        )
        self.security_admin_box.toggled.connect(self._on_security_admin_toggled)
        o_body.addWidget(self.security_admin_box)
        o_hint = QLabel(
            "The bot needs Kick Members, Ban Members, Moderate Members, and Mute Members, "
            "and its role has to sit above the person it acts on."
        )
        o_hint.setObjectName("FieldHint")
        o_hint.setWordWrap(True)
        o_body.addWidget(o_hint)
        layout.addWidget(self._card(
            "Owner",
            "Who may ask Eche to mute, timeout, kick, or ban.",
            o_body,
        ))
        c_body = QVBoxLayout()
        c_hint = QLabel(
            "Place optional cookie files here (for example ytcookies.txt for music). "
            "After adding or changing a file, restart the bot."
        )
        c_hint.setObjectName("FieldHint")
        c_hint.setWordWrap(True)
        c_body.addWidget(c_hint)
        self.cookies_path_label = QLabel("")
        self.cookies_path_label.setObjectName("FieldHint")
        self.cookies_path_label.setWordWrap(True)
        c_body.addWidget(self.cookies_path_label)
        crow = QHBoxLayout()
        open_cookies = QPushButton("Open cookies folder")
        open_cookies.setObjectName("primary")
        open_cookies.setMinimumHeight(40)
        open_cookies.clicked.connect(self._open_cookies_folder)
        crow.addWidget(open_cookies)
        crow.addWidget(self._info_button("security"))
        crow.addStretch()
        c_body.addLayout(crow)
        layout.addWidget(self._card("Cookies", None, c_body))
        s_body = QVBoxLayout()
        s_hint = QLabel(
            "Encrypted secrets (Discord token, provider keys) live in a DPAPI file "
            "for this Windows user only."
        )
        s_hint.setObjectName("FieldHint")
        s_hint.setWordWrap(True)
        s_body.addWidget(s_hint)
        self.secrets_path_label = QLabel("")
        self.secrets_path_label.setObjectName("FieldHint")
        self.secrets_path_label.setWordWrap(True)
        s_body.addWidget(self.secrets_path_label)
        srow = QHBoxLayout()
        open_secrets = QPushButton("Open secrets folder")
        open_secrets.setObjectName("ghost")
        open_secrets.setMinimumHeight(40)
        open_secrets.clicked.connect(self._open_secrets_folder)
        srow.addWidget(open_secrets)
        srow.addStretch()
        s_body.addLayout(srow)
        layout.addWidget(self._card("Encrypted secrets (DPAPI)", None, s_body))
        self._refresh_security_paths()
        layout.addStretch(1)
        return page

    def _refresh_security_paths(self):
        try:
            from core.paths import ensure_user_layout
            from core.secrets import secrets_path
            root = ensure_user_layout()
            cookies = os.path.join(root, "cookies")
            os.makedirs(cookies, exist_ok=True)
            self.cookies_path_label.setText(cookies)
            self.secrets_path_label.setText(secrets_path(root))
        except Exception as e:
            self.cookies_path_label.setText(str(e))
            self.secrets_path_label.setText("")

    def _open_cookies_folder(self):
        try:
            from core.paths import ensure_user_layout
            path = os.path.join(ensure_user_layout(), "cookies")
            os.makedirs(path, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        except Exception as e:
            QMessageBox.warning(self, "Cookies", str(e))

    def _open_secrets_folder(self):
        try:
            from core.paths import ensure_user_layout
            from core.secrets import secrets_path
            root = ensure_user_layout()
            sec = secrets_path(root)
            folder = os.path.dirname(sec)
            os.makedirs(folder, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
        except Exception as e:
            QMessageBox.warning(self, "Secrets", str(e))

    def _page_updates(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 0, 8, 8)
        layout.setSpacing(12)
        if self.host is not None:
            body = QVBoxLayout()
            body.setSpacing(10)
            self.version_label = QLabel("Installed: —")
            self.version_label.setObjectName("echeVersionLabel")
            self.version_label.setWordWrap(True)
            self.rollback_label = QLabel("")
            self.rollback_label.setObjectName("FieldHint")
            self.rollback_label.setWordWrap(True)
            body.addWidget(self.version_label)
            body.addWidget(self.rollback_label)
            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            self.install_btn = QPushButton("Install")
            self.install_btn.setObjectName("echeInstall")
            self.install_btn.setMinimumHeight(36)
            self.update_btn = QPushButton("Update")
            self.update_btn.setObjectName("primary")
            self.update_btn.setMinimumHeight(36)
            self.stop_and_update_btn = QPushButton("Stop and update")
            self.stop_and_update_btn.setObjectName("primary")
            self.stop_and_update_btn.setMinimumHeight(36)
            self.stop_and_update_btn.setVisible(False)
            self.rollback_btn = QPushButton("Roll back")
            self.rollback_btn.setObjectName("ghost")
            self.rollback_btn.setMinimumHeight(36)
            if callable(getattr(self.host, "install_backend", None)):
                self.install_btn.clicked.connect(self.host.install_backend)
            if callable(getattr(self.host, "update_backend", None)):
                self.update_btn.clicked.connect(self.host.update_backend)
            if callable(getattr(self.host, "stop_and_update_backend", None)):
                self.stop_and_update_btn.clicked.connect(self.host.stop_and_update_backend)
            if callable(getattr(self.host, "rollback_backend", None)):
                self.rollback_btn.clicked.connect(self.host.rollback_backend)
            btn_row.addWidget(self.install_btn)
            btn_row.addWidget(self.update_btn)
            btn_row.addWidget(self.stop_and_update_btn)
            btn_row.addWidget(self.rollback_btn)
            btn_row.addStretch(1)
            body.addLayout(btn_row)
            # Install/update progress, driven by the host (Waerhouse) through set_install_status.
            self.install_progress = QProgressBar()
            self.install_progress.setObjectName("echeInstallProgress")
            self.install_progress.setTextVisible(False)
            self.install_progress.setFixedHeight(8)
            self.install_progress.setVisible(False)
            body.addWidget(self.install_progress)
            self.install_status = QLabel("")
            self.install_status.setObjectName("echeInstallStatus")
            self.install_status.setWordWrap(True)
            self.install_status.setVisible(False)
            body.addWidget(self.install_status)
            self._install_busy = False
            layout.addWidget(self._card(
                "Managed backend",
                "Waerhouse manages Eche's backend install, updates, and rollback.",
                body,
            ))
            layout.addWidget(self._data_folder_card())
            layout.addStretch(1)
            return page
        body = QVBoxLayout()
        body.setSpacing(10)
        row = QHBoxLayout()
        hint = QLabel(
            "Fetch application source from GitHub, or build a local eche_source folder. "
            "Eche closes first so Windows can replace the running app. "
            "A command window named Eche update finishes the copy and build, then opens Eche again."
        )
        hint.setObjectName("FieldHint")
        hint.setWordWrap(True)
        row.addWidget(hint, stretch=1)
        row.addWidget(self._info_button("updates"))
        body.addLayout(row)

        self.update_mode = QButtonGroup(self)
        self.radio_github = QRadioButton(f"GitHub  ·  sevinOG/eche {self._installed_update_branch()}")
        self.radio_local = QRadioButton("Local source folder")
        self.radio_github.setChecked(True)
        self.update_mode.addButton(self.radio_github, 0)
        self.update_mode.addButton(self.radio_local, 1)
        self.radio_github.toggled.connect(self._on_update_mode)
        body.addWidget(self.radio_github)
        body.addWidget(self.radio_local)

        branch_label_row = QHBoxLayout()
        branch_lab = QLabel("GitHub branch")
        branch_lab.setObjectName("FieldLabel")
        branch_label_row.addWidget(branch_lab)
        branch_label_row.addStretch()
        body.addLayout(branch_label_row)
        self.update_branch_edit = QLineEdit()
        self.update_branch_edit.setText((self.data.get("update_branch") or "").strip())
        self.update_branch_edit.setPlaceholderText(
            f"{self._installed_update_branch()} (blank uses the branch this install came from, else main)"
        )
        self.update_branch_edit.setMinimumHeight(34)
        body.addWidget(self.update_branch_edit)

        path_label_row = QHBoxLayout()
        path_lab = QLabel("Local eche_source path")
        path_lab.setObjectName("FieldLabel")
        path_label_row.addWidget(path_lab)
        path_label_row.addStretch()
        path_label_row.addWidget(self._info_button("project_path"))
        body.addLayout(path_label_row)
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.project_path_edit = QLineEdit()
        stored = (self.data.get("project_path") or "").strip()
        try:
            from core.paths import source_root
            detected = source_root(stored or None) or resolve_source_root(stored or None)
        except Exception:
            detected = resolve_source_root(stored or None)
        self.project_path_edit.setText(detected or "")
        self.project_path_edit.setPlaceholderText("…/eche_source")
        self.project_path_edit.setMinimumHeight(34)
        path_row.addWidget(self.project_path_edit, stretch=1)
        self._update_browse = QPushButton("Browse…")
        self._update_browse.setObjectName("ghost")
        self._update_browse.setMinimumHeight(34)
        self._update_browse.clicked.connect(self._browse_project)
        path_row.addWidget(self._update_browse)
        self._update_detect = QPushButton("Re-detect")
        self._update_detect.setObjectName("ghost")
        self._update_detect.setMinimumHeight(34)
        self._update_detect.clicked.connect(self._redetect_path)
        path_row.addWidget(self._update_detect)
        body.addLayout(path_row)
        self.update_status = QLabel("Ready. GitHub is the default. Local source is optional.")
        self.update_status.setObjectName("FieldHint")
        self.update_status.setWordWrap(True)
        body.addWidget(self.update_status)
        upd_row = QHBoxLayout()
        self.check_btn = QPushButton("Update Eche")
        self.check_btn.setObjectName("primary")
        self.check_btn.setMinimumHeight(40)
        self.check_btn.setMinimumWidth(200)
        self.check_btn.clicked.connect(self.check_for_updates)
        upd_row.addWidget(self.check_btn)
        self.update_loader = LoadingIndicator()
        self.update_loader.set_state("offline")
        upd_row.addWidget(self.update_loader)
        upd_row.addStretch()
        body.addLayout(upd_row)
        layout.addWidget(self._card(
            "Update",
            "GitHub download, or the folder you pick. The running app closes before files are replaced.",
            body,
        ))
        layout.addWidget(self._data_folder_card())
        layout.addStretch(1)
        self._on_update_mode(True)
        return page

    def _data_folder_card(self) -> QFrame:
        body = QVBoxLayout()
        body.setSpacing(8)
        try:
            from core.paths import user_dir, user_dir_source, pointer_file
            current, how, ptr = user_dir(), user_dir_source(), pointer_file()
        except Exception:
            current, how, ptr = PROJECT_ROOT, "package", ""
        label = {"env": "set by ECHE_USER_ROOT", "pointer": "set by the Data folder pointer",
                 "package": "the app folder"}.get(how, how)
        self.data_folder_status = QLabel(f"Now using: {current}  ({label})")
        self.data_folder_status.setObjectName("FieldHint")
        self.data_folder_status.setWordWrap(True)
        body.addWidget(self.data_folder_status)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.data_folder_edit = QLineEdit()
        self.data_folder_edit.setText(current if how == "pointer" else "")
        self.data_folder_edit.setPlaceholderText(r"C:\Users\you\EcheSafe")
        self.data_folder_edit.setMinimumHeight(34)
        row.addWidget(self.data_folder_edit, stretch=1)
        browse = QPushButton("Browse…")
        browse.setObjectName("ghost")
        browse.setMinimumHeight(34)
        browse.clicked.connect(self._browse_data_folder)
        row.addWidget(browse)
        move = QPushButton("Move data here")
        move.setObjectName("primary")
        move.setMinimumHeight(34)
        move.clicked.connect(self._move_data_folder)
        row.addWidget(move)
        body.addLayout(row)
        return self._card(
            "Data folder",
            "Keep settings, secrets and memory outside the app folder so updates can't wipe them. "
            f"The choice is saved in {ptr}.",
            body,
        )

    def _browse_data_folder(self):
        start = self.data_folder_edit.text().strip() or os.path.expanduser("~")
        path = QFileDialog.getExistingDirectory(self, "Choose Data folder", start)
        if path:
            self.data_folder_edit.setText(os.path.normpath(path))

    def _move_data_folder(self):
        from core import data_folder
        target = self.data_folder_edit.text().strip()
        err = data_folder.validate_target(target)
        if err:
            QMessageBox.warning(self, "Data folder", err)
            return
        plan = data_folder.plan_move(target)
        overwrite = False
        if plan.conflicts:
            shown = "\n".join(plan.conflicts[:10])
            more = f"\n…and {len(plan.conflicts) - 10} more" if len(plan.conflicts) > 10 else ""
            box = QMessageBox(self)
            box.setWindowTitle("Files already there")
            box.setText(
                f"{len(plan.conflicts)} file(s) already exist in the new folder and are different:\n\n"
                f"{shown}{more}\n\nReplace them with the current ones?"
            )
            replace = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
            keep = box.addButton("Keep theirs", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is replace:
                overwrite = True
            elif clicked is not keep:
                return
        try:
            result = data_folder.apply_move(plan, overwrite=overwrite)
        except Exception as exc:
            try:
                from core.audit import safe_activity
                safe_activity(
                    "data-folder",
                    action="move-data-folder",
                    outcome="error",
                    error_type=type(exc).__name__,
                )
            except Exception:
                pass
            QMessageBox.warning(self, "Data folder", f"Could not move data: {exc}")
            return
        try:
            from core.audit import safe_activity
            safe_activity(
                "data-folder",
                action="move-data-folder",
                outcome="success",
                overwrite=bool(overwrite),
                copied=result.get("copied"),
            )
        except Exception:
            pass
        self.data_folder_status.setText(
            f"Saved. Copied {result['copied']} file(s), kept {result['skipped']}, "
            f"{result['same']} already matched. Restart Eche to use {plan.target}."
        )
        QMessageBox.information(
            self, "Data folder",
            f"Data is in {plan.target}.\nRestart Eche (close it fully and open it again) to switch. "
            "The old copy in the app folder was left in place.",
        )

    def _on_update_mode(self, _checked: bool = False):
        local = bool(getattr(self, "radio_local", None) and self.radio_local.isChecked())
        for widget in (
            getattr(self, "project_path_edit", None),
            getattr(self, "_update_browse", None),
            getattr(self, "_update_detect", None),
        ):
            if widget is not None:
                widget.setEnabled(local)

    def _on_nav(self, row: int):
        if row >= 0:
            self.stack.setCurrentIndex(row)

    def _info_button(self, help_key: str) -> QPushButton:
        btn = QPushButton("ℹ")
        btn.setObjectName("info")
        btn.setFixedSize(20, 20)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip("What is this? (learn how it works)")
        btn.clicked.connect(lambda _=False, k=help_key: self._show_help(k))
        return btn

    def _show_help(self, help_key: str):
        title, body = FIELD_HELP.get(
            help_key,
            ("About this setting", "No extra help is available for this field yet."),
        )
        show_info(self, title, body)

    def _card(self, title: str, hint: str | None, body_layout: QVBoxLayout) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 20, 16)
        layout.setSpacing(12)
        t = QLabel(title)
        t.setObjectName("CardTitle")
        layout.addWidget(t)
        if hint:
            h = QLabel(hint)
            h.setObjectName("CardHint")
            h.setWordWrap(True)
            layout.addWidget(h)
        layout.addLayout(body_layout)
        return card

    def _field_block(
        self,
        label: str,
        hint: str,
        secret: bool,
        key: str,
        help_key: str | None = None,
    ) -> QVBoxLayout:
        block = QVBoxLayout()
        block.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.setContentsMargins(0, 6, 0, 2)
        lab = QLabel(label)
        lab.setObjectName("FieldLabel")
        top.addWidget(lab)
        top.addStretch()
        if help_key and help_key in FIELD_HELP:
            btn = self._info_button(help_key)
            top.addWidget(btn, alignment=Qt.AlignmentFlag.AlignTop)
        block.addLayout(top)
        if hint:
            h = QLabel(hint)
            h.setObjectName("FieldHint")
            h.setWordWrap(True)
            block.addWidget(h)
        edit = _make_secret_edit() if secret else _make_plain_edit()
        if secret:
            self._secret_edits[key] = edit
        else:
            self._public_edits[key] = edit
        block.addWidget(edit)
        return block

    def _link_gemini_key_edits(self) -> None:
        """Keep the Gemini chat key field and the Web Search Gemini key field in step."""
        main = self._secret_edits.get("gemini_api_key")
        mirror = getattr(self, "gemini_chat_key_edit", None)
        if main is None or mirror is None:
            return

        def copy(source, target):
            def apply(text: str) -> None:
                if target.text() != text:
                    target.blockSignals(True)
                    target.setText(text)
                    target.blockSignals(False)
            return apply

        main.textChanged.connect(copy(main, mirror))
        mirror.textChanged.connect(copy(mirror, main))
        if main.text() and mirror.text() != main.text():
            mirror.setText(main.text())

    def _link_xai_key_edits(self) -> None:
        """Keep the Grok key field and the Imagine key field showing the same stored xAI key."""
        main = self._secret_edits.get("xai_api_key")
        mirror = getattr(self, "grok_key_edit", None)
        if main is None or mirror is None:
            return

        def copy(source, target):
            def apply(text: str) -> None:
                if target.text() != text:
                    target.blockSignals(True)
                    target.setText(text)
                    target.blockSignals(False)
            source.textChanged.connect(apply)

        copy(main, mirror)
        copy(mirror, main)
        mirror.setText(main.text())

    def _token_limits(self) -> tuple[int, int, int, int]:
        try:
            from core.client import (
                CHAT_COMPLETION_TOKENS,
                COMPLETION_TOKEN_MAX,
                COMPLETION_TOKEN_MIN,
                THREAD_COMPLETION_TOKENS,
            )
            return (
                COMPLETION_TOKEN_MIN,
                COMPLETION_TOKEN_MAX,
                CHAT_COMPLETION_TOKENS,
                THREAD_COMPLETION_TOKENS,
            )
        except Exception:
            return (16, 8192, 1024, 316)

    def _token_block(self, label: str, hint: str, key: str, help_key: str) -> QVBoxLayout:
        low, high, channel_default, thread_default = self._token_limits()
        default = channel_default if key == "channel_completion_tokens" else thread_default
        block = QVBoxLayout()
        block.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        lab = QLabel(label)
        lab.setObjectName("FieldLabel")
        top.addWidget(lab)
        top.addStretch()
        if help_key in FIELD_HELP:
            top.addWidget(self._info_button(help_key), alignment=Qt.AlignmentFlag.AlignTop)
        block.addLayout(top)
        hint_label = QLabel(hint)
        hint_label.setObjectName("FieldHint")
        hint_label.setWordWrap(True)
        block.addWidget(hint_label)
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(1)
        spin.setMinimumHeight(34)
        spin.setValue(self._saved_token(key, default))
        if key == "channel_completion_tokens":
            self.channel_token_spin = spin
        else:
            self.thread_token_spin = spin
        block.addWidget(spin)
        return block

    def _int_setting_block(
        self, label: str, hint: str, key: str,
        low: int, high: int, default: int, step: int,
    ) -> QVBoxLayout:
        """One whole-number setting. Saved as text; blank reads as default."""
        block = QVBoxLayout()
        block.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        lab = QLabel(label)
        lab.setObjectName("FieldLabel")
        top.addWidget(lab)
        top.addStretch()
        if key in FIELD_HELP:
            top.addWidget(self._info_button(key), alignment=Qt.AlignmentFlag.AlignTop)
        block.addLayout(top)
        hint_label = QLabel(hint)
        hint_label.setObjectName("FieldHint")
        hint_label.setWordWrap(True)
        block.addWidget(hint_label)
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setMinimumHeight(34)
        if not hasattr(self, "_int_spins"):
            self._int_spins = {}
        self._int_spins[key] = (spin, low, high, default)
        if key == "chat_ctx":
            spin.setObjectName("chat_ctx")
            room = QLabel("room left for memory")
            room.setObjectName("chat_ctx_room")
            room.setWordWrap(True)
            self._chat_ctx_room = room
            spin.valueChanged.connect(lambda _value: self._refresh_chat_ctx_room())
        spin.setValue(self._saved_int(key))
        block.addWidget(spin)
        if key == "chat_ctx":
            block.addWidget(self._chat_ctx_room)
            self._refresh_chat_ctx_room()
        return block

    def _refresh_chat_ctx_room(self) -> None:
        label = getattr(self, "_chat_ctx_room", None)
        if label is None:
            return
        try:
            from core.ctx_budget import current_budget

            budget = current_budget()
            tokens = int(budget.available_tokens)
            chars = int(budget.memory_chars)
            tight = bool(budget.tight)
        except Exception:
            label.setText("room left for memory: unknown")
            label.setStyleSheet("")
            return
        text = f"room left for memory: {tokens} tokens ({chars} characters)"
        if tight:
            text += " Warning: the context window is tight."
            label.setStyleSheet("color: #f0c0c8;")
        else:
            label.setStyleSheet("")
        label.setText(text)

    def _saved_int(self, key: str) -> int:
        from core.ollama_thinking import clamp_int
        _spin, low, high, default = self._int_spins[key]
        raw = (self.data.get(key) or "").strip()
        if not raw:
            return default
        return clamp_int(raw, default, low, high)

    def _saved_token(self, key: str, default: int) -> int:
        try:
            from core.client import LEGACY_CHAT_COMPLETION_TOKENS, clamp_completion_tokens
        except Exception:
            LEGACY_CHAT_COMPLETION_TOKENS = 64

            def clamp_completion_tokens(raw_val, fallback: int) -> int:
                try:
                    n = int(str(raw_val).strip())
                except (TypeError, ValueError):
                    return int(fallback)
                return max(16, min(8192, n))

        raw = (self.data.get(key) or "").strip()
        if not raw:
            return default
        value = clamp_completion_tokens(raw, default)
        if key == "channel_completion_tokens" and value == LEGACY_CHAT_COMPLETION_TOKENS:
            return default
        return value

    def _install_model_combo(self, label: str, hint: str, key: str, slot_id: str, help_key: str) -> QWidget:
        """Editable model combo. The line edit stays in _public_edits."""
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        top = QHBoxLayout()
        lab = QLabel(label)
        lab.setObjectName("FieldLabel")
        top.addWidget(lab)
        top.addStretch()
        if help_key in FIELD_HELP:
            top.addWidget(self._info_button(help_key))
        lay.addLayout(top)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setObjectName("FieldHint")
            hint_label.setWordWrap(True)
            lay.addWidget(hint_label)
        combo = QComboBox()
        combo.setEditable(True)
        combo.setMinimumHeight(34)
        line = combo.lineEdit()
        line.setClearButtonEnabled(True)
        self._public_edits[key] = line
        self._model_combos[slot_id] = combo
        lay.addWidget(combo)
        error = QLabel("")
        error.setObjectName("FieldHint")
        error.setWordWrap(True)
        error.hide()
        self._model_errors[slot_id] = error
        lay.addWidget(error)
        button = QPushButton("Refresh models")
        button.setObjectName("ghost")
        button.setMinimumHeight(34)
        button.setProperty("slot_id", slot_id)
        button.clicked.connect(self._refresh_provider_models)
        self._refresh_buttons.append(button)
        lay.addWidget(button)
        return wrap

    def _model_text(self, key: str) -> str:
        edit = self._public_edits.get(key)
        text = edit.text().strip() if edit is not None else ""
        if text in _PLACEHOLDER_MODELS or text.startswith("No local models"):
            return ""
        return text

    def _scrub_ui(self, text: str) -> str:
        raw = str(text or "")
        for edit in self._secret_edits.values():
            secret = edit.text().strip()
            if secret and len(secret) >= 8 and secret in raw:
                raw = raw.replace(secret, "")
        return raw.strip()

    def _public_model_note(self, models: list, error: str) -> str:
        """A sentence the user can read. Never the key and never a raw body."""
        shown = self._scrub_ui(error)
        if not shown:
            return "" if models else _MODEL_EMPTY
        low = shown.lower()
        refused = ("refused" in low and "key" in low) or "401" in shown or "403" in shown
        leaked = (
            shown[:1] in "{[<"
            or "\n" in shown
            or len(shown) > 180
            or "sk-" in low
            or "bearer " in low
            or "authorization" in low
        )
        if refused:
            return _MODEL_REFUSED
        if leaked:
            return _MODEL_FAILED
        return shown

    def _apply_model_list(self, slot_id: str, models: list, error: str) -> None:
        combo = self._model_combos.get(slot_id)
        if combo is None:
            return
        current = combo.currentText().strip()
        if current in _PLACEHOLDER_MODELS:
            current = ""
        combo.blockSignals(True)
        combo.clear()
        for model in models:
            combo.addItem(str(model), str(model))
        line = combo.lineEdit()
        if current:
            idx = combo.findText(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setEditText(current)
        elif models:
            combo.setCurrentIndex(-1)
            if line is not None:
                line.setText("")
        else:
            combo.setEditText(_MODEL_EMPTY)
        if line is not None and not models:
            line.setPlaceholderText(_MODEL_EMPTY)
        combo.blockSignals(False)
        label = self._model_errors.get(slot_id)
        if label is not None:
            shown = self._public_model_note(list(models or []), error)
            label.setText(shown)
            label.setVisible(bool(shown))

    def _fill_cached_models(self, slot_id: str) -> None:
        try:
            from core.providers.registry import models_for
            view = models_for(slot_id, "", None, refresh=False)
            models = list(view.get("models") or [])
        except Exception:
            models = []
        if slot_id == "gemini" and not models:
            models = list(_GEMINI_PRESETS)
        self._apply_model_list(slot_id, models, "")

    def _fill_llamacpp_models(self) -> None:
        combo = getattr(self, "llamacpp_model_combo", None)
        if combo is None:
            return
        try:
            from core.providers.llamacpp import list_models
            names = list_models()
        except Exception:
            names = []
        current = combo.currentText().strip()
        if current in _PLACEHOLDER_MODELS:
            current = ""
        combo.blockSignals(True)
        combo.clear()
        for name in names:
            combo.addItem(name, name)
        line = combo.lineEdit()
        if current:
            idx = combo.findText(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setEditText(current)
        else:
            combo.setCurrentIndex(-1)
            if line is not None:
                line.setText("")
        if line is not None and not names and not (line.text() or "").strip():
            line.setPlaceholderText("No local models found.")
        try:
            from gui.widgets.runtime_actions import find_server_text

            server_text, _found = find_server_text()
        except Exception:
            server_text = "llama-server: unknown."
        count = "1 local model" if len(names) == 1 else f"{len(names)} local models"
        self._show_runtime_status(f"{server_text} · {count} found.")
        combo.blockSignals(False)

    def _typed_slot_key(self, slot_id: str) -> str:
        field = {"groq": "inf_api_key", "openrouter": "openrouter_api_key", "meta": "meta_api_key", "gemini": "gemini_api_key"}.get(slot_id, "")
        typed = ""
        if field:
            edit = self._secret_edits.get(field)
            if edit is not None:
                typed = edit.text().strip()
        if typed:
            return typed
        from core.providers.registry import key_for
        return key_for("groq" if slot_id == "groq" else slot_id)

    def _refresh_provider_models(self) -> None:
        """Start a worker. This slot does not fetch on the UI thread."""
        running = getattr(self, "_model_worker", None)
        if running is not None and running.isRunning():
            return
        button = self.sender()
        slot_id = ""
        if button is not None:
            slot_id = str(button.property("slot_id") or "")
        if not slot_id:
            return
        button.setEnabled(False)
        try:
            key = self._typed_slot_key(slot_id)
            if self.host is not None and callable(getattr(self.host, "list_models", None)):
                host_list = self.host.list_models
                runner = getattr(self.host, "run_async", None)

                def _work():
                    return dict(host_list(slot_id, True, key) or {})

                def _done(row):
                    models = list((row or {}).get("models") or [])
                    error = str((row or {}).get("error") or "")
                    self._on_provider_models(slot_id, models, error)

                if callable(runner):
                    runner(_work, _done)
                else:
                    _done(_work())
                return
            worker = ProviderModelWorker(slot_id, key)
            worker.done.connect(self._on_provider_models)
            self._model_worker = worker
            worker.start()
        except Exception:
            button.setEnabled(True)
            for other in self._refresh_buttons:
                other.setEnabled(True)
            self._apply_model_list(slot_id, [], _MODEL_FAILED)

    def _on_provider_models(self, slot_id: str, models: list, error: str) -> None:
        for button in self._refresh_buttons:
            button.setEnabled(True)
        self._apply_model_list(str(slot_id or ""), list(models or []), str(error or ""))

    def _share_reasoning(self, backend: str) -> None:
        key = _REASONING_KEYS.get(backend, "")
        flag = bool(self._reasoning_flags.get(backend))
        for name, stored in _REASONING_KEYS.items():
            if stored == key:
                self._reasoning_flags[name] = flag

    def _apply_provider_ui(self):
        if not hasattr(self, "provider_combo"):
            return
        backend = self.provider_combo.currentData() or "cloud"
        groups = (
            (self._cloud_only, "cloud"),
            (self._ollama_only, "ollama"),
            (self._openrouter_only, "openrouter"),
            (getattr(self, "_xai_only", []), "xai"),
            (getattr(self, "_meta_only", []), "meta"),
            (getattr(self, "_gemini_only", []), "gemini"),
            (getattr(self, "_llamacpp_only", []), "llamacpp"),
        )
        for widgets, name in groups:
            for widget in widgets:
                widget.setVisible(backend == name)
        for slot_id in _MODEL_SLOT.values():
            self._fill_cached_models(slot_id)
        if backend == "llamacpp":
            self._fill_llamacpp_models()
        if backend == "ollama":
            self._refresh_ollama_models()
        self._sync_reasoning_box()

    def _selected_backend(self) -> str:
        backend = "cloud"
        if hasattr(self, "provider_combo"):
            backend = self.provider_combo.currentData() or "cloud"
        if backend not in _REASONING_KEYS:
            return "cloud"
        return backend

    def _sync_reasoning_box(self) -> None:
        """Show the switch for the provider selected in the dropdown."""
        if not hasattr(self, "reasoning_box"):
            return
        self.reasoning_box.blockSignals(True)
        self.reasoning_box.setChecked(bool(self._reasoning_flags.get(self._selected_backend())))
        self.reasoning_box.blockSignals(False)

    def _current_ollama_tag(self) -> str:
        if hasattr(self, "ollama_model_combo"):
            text = self.ollama_model_combo.currentText().strip()
            if _valid_ollama_selection(text):
                return text
        return (self._pending_ollama_model or "").strip()

    def _sync_reasoning_mode(self) -> None:
        """Show the saved mode for the Ollama model selected now."""
        if not hasattr(self, "reasoning_mode_combo"):
            return
        from core.ollama_thinking import _tag_key
        tag = _tag_key(self._current_ollama_tag())
        mode = self._reasoning_models.get(tag, "") if tag else ""
        idx = self.reasoning_mode_combo.findData(mode)
        self.reasoning_mode_combo.blockSignals(True)
        self.reasoning_mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.reasoning_mode_combo.blockSignals(False)

    def _on_reasoning_mode_picked(self, _index: int = 0) -> None:
        from core.ollama_thinking import _tag_key
        tag = _tag_key(self._current_ollama_tag())
        if not tag:
            return
        mode = self.reasoning_mode_combo.currentData() or ""
        if mode:
            self._reasoning_models[tag] = mode
        else:
            self._reasoning_models.pop(tag, None)

    def _on_reasoning_toggled(self, checked: bool) -> None:
        backend = self._selected_backend()
        self._reasoning_flags[backend] = bool(checked)
        self._share_reasoning(backend)

    def _on_provider_backend_changed(self, _index: int = 0):
        self._apply_provider_ui()

    def _populate_fields(self):
        for key, edit in self._secret_edits.items():
            val = (self.data.get(key) or "").strip()
            if val:
                edit.setText(val)
            else:
                edit.clear()
        for key, edit in self._public_edits.items():
            if key in ("cloud_model", "openrouter_model", "gemini_model", "bot_extra_names"):
                continue
            edit.setText(str(self.data.get(key) or ""))
        if "bot_extra_names" in self._public_edits:
            from core.bot_identity import DEFAULT_EXTRA_NAMES, format_extra_names, parse_extra_names
            raw_extras = str(self.data.get("bot_extra_names") or "").strip()
            if not raw_extras:
                self._public_edits["bot_extra_names"].setText(format_extra_names(DEFAULT_EXTRA_NAMES))
            elif raw_extras.lower() in ("none", "off", "-"):
                self._public_edits["bot_extra_names"].setText("")
            else:
                self._public_edits["bot_extra_names"].setText(format_extra_names(parse_extra_names(raw_extras)))

        saved_backend = (self.data.get("provider_backend") or "cloud").strip().lower()
        cloud_m = (self.data.get("cloud_model") or "").strip()
        if not cloud_m and saved_backend == "cloud":
            cloud_m = (self.data.get("groq_model") or "").strip()
        cloud_m = cloud_m or _CLOUD_DEFAULT
        if "cloud_model" in self._public_edits:
            self._public_edits["cloud_model"].setText(cloud_m)

        openrouter_m = (self.data.get("openrouter_model") or _OPENROUTER_DEFAULT).strip()
        if "openrouter_model" in self._public_edits:
            self._public_edits["openrouter_model"].setText(openrouter_m or _OPENROUTER_DEFAULT)

        gemini_m = (self.data.get("gemini_model") or _GEMINI_DEFAULT).strip()
        if "gemini_model" in self._public_edits:
            self._public_edits["gemini_model"].setText(gemini_m or _GEMINI_DEFAULT)

        self._pending_ollama_model = (
            self.data.get("ollama_model") or _OLLAMA_DEFAULT
        ).strip() or _OLLAMA_DEFAULT

        if hasattr(self, "search_provider_combo"):
            choice = (self.data.get("search_provider") or "grok").strip().lower()
            idx = self.search_provider_combo.findData(choice)
            self.search_provider_combo.setCurrentIndex(idx if idx >= 0 else 0)

        if hasattr(self, "provider_combo"):
            backend = (self.data.get("provider_backend") or "cloud").strip().lower()
            if backend not in _PROVIDER_IDS:
                backend = "cloud"
            idx = self.provider_combo.findData(backend)
            self.provider_combo.blockSignals(True)
            self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.provider_combo.blockSignals(False)


        from core.ollama_thinking import parse_model_modes
        self._reasoning_models = parse_model_modes(self.data.get("reasoning_models"))
        if hasattr(self, "reasoning_box"):
            from core.admin_tools import flag_on
            self._reasoning_flags = {
                name: flag_on(self.data.get(key), "")
                for name, key in _REASONING_KEYS.items()
            }
        self._apply_provider_ui()
        if hasattr(self, "security_admin_box"):
            from core.admin_tools import flag_on
            self.security_admin_box.blockSignals(True)
            self.security_admin_box.setChecked(flag_on(self.data.get("admin_tools"), ""))
            self.security_admin_box.blockSignals(False)
        if hasattr(self, "asset_enabled_box"):
            from core.tools import prompt_choice
            self.asset_enabled_box.setChecked(
                prompt_choice(self.data.get("asset_enabled"), default=False)
            )
            self.asset_owner_only_box.setChecked(
                prompt_choice(self.data.get("asset_owner_only"), default=True)
            )
            self.asset_adult_box.setChecked(
                prompt_choice(self.data.get("asset_adult_enabled"), default=False)
            )
            self.asset_approval_box.setChecked(
                prompt_choice(self.data.get("asset_approval_enabled"), default=True)
            )
            self._sync_asset_toggles()
        if hasattr(self, "_prompt_tool_boxes"):
            from core.tools import prompt_choice
            for name, box in self._prompt_tool_boxes.items():
                stored = self.data.get(f"tool_{name}")
                if name == "web_search" and not str(stored or "").strip():
                    stored = self.data.get("tool_duckduckgo")
                box.setChecked(prompt_choice(stored, default=True))
            self.prompt_episodic_box.setChecked(
                prompt_choice(self.data.get("prompt_episodic"), default=True)
            )
        for key, (spin, *_rest) in getattr(self, "_int_spins", {}).items():
            spin.setValue(self._saved_int(key))
        if hasattr(self, "channel_token_spin"):
            low, high, channel_default, thread_default = self._token_limits()
            del low, high
            self.channel_token_spin.setValue(
                self._saved_token("channel_completion_tokens", channel_default)
            )
            self.thread_token_spin.setValue(
                self._saved_token("thread_completion_tokens", thread_default)
            )

    def _refresh_ollama_models(self):
        if not hasattr(self, "ollama_model_combo"):
            return
        self.ollama_model_combo.clear()
        self.ollama_model_combo.addItem("Fetching local models...", "")
        process = QProcess(self)
        self._ollama_process = process
        process.finished.connect(
            lambda code, _status, p=process: self._handle_ollama_list(p, code)
        )
        process.start("ollama", ["list"])

    def _handle_ollama_list(self, process: QProcess, exit_code: int):
        if not hasattr(self, "ollama_model_combo"):
            return
        self.ollama_model_combo.blockSignals(True)
        self.ollama_model_combo.clear()
        if exit_code != 0:
            self.ollama_model_combo.addItem("Ollama not running", "")
            self.ollama_model_combo.blockSignals(False)
            return
        raw = process.readAllStandardOutput()
        output = bytes(raw).decode("utf-8", errors="replace")
        lines = output.splitlines()
        models = [line.split()[0] for line in lines[1:] if line.split()]
        if not models:
            self.ollama_model_combo.addItem("No local models found", "")
        else:
            for m in models:
                self.ollama_model_combo.addItem(m, m)
            want = self._pending_ollama_model
            i = self.ollama_model_combo.findText(want)
            if i >= 0:
                self.ollama_model_combo.setCurrentIndex(i)
        self.ollama_model_combo.blockSignals(False)
        self._sync_reasoning_mode()

    def begin_save_spinner(self, message: str = "Saving…"):
        """Show the header spinner and keep it spinning until end_save_spinner."""
        if not hasattr(self, "save_loader"):
            return
        self._save_spin_token = getattr(self, "_save_spin_token", 0) + 1
        self.save_loader.set_busy(True, message)

    def end_save_spinner(self, ok: bool = True, note: str = ""):
        if not hasattr(self, "save_loader"):
            return
        token = getattr(self, "_save_spin_token", 0)
        if not note:
            note = "Saved" if ok else "Save failed"
        self.save_loader.set_state("online" if ok else "error", note)

        def _idle(expected=token):
            if getattr(self, "_save_spin_token", 0) != expected:
                return
            worker = getattr(self, "_save_worker", None)
            if worker is not None and worker.isRunning():
                return
            self.save_loader.set_state("offline")

        QTimer.singleShot(700, _idle)

    def flash_save_spinner(self, ms: int = 700):
        self.begin_save_spinner()
        QTimer.singleShot(ms, lambda: self.end_save_spinner(True))

    def _toggle_secret_visibility(self, checked: bool):
        mode = QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        for edit in self._secret_edits.values():
            edit.setEchoMode(mode)
        for attr in ("grok_key_edit", "gemini_chat_key_edit"):
            mirror = getattr(self, attr, None)
            if mirror is not None:
                mirror.setEchoMode(mode)

    def open_provider_window(self):
        self.provider_window = ProviderWindow(settings_window=self)
        self.provider_window.show()
        self.provider_window.raise_()
        self.provider_window.activateWindow()

    def _runtime_actions(self):
        actions = getattr(self, "_runtime_actions_obj", None)
        if actions is None:
            from gui.widgets.runtime_actions import RuntimeActions

            actions = RuntimeActions(self)
            actions.status.connect(self._show_runtime_status)
            actions.rescanned.connect(self._fill_llamacpp_models)
            self._runtime_actions_obj = actions
        return actions

    def _show_runtime_status(self, text: str) -> None:
        label = getattr(self, "runtime_status", None)
        if label is not None:
            label.setText(self._scrub_ui(text))

    def refresh_runtime(self):
        """Rescan llama-server, the automatic models folders, and the additional folders."""
        self._runtime_actions().refresh()

    def open_extra_folders(self):
        from gui.widgets.runtime_actions import ExtraFoldersDialog

        dialog = ExtraFoldersDialog(self)
        if dialog.exec():
            try:
                self.data = load_settings()
            except Exception:
                pass
            self._fill_llamacpp_models()
            self._show_runtime_status(self._runtime_actions().summary())

    def open_runtime_window(self):
        from gui.widgets.runtimewindow import RuntimeWindow
        if not getattr(self, "runtime_window", None):
            self.runtime_window = RuntimeWindow(settings_window=self)
        self.runtime_window.show()
        self.runtime_window.raise_()
        self.runtime_window.activateWindow()
        self.runtime_window.reload_view()

    def open_reasoning_window(self):
        main = self.main_window
        if main is not None and hasattr(main, "open_reasoning_window"):
            main.open_reasoning_window()
            return
        from gui.widgets.reasoningwindow import ReasoningWindow
        if not getattr(self, "reasoning_window", None):
            self.reasoning_window = ReasoningWindow()
        self.reasoning_window.show()
        self.reasoning_window.raise_()
        self.reasoning_window.activateWindow()

    def open_summarizer_window(self):
        from gui.widgets.summarizerwindow import SummarizerWindow
        self.summarizer_window = SummarizerWindow(settings_window=self)
        self.summarizer_window.show()
        self.summarizer_window.raise_()
        self.summarizer_window.activateWindow()

    def open_context_editor(self):
        main = self.main_window
        if main is not None and hasattr(main, "open_context_editor"):
            main.open_context_editor()
            return
        from gui.widgets.contexteditor import ContextEditorWindow
        if not getattr(self, "context_window", None):
            self.context_window = ContextEditorWindow(main_window=self.main_window)
        self.context_window.show()
        self.context_window.raise_()
        self.context_window.activateWindow()

    def open_economy_window(self):
        main = self.main_window
        if main is not None and hasattr(main, "open_economy_window"):
            main.open_economy_window()
            return
        from gui.widgets.economywindow import EconomyWindow
        if not hasattr(self, "economy_window") or not self.economy_window:
            self.economy_window = EconomyWindow(main_window=self.main_window)
        self.economy_window.show()
        self.economy_window.raise_()
        self.economy_window.activateWindow()

    def open_personality_window(self):
        self.personality_window = PersonalityWindow(settings_window=self)
        self.personality_window.show()
        self.personality_window.raise_()
        self.personality_window.activateWindow()

    def open_unifier_window(self):
        if self.main_window and hasattr(self.main_window, "on_unifier_clicked"):
            self.main_window.on_unifier_clicked()
        else:
            QMessageBox.information(
                self, "Unifier",
                "Open Unifier from the main window once the control panel is ready.",
            )

    def _browse_project(self):
        start = self.project_path_edit.text().strip() or PROJECT_ROOT
        path = QFileDialog.getExistingDirectory(
            self, "Select eche_source folder", start
        )
        if path:
            self.project_path_edit.setText(path)

    def _redetect_path(self):
        try:
            from core.paths import source_root
            path = source_root(None) or resolve_source_root(None)
        except Exception:
            path = resolve_source_root(None)
        self.project_path_edit.setText(path)
        self.update_status.setText(f"Re-detected source: {path}")

    def _collect_payload(self) -> dict:
        payload: dict = {}
        for key, edit in self._secret_edits.items():
            payload[key] = edit.text().strip()
        for key, edit in self._public_edits.items():
            if key in (
                "cloud_model", "groq_model", "ollama_model", "openrouter_model",
                "xai_model", "meta_model", "gemini_model", "llamacpp_model",
            ):
                continue
            if key == "bot_extra_names":
                from core.bot_identity import CLEAR_EXTRA_SENTINEL, format_extra_names, parse_extra_names
                typed_extras = edit.text().strip()
                parsed_extras = parse_extra_names(typed_extras)
                payload[key] = format_extra_names(parsed_extras) if parsed_extras else CLEAR_EXTRA_SENTINEL
            else:
                payload[key] = edit.text().strip()

        backend = "cloud"
        if hasattr(self, "provider_combo"):
            backend = self.provider_combo.currentData() or "cloud"
        payload["provider_backend"] = backend
        if hasattr(self, "search_provider_combo"):
            payload["search_provider"] = self.search_provider_combo.currentData() or "grok"
        else:
            payload["search_provider"] = str(self.data.get("search_provider") or "").strip()

        cloud_m = ""
        if "cloud_model" in self._public_edits:
            cloud_m = self._public_edits["cloud_model"].text().strip()
        if not cloud_m:
            cloud_m = (self.data.get("cloud_model") or _CLOUD_DEFAULT).strip()
        payload["cloud_model"] = cloud_m or _CLOUD_DEFAULT

        ollama_m = (self.data.get("ollama_model") or _OLLAMA_DEFAULT).strip()
        if hasattr(self, "ollama_model_combo"):
            text = self.ollama_model_combo.currentText().strip()
            data = self.ollama_model_combo.currentData()
            if _valid_ollama_selection(text):
                ollama_m = text
            elif data and _valid_ollama_selection(str(data)):
                ollama_m = str(data).strip()
        payload["ollama_model"] = ollama_m or _OLLAMA_DEFAULT
        self._pending_ollama_model = payload["ollama_model"]

        openrouter_m = (self.data.get("openrouter_model") or _OPENROUTER_DEFAULT).strip()
        if "openrouter_model" in self._public_edits:
            typed = self._public_edits["openrouter_model"].text().strip()
            if typed:
                openrouter_m = typed
        payload["openrouter_model"] = openrouter_m or _OPENROUTER_DEFAULT
        payload["xai_model"] = self._model_text("xai_model")
        payload["meta_model"] = self._model_text("meta_model")
        payload["gemini_model"] = self._model_text("gemini_model") or _GEMINI_DEFAULT
        payload["llamacpp_model"] = self._model_text("llamacpp_model")

        try:
            from core.media_scan import reject_image_model
            payload["cloud_model"] = reject_image_model(payload["cloud_model"], _CLOUD_DEFAULT)
            payload["ollama_model"] = reject_image_model(payload["ollama_model"], _OLLAMA_DEFAULT)
            payload["openrouter_model"] = reject_image_model(payload["openrouter_model"], _OPENROUTER_DEFAULT)
            payload["xai_model"] = reject_image_model(payload["xai_model"], "")
            payload["meta_model"] = reject_image_model(payload["meta_model"], "")
            payload["gemini_model"] = reject_image_model(payload["gemini_model"], _GEMINI_DEFAULT)
            payload["llamacpp_model"] = reject_image_model(payload["llamacpp_model"], "")
        except Exception:
            pass
        if backend == "ollama":
            payload["groq_model"] = payload["ollama_model"]
        elif backend == "openrouter":
            payload["groq_model"] = payload["openrouter_model"]
        elif backend == "xai":
            payload["groq_model"] = payload.get("xai_model") or ""
        elif backend == "meta":
            payload["groq_model"] = payload.get("meta_model") or ""
        elif backend == "gemini":
            payload["groq_model"] = payload.get("gemini_model") or _GEMINI_DEFAULT
        elif backend == "llamacpp":
            payload["groq_model"] = payload.get("llamacpp_model") or ""
        else:
            payload["groq_model"] = payload["cloud_model"]

        if hasattr(self, "channel_token_spin"):
            payload["channel_completion_tokens"] = str(self.channel_token_spin.value())
            payload["thread_completion_tokens"] = str(self.thread_token_spin.value())
        for key in ("reasoning_budget", "chat_ctx"):
            spins = getattr(self, "_int_spins", {})
            if key in spins:
                payload[key] = str(spins[key][0].value())
            else:
                payload[key] = str(self.data.get(key) or "").strip()
        # A later Settings save must not blank the backend the Runtime window stored.
        payload["runtime_backend"] = str(self.data.get("runtime_backend") or "").strip()
        if hasattr(self, "project_path_edit"):
            payload["project_path"] = self.project_path_edit.text().strip()
        if hasattr(self, "update_branch_edit"):
            from core.app_update import clean_branch
            payload["update_branch"] = clean_branch(self.update_branch_edit.text())
        else:
            payload["update_branch"] = str(self.data.get("update_branch") or "").strip()
        if hasattr(self, "mask_slurs_box"):
            payload["memory_mask_slurs"] = "1" if self.mask_slurs_box.isChecked() else "0"
        else:
            payload["memory_mask_slurs"] = str(self.data.get("memory_mask_slurs") or "").strip()
        if hasattr(self, "security_admin_box"):
            payload["admin_tools"] = "1" if self.security_admin_box.isChecked() else "0"
        else:
            admin = (self.data.get("admin_tools") or "").strip()
            try:
                admin = (load_settings().get("admin_tools") or admin).strip()
            except Exception:
                pass
            payload["admin_tools"] = admin
        if hasattr(self, "asset_enabled_box"):
            self._sync_asset_toggles()
            payload["asset_enabled"] = "1" if self.asset_enabled_box.isChecked() else "0"
            payload["asset_owner_only"] = "1" if self.asset_owner_only_box.isChecked() else "0"
            payload["asset_adult_enabled"] = "1" if self.asset_adult_box.isChecked() else "0"
            payload["asset_approval_enabled"] = "1" if self.asset_approval_box.isChecked() else "0"
        if hasattr(self, "_prompt_tool_boxes"):
            for name, box in self._prompt_tool_boxes.items():
                payload[f"tool_{name}"] = "1" if box.isChecked() else "0"
            payload["prompt_episodic"] = "1" if self.prompt_episodic_box.isChecked() else "0"
        else:
            for key in (
                "tool_web_search",
                "tool_duckduckgo",
                "tool_thread",
                "tool_context_raw",
                "prompt_episodic",
            ):
                payload[key] = str(self.data.get(key) or "").strip()
        if hasattr(self, "reasoning_box"):
            selected = self._selected_backend()
            self._reasoning_flags[selected] = self.reasoning_box.isChecked()
            self._share_reasoning(selected)
            for name, key in _REASONING_KEYS.items():
                payload[key] = "1" if self._reasoning_flags.get(name) else "0"
        else:
            for key in _REASONING_KEYS.values():
                payload[key] = str(self.data.get(key) or "").strip()
        from core.ollama_thinking import format_model_modes
        payload["reasoning_models"] = format_model_modes(self._reasoning_models)
        # The main-window Default tools switch is not on this form.
        # Keep whatever it last saved so a settings save does not turn it back on.
        try:
            payload["default_tools"] = (load_settings().get("default_tools") or "").strip()
        except Exception:
            payload["default_tools"] = (self.data.get("default_tools") or "").strip()
        owner_raw = (payload.get("owner_id") or "").strip()
        if owner_raw:
            from core.admin_tools import parse_owner_ids
            parsed_owners = parse_owner_ids(owner_raw)
            if parsed_owners:
                payload["owner_id"] = ", ".join(str(item) for item in parsed_owners)
        return payload

    def _on_security_admin_toggled(self, checked: bool):
        window = self.main_window
        box = getattr(window, "admin_tools_box", None) if window is not None else None
        if box is not None:
            if box.isChecked() != checked:
                box.setChecked(checked)
            return
        try:
            settings = load_settings()
            settings["admin_tools"] = "1" if checked else "0"
            save_settings(settings)
        except Exception as e:
            self.security_admin_box.blockSignals(True)
            self.security_admin_box.setChecked(not checked)
            self.security_admin_box.blockSignals(False)
            if self.main_window and hasattr(self.main_window, "append_log"):
                self.main_window.append_log(f"[WARN] Could not save admin tools toggle: {e}")

    def _installed_update_branch(self) -> str:
        """Branch Update Eche pulls when the branch field is blank."""
        try:
            from core.app_update import default_source_target, resolve_update_branch
            stored = (self.data.get("project_path") or "").strip() or None
            return resolve_update_branch(None, default_source_target(stored))
        except Exception:
            return "main"

    def check_for_updates(self):
        from core.app_update import clean_branch, default_source_target, resolve_update_branch

        local = bool(self.radio_local.isChecked())
        typed = self.project_path_edit.text().strip()
        if local:
            target = typed
            try:
                from core.paths import is_buildable_source
            except Exception:
                is_buildable_source = is_source_tree  # type: ignore
            if not target or not is_buildable_source(target):
                show_error(
                    self,
                    "Local source not found",
                    "Pick the eche_source folder that contains BUILD.bat, core/, and gui/.",
                    hint="Browse to the source tree, not the portable eche folder.",
                    details=typed or "(empty)",
                )
                return
        else:
            target = default_source_target(typed or None)

        self._update_target = os.path.abspath(target)
        typed_branch = ""
        if hasattr(self, "update_branch_edit"):
            typed_branch = self.update_branch_edit.text().strip()
        if typed_branch and not clean_branch(typed_branch):
            show_error(
                self,
                "Update branch not valid",
                "The GitHub branch must be a plain branch name, like main or asset-toggles.",
                hint="Clear the field to use the branch this install came from.",
                details=typed_branch,
            )
            return
        self._update_branch = resolve_update_branch(typed_branch, self._update_target)
        where = (
            f"GitHub (sevinOG/eche, {self._update_branch})" if not local else self._update_target
        )
        git_note = ""
        if not local and os.path.isdir(os.path.join(self._update_target, ".git")):
            git_note = (
                "\n\nThat folder is a git checkout. "
                "The GitHub copy overwrites code files there."
            )
        reply = QMessageBox.question(
            self,
            "Update Eche?",
            "Eche will close so the update can replace the running files.\n\n"
            f"Source: {where}\n"
            f"Build in: {self._update_target}\n\n"
            "A command window named Eche update stays open, runs the build, "
            "and starts Eche again. Cookies, settings, and secrets stay in place. "
            f"Code files are updated.{git_note}\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if local:
            payload = self._collect_payload()
            payload["project_path"] = self._update_target
            try:
                save_settings(payload)
            except Exception as exc:
                if self.main_window and hasattr(self.main_window, "append_log"):
                    self.main_window.append_log(f"[update] Could not save the source path: {exc}")

        self.check_btn.setEnabled(False)
        self.stack.setEnabled(False)
        self.update_status.setText(
            "Downloading from GitHub…" if not local else "Preparing the local update…"
        )
        if hasattr(self, "update_loader"):
            self.update_loader.set_busy(True, self.update_status.text())
        self._update_worker = UpdatePrepareWorker(
            "github" if not local else "local",
            branch=getattr(self, "_update_branch", None),
        )
        self._update_worker.log_line.connect(self._on_update_log)
        self._update_worker.finished_ok.connect(self._on_update_ready)
        self._update_worker.start()
        try:
            from core.audit import safe_activity
            safe_activity(
                "updater",
                action="check-for-updates",
                outcome="success",
                mode="local" if local else "github",
            )
        except Exception:
            pass

    def _on_update_log(self, line: str):
        self.update_status.setText(line[:240] if line else "Working…")
        if self.main_window and hasattr(self.main_window, "append_log"):
            self.main_window.append_log(f"[update] {line}")

    def _on_update_ready(self, ok: bool, stage_or_error: str):
        if not ok:
            self.check_btn.setEnabled(True)
            self.stack.setEnabled(True)
            if hasattr(self, "update_loader"):
                self.update_loader.set_state("error")
                QTimer.singleShot(1200, lambda: self.update_loader.set_state("offline"))
            self.update_status.setText(stage_or_error.split("\n")[0][:240])
            log = self.main_window.append_log if self.main_window else None
            present_failure(self, stage_or_error, log_fn=log, default_title="Update failed")
            return

        stage = stage_or_error.strip() or None
        target = getattr(self, "_update_target", "") or ""
        try:
            from core.app_update import launch_handoff, relaunch_command, write_handoff_script

            script = write_handoff_script(
                pid=os.getpid(),
                target=target,
                relaunch=relaunch_command(target),
                stage=stage,
            )
            launch_handoff(script)
        except Exception as exc:
            self.check_btn.setEnabled(True)
            self.stack.setEnabled(True)
            if hasattr(self, "update_loader"):
                self.update_loader.set_state("error")
            self.update_status.setText(str(exc)[:240])
            log = self.main_window.append_log if self.main_window else None
            present_failure(self, str(exc), log_fn=log, default_title="Update failed")
            return

        self.update_status.setText("Closing Eche. The Eche update window will finish the build.")
        if hasattr(self, "update_loader"):
            self.update_loader.set_busy(True, "Closing…")
        if self.main_window and hasattr(self.main_window, "shutdown_for_update"):
            self.main_window.shutdown_for_update()
            return
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            QTimer.singleShot(400, app.quit)

    def _save_busy(self) -> bool:
        worker = getattr(self, "_save_worker", None)
        return worker is not None and worker.isRunning()

    def show_notice(self, text: str) -> None:
        if hasattr(self, "notice"):
            self.notice.setText(str(text or "").strip())

    def set_install_status(self, row: dict | None = None) -> None:
        """Show host install/update progress on the Managed backend card.

        row: {phase: idle|running|finished|failed, line, percent (0-100 or None), outcome}.
        While running the Install/Update/Roll back buttons are disabled.
        """
        if not hasattr(self, "install_progress"):
            return
        row = dict(row or {})
        phase = str(row.get("phase") or "")
        line = str(row.get("line") or row.get("error") or "")
        if phase == "failed" and row.get("error"):
            line = str(row.get("error"))
        percent = row.get("percent")
        running = phase == "running"
        self._install_busy = running
        for name in ("install_btn", "update_btn", "stop_and_update_btn"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(not running)
        stop_upd = getattr(self, "stop_and_update_btn", None)
        if stop_upd is not None:
            can_stop_upd = (
                phase == "failed"
                and "stop eche" in line.lower()
                and callable(getattr(self.host, "stop_and_update_backend", None))
            )
            stop_upd.setVisible(can_stop_upd)
        rollback = getattr(self, "rollback_btn", None)
        if rollback is not None:
            if running:
                rollback.setEnabled(False)
            else:
                rollback.setEnabled(bool(getattr(self, "_rollback_available", False)))
        self.install_progress.setVisible(running)
        if running:
            if isinstance(percent, (int, float)) and not isinstance(percent, bool):
                self.install_progress.setRange(0, 100)
                self.install_progress.setValue(int(percent))
            else:
                self.install_progress.setRange(0, 0)
        self.install_status.setVisible(bool(line))
        self.install_status.setText(line)
        color = {"failed": "#f87171", "finished": "#4ade80"}.get(phase, "")
        self.install_status.setStyleSheet(f"color: {color};" if color else "")

    def set_version_info(self, active: str = "", rollback: str = "", installed: bool = False) -> None:
        if hasattr(self, "version_label"):
            if active:
                self.version_label.setText(f"Installed: {active}")
            elif installed:
                self.version_label.setText("Installed")
            else:
                self.version_label.setText("Installed: not installed")
        if hasattr(self, "rollback_label"):
            self.rollback_label.setText(f"Previous version: {rollback}" if rollback else "")
        if hasattr(self, "install_btn"):
            self.install_btn.setVisible(not installed)
        if hasattr(self, "update_btn"):
            self.update_btn.setVisible(bool(installed))
        self._rollback_available = bool(rollback)
        if hasattr(self, "rollback_btn"):
            self.rollback_btn.setEnabled(bool(rollback) and not getattr(self, "_install_busy", False))

    def apply_runtime_state(self, state: dict | None) -> None:
        state = dict(state or {})
        self._runtime_state = state
        if not hasattr(self, "use_runtime"):
            return
        aliases = [str(a).strip() for a in (state.get("aliases") or []) if str(a).strip()]
        selected = str(state.get("selected") or "").strip()
        enabled = bool(state.get("enabled"))
        self.use_runtime.blockSignals(True)
        self.use_runtime.setChecked(enabled)
        self.use_runtime.blockSignals(False)
        self.runtime_model.blockSignals(True)
        self.runtime_model.clear()
        for alias in aliases:
            self.runtime_model.addItem(alias)
        if selected and self.runtime_model.findText(selected) < 0:
            self.runtime_model.addItem(selected)
        if selected:
            idx = self.runtime_model.findText(selected)
            if idx >= 0:
                self.runtime_model.setCurrentIndex(idx)
        self.runtime_model.setEnabled(enabled)
        self.runtime_model.blockSignals(False)

    def collect_runtime_changes(self) -> dict:
        if not hasattr(self, "use_runtime"):
            return {}
        return {
            "enabled": bool(self.use_runtime.isChecked()),
            "model": self.runtime_model.currentText().strip(),
            "previous": dict(self._runtime_state.get("previous") or {}),
        }

    def load_from_host(
        self,
        values: dict | None,
        secrets_set: dict | None = None,
        runtime: dict | None = None,
    ) -> None:
        self.data = dict(values or {})
        self._hosted_secrets_set = {str(k): bool(v) for k, v in (secrets_set or {}).items()}
        self._populate_fields()
        for key, edit in self._secret_edits.items():
            edit.clear()
            edit.setPlaceholderText(
                "Saved — type to replace" if self._hosted_secrets_set.get(key) else "Not set"
            )
        if runtime is not None:
            self.apply_runtime_state(runtime)

    def _collect_hosted_payload(self) -> dict:
        full = self._collect_payload()
        out: dict = {}
        for key, value in full.items():
            if key in self._secret_edits:
                # Never overwrite an already-saved secret with a blank edit.
                if str(value or "").strip():
                    out[key] = str(value).strip()
            else:
                out[key] = value
        # In hosted mode, keep default_tools out unless explicitly set on the form
        if "default_tools" in out and not out["default_tools"] and not self.data.get("default_tools"):
            out.pop("default_tools", None)
        return out

    def save(self):
        if self._save_busy():
            return
        if self.host is not None and callable(getattr(self.host, "save_settings", None)):
            self.save_btn.setEnabled(False)
            self.stack.setEnabled(False)
            self.begin_save_spinner("Saving…")
            eche_changes = self._collect_hosted_payload()
            if not (eche_changes.get("provider_backend") or "").strip():
                eche_changes["provider_backend"] = "cloud"
            runtime_changes = self.collect_runtime_changes()
            host_save = self.host.save_settings
            runner = getattr(self.host, "run_async", None)

            def _work():
                return dict(host_save(eche_changes, runtime_changes) or {})

            def _done(res):
                self.save_btn.setEnabled(True)
                self.stack.setEnabled(True)
                if not res or res.get("ok") is False:
                    self.end_save_spinner(False)
                    err = str((res or {}).get("error") or "Settings could not be saved.")
                    self.show_notice(err)
                    return
                if "values" in res or "secrets_set" in res:
                    self.load_from_host(
                        res.get("values"),
                        res.get("secrets_set"),
                        res.get("runtime"),
                    )
                self.end_save_spinner(True)
                self.show_notice(str(res.get("notice") or "Saved."))

            if callable(runner):
                runner(_work, _done)
            else:
                try:
                    _done(_work())
                except Exception as exc:
                    _done({"ok": False, "error": str(exc) or "Settings could not be saved."})
            return

        self.save_btn.setEnabled(False)
        self.stack.setEnabled(False)
        self.begin_save_spinner("Saving…")
        payload = self._collect_payload()
        if not (payload.get("provider_backend") or "").strip():
            payload["provider_backend"] = "cloud"
        # Return to the event loop first so the spinner can paint, then write.
        QTimer.singleShot(0, lambda: self._start_save_worker(payload, clear=False))

    def _start_save_worker(self, payload: dict | None, *, clear: bool):
        self._save_was_clear = clear
        self._save_worker = SettingsSaveWorker(payload, clear=clear)
        self._save_worker.finished_ok.connect(self._on_settings_saved)
        self._save_worker.start()

    def _on_settings_saved(self, ok: bool, err: str):
        self.save_btn.setEnabled(True)
        self.stack.setEnabled(True)
        if getattr(self, "_save_was_clear", False):
            self._save_was_clear = False
            if not ok:
                self.end_save_spinner(False)
                show_error(self, "Clear failed", err or "Stored secrets could not be removed.")
                return
            for edit in self._secret_edits.values():
                edit.clear()
            try:
                self.data = load_settings()
            except Exception:
                pass
            self.end_save_spinner(True, "Cleared")
            QMessageBox.information(self, "Cleared", "Stored secrets were removed.")
            return
        if not ok:
            self.end_save_spinner(False)
            show_error(self, "Save failed", err or "Settings could not be saved.")
            return
        try:
            self.data = load_settings()
            self._populate_fields()
            main_box = getattr(self.main_window, "admin_tools_box", None)
            if main_box is not None:
                from core.admin_tools import flag_on
                on = flag_on(self.data.get("admin_tools"), "")
                if main_box.isChecked() != on:
                    main_box.blockSignals(True)
                    main_box.setChecked(on)
                    main_box.blockSignals(False)
            if hasattr(self, "project_path_edit"):
                self.project_path_edit.setText(
                    resolve_source_root((self.data.get("project_path") or "").strip() or None)
                )
        except Exception as exc:
            self.end_save_spinner(False)
            show_error(self, "Save failed", str(exc) or "Settings were written, then the form failed to reload.")
            return
        self.end_save_spinner(True)
        try:
            from core.paths import package_root
            from core.secrets import settings_path, secrets_path
            root = package_root()
            pub = settings_path(root)
            sec = secrets_path(root)
        except Exception:
            pub = "config/settings.json"
            sec = "config/secrets.dpapi.json"
        QMessageBox.information(
            self,
            "Saved",
            "Settings written to the portable package:\n\n"
            f"• Public (model, server IDs, paths, provider):\n  {pub}\n"
            "  (plain JSON — not encrypted)\n\n"
            f"• Secrets (tokens / API keys):\n  {sec}\n"
            "  (Windows DPAPI for this user only)\n\n"
            "Restart the bot after provider changes.",
        )

    def clear_secrets(self):
        reply = QMessageBox.question(
            self,
            "Clear secrets?",
            "Remove all stored API tokens from secure storage?\n"
            "Public IDs (server / thread / model) are kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if self._save_busy():
            return
        self.save_btn.setEnabled(False)
        self.begin_save_spinner("Clearing secrets…")
        QTimer.singleShot(0, lambda: self._start_save_worker(None, clear=True))