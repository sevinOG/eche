# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
# Owner-only runtime window. Nothing is fetched or started from __init__.

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_BACKENDS = ("auto", "vulkan", "hip")
_HF_REVISION = "main"


def _public_sentence(text: str) -> str:
    raw = " ".join(str(text or "").split())
    low = raw.lower()
    if any(mark in low for mark in ("authorization", "bearer ", "api_key", "sk-")):
        return "The request failed."
    if not raw:
        return "The request failed."
    if raw[-1] not in ".!?":
        raw += "."
    return raw


class _JobBridge(QObject):
    """Hop progress and the outcome back to the window thread."""

    finished = pyqtSignal(str)
    progressed = pyqtSignal(str)


class RuntimeWindow(QWidget):
    """GGUF folders, llama-server path, and confirmed downloads."""

    def __init__(self, settings_window=None):
        super().__init__()
        self.settings_window = settings_window
        self.setWindowTitle("Runtime")
        self.resize(720, 640)
        self._entries: list = []
        self._busy = False
        self._thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._bridge: _JobBridge | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        title = QLabel("Runtime")
        title.setObjectName("Title")
        root.addWidget(title)

        self.model_list = QListWidget()
        self.model_list.setObjectName("gguf_list")
        self.model_list.currentRowChanged.connect(lambda _row: self._refresh_gpu())
        root.addWidget(self.model_list, stretch=1)
        self.model_hint = QLabel(
            "This list is informational. The chat model is chosen under Provider & Model."
        )
        self.model_hint.setObjectName("FieldHint")
        self.model_hint.setWordWrap(True)
        root.addWidget(self.model_hint)

        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("Backend"))
        self.backend_combo = QComboBox()
        self.backend_combo.setObjectName("runtime_backend")
        for name in _BACKENDS:
            self.backend_combo.addItem(name, name)
        backend_row.addWidget(self.backend_combo, stretch=1)
        root.addLayout(backend_row)

        server_row = QHBoxLayout()
        self.server_edit = QLineEdit()
        self.server_edit.setObjectName("runtime_server_path")
        self.server_edit.setPlaceholderText("llama-server path (blank uses the installed build)")
        self.server_edit.setClearButtonEnabled(True)
        server_row.addWidget(self.server_edit, stretch=1)
        browse = QPushButton("Browse")
        browse.setObjectName("ghost")
        browse.clicked.connect(lambda: self._browse_server())
        server_row.addWidget(browse)
        root.addLayout(server_row)

        root.addWidget(QLabel("Extra GGUF folders"))
        self.extra_list = QListWidget()
        self.extra_list.setObjectName("runtime_extra_dirs")
        root.addWidget(self.extra_list)
        extra_row = QHBoxLayout()
        add_btn = QPushButton("Add folder")
        add_btn.setObjectName("ghost")
        add_btn.clicked.connect(lambda: self._add_folder())
        remove_btn = QPushButton("Remove folder")
        remove_btn.setObjectName("ghost")
        remove_btn.clicked.connect(lambda: self._remove_folder())
        extra_row.addWidget(add_btn)
        extra_row.addWidget(remove_btn)
        extra_row.addStretch(1)
        root.addLayout(extra_row)

        self.gpu_line = QLabel("Chat estimate: unknown.")
        self.gpu_line.setObjectName("gpu_line")
        self.gpu_line.setWordWrap(True)
        root.addWidget(self.gpu_line)
        self.checker_line = QLabel("Checker estimate: unknown.")
        self.checker_line.setObjectName("checker_line")
        self.checker_line.setWordWrap(True)
        root.addWidget(self.checker_line)

        self.form_error = QLabel("")
        self.form_error.setObjectName("form_error")
        self.form_error.setWordWrap(True)
        root.addWidget(self.form_error)

        self.status_label = QLabel("Nothing is downloaded until you confirm it.")
        self.status_label.setObjectName("status_label")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        actions = QHBoxLayout()
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(lambda: self._save())
        self.download_release_btn = QPushButton("Download llama-server")
        self.download_release_btn.clicked.connect(lambda: self._download_release())
        self.download_checker_btn = QPushButton("Download checker")
        self.download_checker_btn.clicked.connect(lambda: self._download_checker())
        self.download_chat_btn = QPushButton("Download chat model")
        self.download_chat_btn.clicked.connect(lambda: self._download_chat())
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(lambda: self._cancel())
        for button in (
            self.save_btn,
            self.download_release_btn,
            self.download_checker_btn,
            self.download_chat_btn,
            self.cancel_btn,
        ):
            actions.addWidget(button)
        root.addLayout(actions)
        self._download_buttons = (
            self.download_release_btn,
            self.download_checker_btn,
            self.download_chat_btn,
        )

        self._load_form()
        self.reload_view()

    def reload_view(self) -> None:
        self._fill_models()
        self._refresh_gpu()

    def _load_form(self) -> None:
        try:
            from core.secrets import load_all

            data = load_all()
        except Exception:
            data = {}
            self.form_error.setText("The settings could not be read.")
        backend = str(data.get("runtime_backend") or "auto").strip().lower()
        if backend not in _BACKENDS:
            backend = "auto"
        index = self.backend_combo.findData(backend)
        if index >= 0:
            self.backend_combo.setCurrentIndex(index)
        self.server_edit.setText(str(data.get("runtime_server_path") or ""))
        self.extra_list.clear()
        raw = str(data.get("runtime_extra_dirs") or "")
        for part in raw.replace("\n", ";").split(";"):
            item = part.strip()
            if item:
                self.extra_list.addItem(item)

    def _extra_items(self) -> list[str]:
        items: list[str] = []
        for index in range(self.extra_list.count()):
            text = self.extra_list.item(index).text().strip().strip('"')
            if text and text not in items:
                items.append(text)
        return items

    def _browse_server(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self, "llama-server", self.server_edit.text().strip()
        )
        if path:
            self.server_edit.setText(path)

    def _add_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Extra GGUF folder")
        if not path:
            return
        if path not in self._extra_items():
            self.extra_list.addItem(path)

    def _remove_folder(self) -> None:
        row = self.extra_list.currentRow()
        if row >= 0:
            self.extra_list.takeItem(row)

    def _reject_server(self, text: str) -> str:
        raw = str(text or "").strip().strip('"')
        if not raw:
            return ""
        from core.runtime.config import validate_server_path
        from core.secrets import valid_runtime_server_path

        try:
            validate_server_path(raw)
        except ValueError as exc:
            return str(exc)
        if not valid_runtime_server_path(raw):
            return "The llama-server path was rejected."
        return ""

    def _reject_extra(self, items: list[str]) -> str:
        from core.runtime.config import validate_extra_dirs
        from core.secrets import runtime_extra_dirs_list

        if len(items) > 8:
            return "At most 8 extra folders."
        for item in items:
            path = Path(item)
            if not path.is_absolute() or any(part == ".." for part in path.parts):
                return "An extra folder must be an absolute path."
            if not path.is_dir():
                return "An extra folder was not found."
        cleaned = runtime_extra_dirs_list(";".join(items))
        checked = validate_extra_dirs(items)
        if len(cleaned) != len(items) or len(checked) != len(items):
            return "An extra folder was rejected."
        return ""

    def _save(self) -> None:
        server = self.server_edit.text().strip().strip('"')
        problem = self._reject_server(server)
        if problem:
            self.form_error.setText(_public_sentence(problem))
            return
        items = self._extra_items()
        problem = self._reject_extra(items)
        if problem:
            self.form_error.setText(_public_sentence(problem))
            return
        backend = str(self.backend_combo.currentData() or "")
        if backend not in _BACKENDS:
            self.form_error.setText("The backend was rejected.")
            return
        try:
            from core.secrets import load_all, save_all

            data = dict(load_all())
        except Exception:
            self.form_error.setText("The settings could not be read.")
            return
        data["runtime_backend"] = backend
        data["runtime_server_path"] = server
        data["runtime_extra_dirs"] = ";".join(items)
        try:
            save_all(data, allow_runtime_paths=True)
        except Exception:
            self.form_error.setText("The runtime settings could not be saved.")
            return
        self.form_error.setText("")
        self.status_label.setText("Saved.")
        owner = getattr(self, "settings_window", None)
        if owner is not None:
            try:
                from core.secrets import load_all

                owner.data = load_all()
            except Exception:
                pass
        self.reload_view()

    def _saved_alias(self) -> str:
        try:
            from core.runtime.config import public_value

            return public_value("llamacpp_model").strip().lower()
        except Exception:
            return ""

    def _preferred_row(self, entries) -> int:
        saved = self._saved_alias()
        if saved:
            for index, entry in enumerate(entries):
                if entry.source == "folder" and entry.alias.lower() == saved:
                    return index
        for index, entry in enumerate(entries):
            if entry.source == "folder":
                return index
        return 0 if entries else -1

    def _estimate_entry(self):
        entries = list(self._entries or [])
        if not entries:
            return None
        saved = self._saved_alias()
        if saved:
            for entry in entries:
                if entry.source == "folder" and entry.alias.lower() == saved:
                    return entry
        row = self.model_list.currentRow()
        if 0 <= row < len(entries):
            return entries[row]
        for entry in entries:
            if entry.source == "folder":
                return entry
        return entries[0]

    def _fill_models(self) -> None:
        try:
            from core.runtime.config import extra_dirs_from_settings
            from core.runtime.gguf import discover

            entries = list(discover(extra_dirs_from_settings(), include_ollama=True))
        except Exception:
            entries = []
            self.status_label.setText("The model list could not be read.")
        self._entries = entries
        self.model_list.blockSignals(True)
        self.model_list.clear()
        for entry in entries:
            beside = "yes" if entry.mmproj else "no"
            self.model_list.addItem(
                f"{entry.alias} — {int(entry.size)} bytes — mmproj beside it: {beside}"
            )
        row = self._preferred_row(entries)
        if row >= 0:
            self.model_list.setCurrentRow(row)
        elif not entries:
            self.model_hint.setText("No GGUF files found.")
        self.model_list.blockSignals(False)

    def _refresh_gpu(self) -> None:
        chat_text, checker_text = self._estimate_lines()
        self.gpu_line.setText(chat_text)
        self.checker_line.setText(checker_text)

    def _estimate_lines(self) -> tuple[str, str]:
        try:
            from core.runtime.checker_catalog import (
                MMPROJ_BYTES,
                WEIGHTS_BYTES,
                pinned_header,
            )
            from core.runtime.config import chat_ctx
            from core.runtime.lockguard import read_other_residents
            from core.runtime.residency import (
                CHECKER_CTX,
                CHECKER_KV,
                GpuBudget,
                footprint,
            )
            from core.runtime.swap import chat_footprint
        except Exception:
            return ("Chat estimate: unknown.", "Checker estimate: unknown.")
        try:
            budget = GpuBudget.from_env()
        except Exception:
            budget = None
        try:
            view = read_other_residents()
        except Exception:
            view = None
        entry = self._estimate_entry()
        chat_bytes = None
        if entry is not None:
            try:
                chat_bytes = chat_footprint(
                    entry.path,
                    entry.mmproj or "",
                    ctx=chat_ctx(),
                    kv="f16",
                    exe=None,
                )
            except Exception:
                chat_bytes = None
        if chat_bytes is None:
            chat_text = "Chat estimate: unknown."
        else:
            word = self._verdict(chat_bytes, budget, view)
            chat_text = f"Chat estimate: {int(chat_bytes)} bytes, {word}."
        try:
            checker_bytes = footprint(
                WEIGHTS_BYTES, MMPROJ_BYTES, CHECKER_CTX, CHECKER_KV, pinned_header()
            )
        except Exception:
            checker_bytes = None
        if not checker_bytes:
            checker_text = "Checker estimate: unknown."
        else:
            word = self._verdict(checker_bytes, budget, view)
            checker_text = f"Checker estimate: {int(checker_bytes)} bytes, {word}."
        return (chat_text, checker_text)

    def _verdict(self, needed, budget, view) -> str:
        if needed is None or budget is None or view is None or getattr(view, "unknown", True):
            return "unknown"
        try:
            ok = bool(budget.fits_view(int(needed), [], view))
        except Exception:
            return "unknown"
        return "fits" if ok else "does not fit"

    def _confirm_dialog(self, title: str, body: str) -> bool:
        answer = QMessageBox.question(
            self,
            title,
            body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _download_chat(self) -> None:
        from core.runtime.catalog import chat_model

        pin = chat_model()
        body = _pin_block(pin["repo"], _HF_REVISION, pin["filename"], pin["size"], pin["sha256"])
        if not self._confirm_dialog("Download chat model", body):
            self.status_label.setText("Download declined.")
            return

        def work(cancel, bridge):
            from core.runtime.catalog import chat_model as again
            from core.runtime.download import DownloadConfirmation, download_model

            fresh = again()
            confirm = DownloadConfirmation(
                repo=fresh["repo"],
                rev=_HF_REVISION,
                filename=fresh["filename"],
                size=int(fresh["size"]),
                sha256=fresh["sha256"],
                created_at=time.time(),
            )
            result = self._call(
                download_model,
                (confirm,),
                {"progress": _progress_for(bridge)},
                cancel,
            )
            return _result_sentence(result)

        self._start_worker(work)

    def _download_checker(self) -> None:
        from core.runtime import checker_catalog as catalog

        body = "\n".join((
            _pin_block(
                catalog.REPO, _HF_REVISION, catalog.WEIGHTS_NAME,
                catalog.WEIGHTS_BYTES, catalog.WEIGHTS_SHA256,
            ),
            _pin_block(
                catalog.REPO, _HF_REVISION, catalog.MMPROJ_NAME,
                catalog.MMPROJ_BYTES, catalog.MMPROJ_SHA256,
            ),
        ))
        if not self._confirm_dialog("Download checker", body):
            self.status_label.setText("Download declined.")
            return

        def work(cancel, bridge):
            from core.runtime import checker_catalog as fresh
            from core.runtime.download import DownloadConfirmation, download_model

            sentences = []
            pairs = (
                (fresh.WEIGHTS_NAME, fresh.WEIGHTS_BYTES, fresh.WEIGHTS_SHA256),
                (fresh.MMPROJ_NAME, fresh.MMPROJ_BYTES, fresh.MMPROJ_SHA256),
            )
            for name, size, digest in pairs:
                if cancel.is_set():
                    return "The download was cancelled."
                confirm = DownloadConfirmation(
                    repo=fresh.REPO,
                    rev=_HF_REVISION,
                    filename=name,
                    size=int(size),
                    sha256=digest,
                    created_at=time.time(),
                )
                result = self._call(
                    download_model,
                    (confirm,),
                    {"progress": _progress_for(bridge)},
                    cancel,
                )
                sentences.append(_result_sentence(result))
                if str(getattr(result, "outcome", "") or "") != "saved":
                    break
            return " ".join(sentences)

        self._start_worker(work)

    def _download_release(self) -> None:
        from core.runtime import llama_release as release

        asset, size, digest = _release_pin(self.backend_combo.currentData(), release)
        body = (
            f"Repo: {release.REPO}\n"
            f"Tag: {release.TAG}\n"
            f"File: {asset}\n"
            f"Size: {size}\n"
            f"sha256: {digest}"
        )
        if not self._confirm_dialog("Download llama-server", body):
            self.status_label.setText("Download declined.")
            return
        chosen = str(self.backend_combo.currentData() or "")

        def work(cancel, bridge):
            del bridge
            from core.runtime import llama_release as fresh

            name, pinned_size, pinned_digest = _release_pin(chosen, fresh)
            confirm = fresh.ReleaseConfirmation(
                repo=fresh.REPO,
                tag=fresh.TAG,
                asset=name,
                size=int(pinned_size),
                sha256=pinned_digest,
                created_at=time.time(),
            )
            result = self._call(
                fresh.download_release,
                (name, fresh.install_dir(name), confirm),
                {},
                cancel,
            )
            return _result_sentence(result)

        self._start_worker(work)

    def _call(self, fn, args, kwargs, cancel):
        extra = dict(kwargs)
        if "cancel" in inspect.signature(fn).parameters:
            extra["cancel"] = cancel
        return fn(*args, **extra)

    def _start_worker(self, work) -> None:
        if self._busy:
            self.status_label.setText("A download is already running.")
            return
        self._busy = True
        for button in self._download_buttons:
            button.setEnabled(False)
        self.save_btn.setEnabled(False)
        cancel = threading.Event()
        self._cancel_event = cancel
        self.cancel_btn.setEnabled(True)
        bridge = _JobBridge(self)
        self._bridge = bridge
        bridge.finished.connect(lambda text: self._finish_job(text))
        bridge.progressed.connect(lambda text: self._show_progress(text))

        def run() -> None:
            try:
                text = work(cancel, bridge)
            except Exception:
                text = "The download failed."
            bridge.finished.emit(str(text or "The download failed."))

        thread = threading.Thread(target=run, name="eche-runtime-download", daemon=True)
        self._thread = thread
        thread.start()

    def _show_progress(self, text: str) -> None:
        self.status_label.setText(_public_sentence(text))

    def _finish_job(self, text: str) -> None:
        self._busy = False
        for button in self._download_buttons:
            button.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(_public_sentence(text))
        self.reload_view()

    def _cancel(self) -> None:
        event = self._cancel_event
        if event is not None:
            event.set()
        self.status_label.setText("Cancel requested.")


def _pin_block(repo, revision, filename, size, digest) -> str:
    return (
        f"Repo: {repo}\n"
        f"Revision: {revision}\n"
        f"File: {filename}\n"
        f"Size: {size}\n"
        f"sha256: {digest}"
    )


def _release_pin(backend, release):
    if str(backend or "") == "hip":
        return (release.ROCM_ASSET, release.ROCM_SIZE, release.ROCM_SHA256)
    return (release.VULKAN_ASSET, release.VULKAN_SIZE, release.VULKAN_SHA256)


def _progress_for(bridge):
    def report(done, total, *_rest) -> None:
        try:
            bridge.progressed.emit(f"Downloaded {int(done)} of {int(total)} bytes.")
        except Exception:
            return

    return report


def _result_sentence(result) -> str:
    outcome = str(getattr(result, "outcome", "") or "").strip().lower()
    message = str(getattr(result, "message", "") or "").strip()
    if outcome == "saved":
        return "The download finished."
    if outcome == "cancelled":
        return "The download was cancelled."
    if outcome == "refused":
        return _public_sentence(message or "The download was refused.")
    return _public_sentence(message or "The download failed.")
