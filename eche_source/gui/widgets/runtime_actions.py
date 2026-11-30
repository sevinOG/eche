# Settings "Refresh" and "Additional model folders". Replaces the Runtime button for normal use.
# Nothing is fetched or started from __init__. Every download is confirmed first, as before.

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from gui.widgets.runtimewindow import (
    _pin_block,
    _public_sentence,
    _release_pin,
    _result_sentence,
)

_HF_REVISION = "main"
MAX_EXTRA_DIRS = 8


def find_server_text() -> tuple[str, bool]:
    """(sentence, found). Never raises. The path is a local file path, not a secret."""
    try:
        from core.runtime.config import find_server_exe

        exe = find_server_exe()
    except Exception as exc:
        text = " ".join(str(exc or "").split()) or "llama-server not found"
        return (_public_sentence(f"llama-server: {text}"), False)
    return (f"llama-server: {exe}", True)


def server_path_is_set() -> bool:
    try:
        from core.runtime.config import public_value

        return bool(public_value("runtime_server_path").strip())
    except Exception:
        return False


def checker_missing() -> bool:
    """Cheap check (present and the pinned size). The full sha256 check stays in the checker."""
    try:
        from core.runtime import checker_catalog as catalog

        folder = catalog.checker_dir()
        for name, size in ((catalog.WEIGHTS_NAME, catalog.WEIGHTS_BYTES), (catalog.MMPROJ_NAME, catalog.MMPROJ_BYTES)):
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != int(size):
                return True
    except Exception:
        return True
    return False


def reject_extra_dirs(items: list[str]) -> str:
    """'' when every folder is an absolute existing directory, at most 8. Same rules as save_all."""
    from core.runtime.config import validate_extra_dirs
    from core.secrets import runtime_extra_dirs_list

    if len(items) > MAX_EXTRA_DIRS:
        return f"At most {MAX_EXTRA_DIRS} extra folders."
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


class RuntimeActions(QObject):
    """Rescan llama-server and GGUF folders; offer the pinned installs when something is missing."""

    status = pyqtSignal(str)
    rescanned = pyqtSignal()
    _finished = pyqtSignal(str)

    def __init__(self, parent_widget):
        super().__init__(parent_widget)
        self.parent_widget = parent_widget
        self._busy = False
        self._finished.connect(self._done)

    @property
    def busy(self) -> bool:
        return self._busy

    def summary(self) -> str:
        server_text, _found = find_server_text()
        try:
            from core.providers.llamacpp import list_models

            count = len(list_models())
        except Exception:
            count = 0
        models = "1 local model" if count == 1 else f"{count} local models"
        return f"{server_text} · {models} found."

    def refresh(self) -> None:
        """Rescan, then offer confirmed downloads for a missing llama-server or image checker."""
        if self._busy:
            self.status.emit("A download is already running.")
            return
        self.rescanned.emit()
        _server_text, found = find_server_text()
        jobs = []
        if not found and not server_path_is_set():
            job = self._ask_release()
            if job is not None:
                jobs.append(job)
        if checker_missing():
            job = self._ask_checker()
            if job is not None:
                jobs.append(job)
        if not jobs:
            self.status.emit(self.summary())
            return
        self._start(jobs)

    def _confirm(self, title: str, body: str) -> bool:
        answer = QMessageBox.question(
            self.parent_widget,
            title,
            body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _ask_release(self):
        from core.runtime import llama_release as release

        if os.name != "nt":
            self.status.emit("llama-server was not found. Put a b* build folder in ~/llama.cpp.")
            return None
        asset, size, digest = _release_pin("vulkan", release)
        folder = release.install_dir(asset)
        body = (
            "llama-server was not found. Install the pinned build into Eche's folder?\n\n"
            f"Repo: {release.REPO}\nTag: {release.TAG}\nFile: {asset}\nSize: {size}\n"
            f"sha256: {digest}\nInstall to: {folder}"
        )
        if not self._confirm("Install llama-server", body):
            self.status.emit("llama-server install declined.")
            return None

        def work():
            from core.runtime import llama_release as fresh

            name, pinned_size, pinned_digest = _release_pin("vulkan", fresh)
            confirm = fresh.ReleaseConfirmation(
                repo=fresh.REPO,
                tag=fresh.TAG,
                asset=name,
                size=int(pinned_size),
                sha256=pinned_digest,
                created_at=time.time(),
            )
            return "llama-server: " + _result_sentence(
                fresh.download_release(name, fresh.install_dir(name), confirm)
            )

        return work

    def _ask_checker(self):
        from core.runtime import checker_catalog as catalog

        body = "The image checker model is missing. Download it?\n\n" + "\n\n".join((
            _pin_block(catalog.REPO, _HF_REVISION, catalog.WEIGHTS_NAME, catalog.WEIGHTS_BYTES, catalog.WEIGHTS_SHA256),
            _pin_block(catalog.REPO, _HF_REVISION, catalog.MMPROJ_NAME, catalog.MMPROJ_BYTES, catalog.MMPROJ_SHA256),
        ))
        if not self._confirm("Download image checker", body):
            self.status.emit("Image checker download declined.")
            return None

        def work():
            from core.runtime import checker_catalog as fresh
            from core.runtime.download import DownloadConfirmation, download_model

            sentences = []
            for name, size, digest in (
                (fresh.WEIGHTS_NAME, fresh.WEIGHTS_BYTES, fresh.WEIGHTS_SHA256),
                (fresh.MMPROJ_NAME, fresh.MMPROJ_BYTES, fresh.MMPROJ_SHA256),
            ):
                confirm = DownloadConfirmation(
                    repo=fresh.REPO,
                    rev=_HF_REVISION,
                    filename=name,
                    size=int(size),
                    sha256=digest,
                    created_at=time.time(),
                )
                result = download_model(confirm)
                sentences.append(_result_sentence(result))
                if str(getattr(result, "outcome", "") or "") != "saved":
                    break
            return "Image checker: " + " ".join(sentences)

        return work

    def _start(self, jobs) -> None:
        self._busy = True
        self.status.emit("Downloading…")

        def run() -> None:
            lines = []
            for job in jobs:
                try:
                    lines.append(str(job() or ""))
                except Exception:
                    lines.append("The download failed.")
            self._finished.emit(" ".join(line for line in lines if line))

        threading.Thread(target=run, name="eche-refresh-download", daemon=True).start()

    def _done(self, text: str) -> None:
        self._busy = False
        self.rescanned.emit()
        self.status.emit(_public_sentence(text) + " " + self.summary())


class ExtraFoldersDialog(QDialog):
    """Additional model folders (runtime_extra_dirs). Scanned for *.gguf only, never executed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Additional model folders")
        self.resize(560, 360)
        root = QVBoxLayout(self)
        hint = QLabel(
            "Eche already scans its own models folder and ~/models. Add other folders that hold GGUF files."
        )
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.folder_list = QListWidget()
        self.folder_list.setObjectName("runtime_extra_dirs")
        root.addWidget(self.folder_list, stretch=1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add folder")
        self.add_btn.clicked.connect(self._add)
        self.remove_btn = QPushButton("Remove folder")
        self.remove_btn.clicked.connect(self._remove)
        row.addWidget(self.add_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self._save)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(self.save_btn)
        row.addWidget(cancel)
        root.addLayout(row)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        root.addWidget(self.error_label)
        self._load()

    def _load(self) -> None:
        try:
            from core.runtime.config import public_value

            raw = public_value("runtime_extra_dirs")
        except Exception:
            raw = ""
        for item in [part.strip() for part in str(raw or "").split(";") if part.strip()]:
            self.folder_list.addItem(item)

    def items(self) -> list[str]:
        out = []
        for index in range(self.folder_list.count()):
            text = self.folder_list.item(index).text().strip().strip('"')
            if text:
                out.append(text)
        return out

    def _add(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Additional model folder")
        if path and path not in self.items():
            self.folder_list.addItem(path)

    def _remove(self) -> None:
        row = self.folder_list.currentRow()
        if row >= 0:
            self.folder_list.takeItem(row)

    def _save(self) -> None:
        items = self.items()
        problem = reject_extra_dirs(items)
        if problem:
            self.error_label.setText(problem)
            return
        try:
            from core.secrets import load_all, save_all

            data = dict(load_all())
            data["runtime_extra_dirs"] = ";".join(items)
            save_all(data, allow_runtime_paths=True)
        except Exception:
            self.error_label.setText("The folders could not be saved.")
            return
        self.accept()
