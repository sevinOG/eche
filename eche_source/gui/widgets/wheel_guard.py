"""Stop the mouse wheel from changing a spin box, combo box, or slider it merely passes over.

Installed once on the QApplication. A value widget only reacts to the wheel after it has focus
(click or Tab into it). Otherwise the wheel goes to the scroll area around it, so scrolling a
Settings page never edits a field. Log panes, chat views, and scroll bars are not touched.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QSlider,
)

_GUARDED = (QAbstractSpinBox, QComboBox, QSlider)


def _guarded(obj) -> bool:
    return isinstance(obj, _GUARDED)


class WheelGuard(QObject):
    """Application event filter. See the module docstring."""

    def eventFilter(self, obj, event):  # noqa: N802 (Qt name)
        kind = event.type()
        if kind == QEvent.Type.Polish and _guarded(obj):
            # WheelFocus would hand focus to the widget on the first wheel tick.
            if obj.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                obj.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            return False
        if kind != QEvent.Type.Wheel or not _guarded(obj):
            return False
        if obj.hasFocus():
            return False
        area = _scroll_area_of(obj)
        if area is not None:
            QApplication.sendEvent(area.viewport(), event)
        else:
            event.ignore()
        return True


def _scroll_area_of(widget):
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea) and not _guarded(parent):
            return parent
        parent = parent.parentWidget()
    return None


def install(app) -> WheelGuard:
    """Install the guard on ``app`` once. Returns it so the caller can keep a reference."""
    existing = getattr(app, "_eche_wheel_guard", None)
    if existing is not None:
        return existing
    guard = WheelGuard(app)
    app.installEventFilter(guard)
    app._eche_wheel_guard = guard
    return guard
