# Third-party notices

Eche itself is MIT licensed (see [LICENSE](LICENSE)). It depends on the
third-party software below. This file covers the Qt GUI toolkit; the other
Python packages Eche uses are pinned, with hashes, in
`eche_source/requirements.txt`, and each keeps its own license.

## PySide6 / Qt for Python and Qt 6 (LGPL-3.0)

- **Packages:** `PySide6-Essentials` and `shiboken6` (Qt for Python), which
  bundle the Qt 6 libraries. Eche uses only the QtCore, QtGui and QtWidgets
  modules.
- **Copyright:** The Qt Company Ltd. and other contributors.
- **License:** GNU Lesser General Public License, version 3 (LGPL-3.0).
  Full text: <https://www.gnu.org/licenses/lgpl-3.0.html>. The Qt libraries
  are also available under other licenses from The Qt Company.
- **Project:** <https://doc.qt.io/qtforpython-6/> and <https://www.qt.io/>.
- **Source for the exact versions Eche ships:** the PySide6 source is at
  <https://code.qt.io/cgit/pyside/pyside-setup.git/> and the Qt source at
  <https://download.qt.io/official_releases/qt/>. Pinned versions are in
  `eche_source/requirements.txt`.

Eche does not modify PySide6 or Qt. Eche's own code is not a derivative of
them; it only imports them as a library.

### Replacing the Qt libraries in a built copy

The Eche and Eche-Installer builds are PyInstaller *onedir* folders: the Qt
libraries and PySide6 modules sit as separate, unmodified files next to the
program (in `_internal/PySide6/`, `_internal/shiboken6/`). To use a different
build of Qt or PySide6 you can replace those files, or rebuild Eche from the
source in this repository with your own copy of `PySide6-Essentials`
(`eche_source\SETUP_AND_BUILD.bat`). This is the relinking freedom LGPL-3.0
requires.

## History

Earlier Eche releases used PyQt6 (GPL-3.0 / commercial), which is not
compatible with distributing Eche under the MIT license. Eche now uses
PySide6 instead, and PyQt6 is excluded from the builds.
