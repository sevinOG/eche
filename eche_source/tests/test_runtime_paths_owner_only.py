# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Only the owner GUI (Runtime window, Settings extra-folders dialog) may pass allow_runtime_paths=True."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("core", "cogs", "gui")


def test_only_the_runtime_window_passes_the_flag():
    hits = []
    for name in SCAN:
        base = ROOT / name
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                for keyword in node.keywords:
                    if keyword.arg != "allow_runtime_paths":
                        continue
                    value = keyword.value
                    if isinstance(value, ast.Constant) and value.value is True:
                        hits.append(path.relative_to(ROOT).as_posix())
    assert sorted(hits) == ["gui/widgets/runtime_actions.py", "gui/widgets/runtimewindow.py"]
