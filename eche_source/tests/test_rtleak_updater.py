"""LDS-26 updater: no rmdir of the live _internal, finite robocopy retries, anchored excludes.

Text checks on BUILD.bat and the generated handoff script. Nothing is run.
"""

from __future__ import annotations

import re
from pathlib import Path

from core import app_update

ROOT = Path(__file__).resolve().parents[1]


def _publish_block() -> str:
    text = (ROOT / "BUILD.bat").read_text(encoding="utf-8")
    start = text.index("[4/5] Publishing freeze")
    end = text.index("[5/5] Done.")
    return text[start:end]


def test_publish_robocopy_has_finite_retries_and_no_xd():
    block = _publish_block()
    lines = [line for line in block.splitlines() if line.strip().lower().startswith("robocopy")]
    assert len(lines) == 1
    line = lines[0]
    retries = re.search(r"/R:(\d+)", line)
    wait = re.search(r"/W:(\d+)", line)
    assert retries and int(retries.group(1)) <= 5
    assert wait and int(wait.group(1)) <= 5
    assert "/XD" not in line.upper()


def test_live_internal_is_renamed_not_deleted():
    block = _publish_block()
    live = '"%PORTABLE%\\_internal"'
    rmdirs = [i for i, line in enumerate(block.splitlines()) if "rmdir" in line and live in line]
    lines = block.splitlines()
    # The only rmdir of %PORTABLE%\_internal is inside the copy-failed rollback.
    for i in rmdirs:
        before = "\n".join(lines[max(0, i - 4):i])
        assert '"!PUBLISH_FAILED!"=="copy"' in before
    assert 'ren "%PORTABLE%\\_internal" "_internal.old"' in block
    # Locks are released (Eche's own llama-servers) before the rename.
    assert block.index("-m core.runtime.proc_guard") < block.index('ren "%PORTABLE%\\_internal" "_internal.old"')


def test_failed_publish_exits_nonzero_and_restores_old():
    text = (ROOT / "BUILD.bat").read_text(encoding="utf-8")
    assert 'if not exist "%PORTABLE%\\_internal" if exist "%PORTABLE%\\_internal.old" ren' in text
    assert "Portable publish failed" in text and "exit /b 1" in text
    assert "config\\summarizer_prompt.txt config\\admin_tools.md" in text


def test_handoff_robocopy_anchors_top_level_skips(tmp_path):
    stage = tmp_path / "stage"
    target = tmp_path / "target"
    stage.mkdir()
    target.mkdir()
    script = Path(app_update.write_handoff_script(pid=1, target=str(target), relaunch="x.exe", stage=str(stage)))
    text = script.read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.lower().startswith("robocopy"))
    assert "/R:3" in line and "/W:2" in line
    xd = line.split("/XD", 1)[1].split("/XF", 1)[0]
    stage_s = app_update._safe_path(str(stage)).rstrip("\\/")
    for name in ("logs", "memories", "context", "cookies", "dist", "build"):
        assert f'"{stage_s}\\{name}"' in xd
        # never as a bare name that would also match nested folders
        assert not re.search(rf"(^|\s){name}(\s|$)", xd)
    for name in (".venv", "__pycache__", ".git"):
        assert re.search(rf"(^|\s){re.escape(name)}(\s|$)", xd)
    assert "settings.json" in line and "secrets.dpapi.json" in line


def test_robocopy_skip_dirs_matches_skip_set():
    out = app_update.robocopy_skip_dirs("C:\\stage\\")
    for name in app_update._SKIP_DIRS:
        assert name in out
    assert '"C:\\stage\\logs"' in out
