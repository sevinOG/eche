# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Version 2.2.0 and the documented hosts agree with the code."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def _hosts(*texts: str) -> set[str]:
    found: set[str] = set()
    for text in texts:
        for host in re.findall(r"https://([A-Za-z0-9.-]+)", text):
            found.add(host.lower().strip("."))
        for host in re.findall(r"""["'](\.?[a-z0-9-]+(?:\.[a-z0-9-]+)+)["']""", text):
            host = host.lower().strip(".")
            if host.endswith((".gguf", ".zip", ".exe", ".py", ".json", ".txt", ".md")):
                continue
            tld = host.rsplit(".", 1)[-1]
            if tld.isalpha() and len(tld) >= 2:
                found.add(host)
    return found


def test_version_strings_agree():
    version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    assert version == "2.2.0"
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "2.2.0" in readme
    theme = (ROOT / "gui" / "theme.py").read_text(encoding="utf-8")
    assert 'APP_VERSION = "2.2.0"' in theme


def test_docs_name_the_range_and_the_code_hosts():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    privacy = (REPO / "PRIVACY.md").read_text(encoding="utf-8")
    for doc in (readme, privacy):
        assert "chat_ctx" in doc
        assert "2048" in doc
        assert "8192" in doc
    registry = (ROOT / "core" / "providers" / "registry.py").read_text(encoding="utf-8")
    download = (ROOT / "core" / "runtime" / "download.py").read_text(encoding="utf-8")
    release = (ROOT / "core" / "runtime" / "llama_release.py").read_text(encoding="utf-8")
    hosts = _hosts(registry, download, release)
    assert hosts
    for host in sorted(hosts):
        assert host in readme, host
        assert host in privacy, host
    from core.runtime.server import _HOST

    assert _HOST in readme
    assert _HOST in privacy
