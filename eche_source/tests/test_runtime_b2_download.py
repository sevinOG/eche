"""Confirmed Hugging Face downloads and the pinned llama.cpp release."""

from __future__ import annotations

import hashlib
import io
import stat
import threading
import zipfile
from pathlib import Path

import pytest

from core.runtime import download, llama_release
from core.runtime.download import DownloadConfirmation
from core.runtime.llama_release import ReleaseConfirmation

NOW = 1_000_000.0


class Response:
    def __init__(self, status, body=b"", headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.content = body

    def iter_content(self, chunk):
        yield self._body

    def close(self):
        return None


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, **kwargs):
        self.calls.append((url, dict(headers or {}), kwargs))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        return None


def _clock():
    return NOW


def _confirm(body: bytes, **overrides):
    fields = dict(
        repo="Qwen/Qwen3-8B-GGUF",
        rev="main",
        filename="Qwen3-8B-Q4_K_M.gguf",
        size=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
        created_at=NOW,
    )
    fields.update(overrides)
    return DownloadConfirmation(**fields)


@pytest.fixture
def user_root(tmp_path, monkeypatch):
    root = tmp_path / "user"
    root.mkdir()
    monkeypatch.setenv("ECHE_USER_ROOT", str(root))
    return root


def test_download_requires_confirmation_and_stays_off_the_loop(user_root):
    body = b"gguf-bytes"
    session = Session([Response(200, body)])
    refused = download.download_model(None, session=session, clock=_clock)
    assert refused.outcome == "refused"
    assert session.calls == []

    async def on_loop():
        again = download.download_model(_confirm(body), session=session, clock=_clock)
        assert again.outcome == "refused"
        hopped = await download.adownload_model(_confirm(body), session=session, clock=_clock)
        assert hopped.thread_id not in {0, threading.get_ident()}
        assert hopped.outcome == "saved"

    import asyncio

    asyncio.run(on_loop())
    saved = user_root / "models" / "gguf" / "Qwen3-8B-Q4_K_M.gguf"
    assert saved.read_bytes() == body


def test_download_416_and_bad_resume_restart_once(user_root):
    good = b"good-model-bytes"
    root = user_root / "models" / "gguf"
    root.mkdir(parents=True)
    part = root / "Qwen3-8B-Q4_K_M.gguf.part"
    part.write_bytes(b"partial")
    session = Session([Response(416), Response(200, good)])
    result = download.download_model(_confirm(good), session=session, clock=_clock)
    assert result.outcome == "saved"
    assert len(session.calls) == 2
    assert "Range" in session.calls[0][1]
    assert (root / "Qwen3-8B-Q4_K_M.gguf").read_bytes() == good

    other = root / "other.gguf"
    bad_part = root / "other.gguf.part"
    payload = b"bad!!"
    bad_part.write_bytes(payload)
    confirm = _confirm(b"good!", filename="other.gguf")
    assert len(payload) == confirm.size
    session = Session([Response(200, payload), Response(200, payload)])
    failed = download.download_model(confirm, session=session, clock=_clock)
    assert failed.outcome == "failed"
    assert not bad_part.is_file()
    assert not other.is_file()
    assert len(session.calls) == 2


def test_checksum_mismatch_leaves_no_file_and_complete_files_stay(user_root):
    root = user_root / "models" / "gguf"
    root.mkdir(parents=True)
    session = Session([Response(200, b"wrong"), Response(200, b"wrong")])
    result = download.download_model(_confirm(b"right"), session=session, clock=_clock)
    assert result.outcome == "failed"
    assert list(root.glob("*")) == []

    final = root / "Qwen3-8B-Q4_K_M.gguf"
    final.write_bytes(b"already")
    session = Session([Response(200, b"already")])
    kept = download.download_model(_confirm(b"already"), session=session, clock=_clock)
    assert kept.outcome == "saved"
    assert kept.message == "already saved"
    assert session.calls == []
    assert final.read_bytes() == b"already"

    session = Session([Response(200, b"nope")])
    blocked = download.download_model(_confirm(b"other"), session=session, clock=_clock)
    assert blocked.outcome == "refused"
    assert final.read_bytes() == b"already"
    assert session.calls == []


def test_non_hf_host_redirect_cancel_and_gate(user_root):
    body = b"model"
    evil = Session([Response(302, headers={"Location": "https://evil.example/x"})])
    refused = download.download_model(_confirm(body), session=evil, clock=_clock)
    assert refused.outcome == "refused"
    assert len(evil.calls) == 1

    cdn = Session([
        Response(302, headers={"Location": "https://cdn-lfs.huggingface.co/x"}),
        Response(200, body),
    ])
    saved = download.download_model(_confirm(body), session=cdn, clock=_clock)
    assert saved.outcome == "saved"
    assert len(cdn.calls) == 2

    unofficial = Session([Response(200, body)])
    blocked = download.download_model(_confirm(body, repo="evil/hidden"), session=unofficial, clock=_clock)
    assert blocked.outcome == "refused"
    assert unofficial.calls == []

    cancel = threading.Event()

    class CancelBody(Response):
        def iter_content(self, chunk):
            cancel.set()
            yield body

    session = Session([CancelBody(200, body)])
    stopped = download.download_model(_confirm(body, filename="stop.gguf"), session=session, clock=_clock, cancel=cancel)
    assert stopped.outcome == "cancelled"

    gated = Session([Response(401)])
    assert download.download_model(_confirm(body, filename="gate.gguf"), session=gated, clock=_clock).outcome == "gated"


def _release_confirm(**overrides):
    fields = dict(
        repo=llama_release.REPO,
        tag=llama_release.TAG,
        asset=llama_release.VULKAN_ASSET,
        size=llama_release.VULKAN_SIZE,
        sha256=llama_release.VULKAN_SHA256,
        created_at=NOW,
    )
    fields.update(overrides)
    return ReleaseConfirmation(**fields)


def test_release_refuses_without_a_fresh_matching_confirmation(user_root):
    session = Session([Response(200, b"zip")])
    assert llama_release.download_release(llama_release.VULKAN_ASSET, None, None, session=session, clock=_clock).outcome == "refused"
    stale = _release_confirm(created_at=NOW - 601)
    assert llama_release.download_release(llama_release.VULKAN_ASSET, None, stale, session=session, clock=_clock).outcome == "refused"
    mismatch = _release_confirm(tag="b1")
    assert llama_release.download_release(llama_release.VULKAN_ASSET, None, mismatch, session=session, clock=_clock).outcome == "refused"
    assert session.calls == []
    bad = Session([Response(200, b"not-the-zip")])
    failed = llama_release.download_release(llama_release.VULKAN_ASSET, None, _release_confirm(), session=bad, clock=_clock)
    assert failed.outcome == "failed"
    assert not any(path.suffix == ".part" for path in (user_root / "llama.cpp").rglob("*"))


def test_release_rejects_zip_slip_and_a_bad_hash(user_root, monkeypatch):
    folder = llama_release.install_dir(llama_release.VULKAN_ASSET)

    def pack(names):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name in names:
                info = zipfile.ZipInfo(name)
                if name == "link":
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, b"payload")
        return buf.getvalue()

    slips = ["../eche-slip.txt", "/tmp/eche-slip.txt", "C:/Windows/eche-slip.txt", "link"]
    for name in slips:
        blob = pack(["llama-server.exe", name] if name != "link" else ["link"])
        digest = hashlib.sha256(blob).hexdigest()
        monkeypatch.setitem(
            llama_release._ASSETS,
            llama_release.VULKAN_ASSET,
            ("vulkan", len(blob), digest),
        )
        session = Session([Response(200, blob)])
        result = llama_release.download_release(
            llama_release.VULKAN_ASSET,
            None,
            _release_confirm(size=len(blob), sha256=digest),
            session=session,
            clock=_clock,
        )
        assert result.outcome == "refused", name
        assert result.message == "zip slip rejected"
        assert not (user_root / "llama.cpp" / "eche-slip.txt").exists()
        assert not (folder / "llama-server.exe").exists()

    good = pack(["llama-server.exe"])
    digest = hashlib.sha256(good).hexdigest()
    monkeypatch.setitem(llama_release._ASSETS, llama_release.VULKAN_ASSET, ("vulkan", len(good), digest))
    session = Session([Response(200, good)])
    saved = llama_release.download_release(
        llama_release.VULKAN_ASSET,
        None,
        _release_confirm(size=len(good), sha256=digest),
        session=session,
        clock=_clock,
    )
    assert saved.outcome == "saved"
    assert (folder / "llama-server.exe").is_file()
    again = Session([Response(200, good)])
    repeat = llama_release.download_release(
        llama_release.VULKAN_ASSET,
        None,
        _release_confirm(size=len(good), sha256=digest),
        session=again,
        clock=_clock,
    )
    assert repeat.outcome == "refused"
    assert again.calls == []


def test_release_redirect_is_refused(user_root):
    session = Session([Response(302, headers={"Location": "https://evil.example/asset"})])
    result = llama_release.download_release(
        llama_release.VULKAN_ASSET, None, _release_confirm(), session=session, clock=_clock,
    )
    assert result.outcome == "refused"
    assert "redirect" in result.message
    assert session.calls[0][2]["allow_redirects"] is False


def _zip_bytes(names, payloads=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for index, name in enumerate(names):
            info = zipfile.ZipInfo(name)
            if name == "link":
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            payload = b"payload" if payloads is None else payloads[index]
            archive.writestr(info, payload)
    return buf.getvalue()


def test_hf_cdn_redirects_are_followed_and_other_hosts_are_refused(user_root):
    body = b"model-bytes"
    for index, host in enumerate(("us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co")):
        session = Session([
            Response(302, headers={"Location": f"https://{host}/blob"}),
            Response(200, body),
        ])
        saved = download.download_model(
            _confirm(body, filename=f"cdn-{index}.gguf"),
            session=session,
            clock=_clock,
        )
        assert saved.outcome == "saved", host
        assert session.calls[1][0] == f"https://{host}/blob"
        assert session.calls[0][2]["allow_redirects"] is False

    session = Session([
        Response(302, headers={"Location": "https://us.aws.cdn.hf.co/ranged"}),
        Response(206, b"rest"),
    ])
    opened = download._open(
        session,
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/file.gguf",
        {"Range": "bytes=4-", "Authorization": "Bearer secret-token"},
    )
    assert opened.status_code == 206
    for call in session.calls:
        assert call[1].get("Range") == "bytes=4-"
        assert "Authorization" not in call[1]
        assert "Bearer" not in str(call[1])
        assert call[2]["allow_redirects"] is False

    for location in (
        "https://evil.example/x",
        "https://huggingface.co.evil.example/x",
        "https://hf.co.evil.example/x",
        "http://huggingface.co/x",
        "http://us.aws.cdn.hf.co/x",
    ):
        session = Session([
            Response(302, headers={"Location": location}),
            Response(200, body),
        ])
        refused = download.download_model(
            _confirm(body, filename="bad.gguf"),
            session=session,
            clock=_clock,
        )
        assert refused.outcome == "refused", location
        assert len(session.calls) == 1

    hops = [Response(302, headers={"Location": f"https://us.aws.cdn.hf.co/h{i}"}) for i in range(4)]
    session = Session(hops + [Response(200, body)])
    fourth = download.download_model(_confirm(body, filename="fourth.gguf"), session=session, clock=_clock)
    assert fourth.outcome == "refused"
    assert len(session.calls) == 4

    three = [Response(302, headers={"Location": f"https://cas-bridge.xethub.hf.co/ok{i}"}) for i in range(3)]
    session = Session(three + [Response(200, body)])
    followed = download.download_model(_confirm(body, filename="three.gguf"), session=session, clock=_clock)
    assert followed.outcome == "saved"
    assert len(session.calls) == 4


def test_release_cdn_redirect_atomic_extract_and_caps(user_root, monkeypatch):
    assert llama_release._EXTRACT_CAP_BYTES == 4 * 1024 * 1024 * 1024
    assert llama_release._EXTRACT_CAP_ENTRIES == 20_000
    folder = llama_release.install_dir(llama_release.VULKAN_ASSET)
    good = _zip_bytes(["llama-server.exe"])
    digest = hashlib.sha256(good).hexdigest()
    monkeypatch.setitem(llama_release._ASSETS, llama_release.VULKAN_ASSET, ("vulkan", len(good), digest))
    confirm = _release_confirm(size=len(good), sha256=digest)

    for location in (
        "https://evil.example/asset",
        "http://release-assets.githubusercontent.com/asset",
        "https://github.com.evil.example/asset",
    ):
        session = Session([Response(302, headers={"Location": location}), Response(200, good)])
        refused = llama_release.download_release(
            llama_release.VULKAN_ASSET, None, confirm, session=session, clock=_clock,
        )
        assert refused.outcome == "refused", location
        assert len(session.calls) == 1
        assert not folder.exists()

    hops = [
        Response(302, headers={"Location": f"https://release-assets.githubusercontent.com/h{i}"})
        for i in range(4)
    ]
    session = Session(hops)
    fourth = llama_release.download_release(
        llama_release.VULKAN_ASSET, None, confirm, session=session, clock=_clock,
    )
    assert fourth.outcome == "refused"
    assert len(session.calls) == 4

    session = Session([Response(200, b"not-the-zip")])
    failed = llama_release.download_release(
        llama_release.VULKAN_ASSET, None, confirm, session=session, clock=_clock,
    )
    assert failed.outcome == "failed"
    assert not folder.exists()
    assert not any(path.name.endswith(".part") for path in (user_root / "llama.cpp").rglob("*"))

    session = Session([
        Response(302, headers={"Location": "https://release-assets.githubusercontent.com/asset"}),
        Response(200, good),
    ])
    saved = llama_release.download_release(
        llama_release.VULKAN_ASSET, None, confirm, session=session, clock=_clock,
    )
    assert saved.outcome == "saved"
    assert (folder / "llama-server.exe").is_file()
    assert session.calls[0][1] == {"User-Agent": "Eche"}
    assert session.calls[1][1] == {"User-Agent": "Eche"}
    assert session.calls[0][2]["allow_redirects"] is False

    exe = folder / "llama-server.exe"
    exe.write_bytes(b"leave-me")
    again = Session([Response(200, good)])
    repeat = llama_release.download_release(
        llama_release.VULKAN_ASSET, None, confirm, session=again, clock=_clock,
    )
    assert repeat.outcome == "refused"
    assert exe.read_bytes() == b"leave-me"
    assert again.calls == []

    import shutil
    shutil.rmtree(folder)
    real_write = llama_release._write_member

    def boom(archive, info, root):
        if str(info.filename).endswith("second.txt"):
            raise OSError("disk full")
        return real_write(archive, info, root)

    monkeypatch.setattr(llama_release, "_write_member", boom)
    broken = _zip_bytes(["llama-server.exe", "second.txt"])
    broken_digest = hashlib.sha256(broken).hexdigest()
    monkeypatch.setitem(
        llama_release._ASSETS,
        llama_release.VULKAN_ASSET,
        ("vulkan", len(broken), broken_digest),
    )
    session = Session([Response(200, broken)])
    mid = llama_release.download_release(
        llama_release.VULKAN_ASSET,
        None,
        _release_confirm(size=len(broken), sha256=broken_digest),
        session=session,
        clock=_clock,
    )
    assert mid.outcome == "failed"
    assert not folder.exists()
    assert llama_release._complete(folder) is False
    root = user_root / "llama.cpp"
    assert not any(".extract-" in path.name or path.name.endswith(".part") for path in root.rglob("*"))

    monkeypatch.setattr(llama_release, "_write_member", real_write)
    monkeypatch.setattr(llama_release, "_EXTRACT_CAP_BYTES", 4)
    tiny = _zip_bytes(["llama-server.exe"], [b"0123456789"])
    tiny_digest = hashlib.sha256(tiny).hexdigest()
    monkeypatch.setitem(llama_release._ASSETS, llama_release.VULKAN_ASSET, ("vulkan", len(tiny), tiny_digest))
    session = Session([Response(200, tiny)])
    bomb = llama_release.download_release(
        llama_release.VULKAN_ASSET,
        None,
        _release_confirm(size=len(tiny), sha256=tiny_digest),
        session=session,
        clock=_clock,
    )
    assert bomb.outcome == "refused"
    assert not folder.exists()
    assert not any(".extract-" in path.name or path.name.endswith(".part") for path in root.rglob("*"))

    monkeypatch.setattr(llama_release, "_EXTRACT_CAP_BYTES", 4 * 1024 * 1024 * 1024)
    monkeypatch.setattr(llama_release, "_EXTRACT_CAP_ENTRIES", 1)
    wide = _zip_bytes(["llama-server.exe", "extra.txt"])
    wide_digest = hashlib.sha256(wide).hexdigest()
    monkeypatch.setitem(llama_release._ASSETS, llama_release.VULKAN_ASSET, ("vulkan", len(wide), wide_digest))
    session = Session([Response(200, wide)])
    too_many = llama_release.download_release(
        llama_release.VULKAN_ASSET,
        None,
        _release_confirm(size=len(wide), sha256=wide_digest),
        session=session,
        clock=_clock,
    )
    assert too_many.outcome == "refused"
    assert not folder.exists()
