# core/model_capabilities.py
# Modality detection for the active chat model (image, native video, native audio).
#
# Used by watch_video so a model that accepts native video or audio receives
# only the modalities it actually lacks, while image-only and text-only models
# keep the existing frame-sampling + Whisper transcript path.

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCapabilities:
    backend: str = ""
    model: str = ""
    image: bool = False
    video: bool = False
    audio: bool = False
    source: str = "default"

    def summary(self) -> str:
        parts: list[str] = []
        if self.video:
            parts.append("video")
        if self.audio:
            parts.append("audio")
        if self.image:
            parts.append("image")
        return "+".join(parts) if parts else "text-only"

    def needs_for_video(self) -> tuple[bool, bool]:
        """(needs_frames, needs_transcript) for a video clip with audio."""
        return (not self.video, not self.audio)


# --- Pattern tables (case-insensitive against normalized model id) -----------

_VIDEO_AUDIO_RE = re.compile(
    r"(?:^|[/:_\-])(?:"
    r"gemini[_\-.]?(?:1\.5|2(?:\.\d+)?|3(?:\.\d+)?)"
    r"|qwen(?:2\.5|3(?:\.\d+)?)?[_\-.]?omni"
    r")(?:$|[/:._\-])",
    re.I,
)

_VIDEO_ONLY_RE = re.compile(
    r"(?:^|[/:_\-])(?:"
    r"qwen(?:2(?:\.5)?|3(?:\.\d+)?)?[_\-.]?vl"
    r"|internvl(?:\d+(?:\.\d+)?)?"
    r")(?:$|[/:._\-])",
    re.I,
)

_AUDIO_ONLY_RE = re.compile(
    r"(?:^|[/:_\-])(?:"
    r"gpt[_\-.]?4o[_\-.]?(?:mini[_\-.]?)?audio"
    r"|voxtral"
    r")(?:$|[/:._\-])",
    re.I,
)

_IMAGE_ONLY_RE = re.compile(
    r"(?:^|[/:_\-])(?:"
    r"grok[_\-.]?(?:4(?:\.\d+)?|2[_\-.]?vision|vision)"
    r"|gpt[_\-.]?(?:4o|4\.1|5|4[_\-.]?vision)"
    r"|o[134](?:[_\-.]?mini|[_\-.]?pro)?"
    r"|claude[_\-.]?(?:3|4|sonnet[_\-.]?4|opus[_\-.]?4|haiku[_\-.]?4)"
    r"|llama[_\-.]?4"
    r"|maverick|scout"
    r"|llama[_\-.]?3\.2[^/]*vision"
    r"|gemma[_\-.]?[34]"
    r"|pixtral|llava|minicpm[_\-.]?v"
    r")(?:$|[/:._\-])",
    re.I,
)


def capabilities_for_model(backend: str, model: str) -> ModelCapabilities:
    """Pure registry/pattern capability lookup for a (backend, model) pair.

    Local backends (llamacpp, ollama) cannot take OpenAI-style native video_url
    blobs, so video is always False for them here; callers enrich local image
    and audio flags from mmproj / /props / /api/show.
    """
    b = (backend or "").strip().lower()
    if b == "groq":
        b = "cloud"
    m = (model or "").strip()
    if not m:
        return ModelCapabilities(backend=b, model=m, source="default")

    is_local = b in ("llamacpp", "ollama")

    if _VIDEO_AUDIO_RE.search(m):
        if is_local:
            return ModelCapabilities(
                backend=b, model=m, image=True, video=False, audio=False, source="name-local"
            )
        return ModelCapabilities(
            backend=b, model=m, image=True, video=True, audio=True, source="registry"
        )

    if _VIDEO_ONLY_RE.search(m):
        if is_local:
            return ModelCapabilities(
                backend=b, model=m, image=True, video=False, audio=False, source="name-local"
            )
        return ModelCapabilities(
            backend=b, model=m, image=True, video=True, audio=False, source="registry"
        )

    if _AUDIO_ONLY_RE.search(m):
        if is_local:
            return ModelCapabilities(
                backend=b, model=m, image=False, video=False, audio=False, source="name-local"
            )
        return ModelCapabilities(
            backend=b, model=m, image=True, video=False, audio=True, source="registry"
        )

    if _IMAGE_ONLY_RE.search(m):
        return ModelCapabilities(
            backend=b, model=m, image=True, video=False, audio=False, source="registry"
        )

    return ModelCapabilities(backend=b, model=m, image=False, video=False, audio=False, source="default")


def _llamacpp_props_modalities() -> tuple[bool, bool] | None:
    """Read modalities.{vision,audio} from host llama-server /props when ECHE_RUNTIME_URL is set."""
    try:
        from core.providers import llamacpp as lp

        host_url = lp.host_chat_url()
        if not host_url:
            return None
        props_url = lp._props_url(host_url)
        headers = {}
        key = (os.environ.get("ECHE_RUNTIME_KEY") or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        session = lp._open_session()
        try:
            resp = session.get(props_url, headers=headers, timeout=2.0)
            if getattr(resp, "status_code", 0) != 200:
                return None
            data = resp.json()
        finally:
            session.close()
        modalities = (data or {}).get("modalities") if isinstance(data, dict) else None
        if isinstance(modalities, dict):
            return bool(modalities.get("vision")), bool(modalities.get("audio"))
    except Exception:
        return None
    return None


def _llamacpp_has_mmproj(model: str) -> bool | None:
    """Check discovered GGUF entries for a matching model's mmproj file. None if not found."""
    want = (model or "").strip().lower()
    if not want:
        return None
    try:
        from core.runtime import gguf

        entries = gguf.discover()
    except Exception:
        return None
    for entry in entries or []:
        name = str(getattr(entry, "name", "") or "").strip().lower()
        stem = os.path.splitext(os.path.basename(str(getattr(entry, "path", "") or "")))[0].lower()
        if want in (name, stem) or (name and want == name.removesuffix(".gguf")):
            return bool(getattr(entry, "mmproj", ""))
    return None


def _ollama_show_capabilities(model: str) -> list[str] | None:
    """Query Ollama /api/show for model capabilities, if reachable."""
    if not model:
        return None
    try:
        from core import client as C
        import requests

        url = C._api_url()
        base = url.split("/v1/", 1)[0].split("/api/", 1)[0].rstrip("/")
        if not base:
            return None
        session = requests.Session()
        session.trust_env = False
        try:
            resp = session.post(f"{base}/api/show", json={"name": model}, timeout=2.0)
            if getattr(resp, "status_code", 0) != 200:
                return None
            data = resp.json()
        finally:
            session.close()
        caps = (data or {}).get("capabilities") if isinstance(data, dict) else None
        if isinstance(caps, list):
            return [str(c).strip().lower() for c in caps]
    except Exception:
        return None
    return None


def detect_chat_capabilities(
    backend: str | None = None,
    model: str | None = None,
) -> ModelCapabilities:
    """Detect native image/video/audio capabilities of the active chat model."""
    if backend is None or model is None:
        try:
            from core import client as C

            if backend is None:
                backend = C._provider_backend()
            if model is None:
                model = C._model()
        except Exception:
            backend = backend or ""
            model = model or ""

    b = (backend or "").strip().lower()
    if b == "groq":
        b = "cloud"
    m = (model or "").strip()

    if b == "llamacpp":
        props = _llamacpp_props_modalities()
        if props is not None:
            vision, audio = props
            return ModelCapabilities(
                backend=b, model=m, image=vision, video=False, audio=audio, source="llamacpp-props"
            )
        has_mmproj = _llamacpp_has_mmproj(m)
        if has_mmproj is not None:
            return ModelCapabilities(
                backend=b, model=m, image=has_mmproj, video=False, audio=False, source="llamacpp-mmproj"
            )
        return capabilities_for_model(b, m)

    if b == "ollama":
        show_caps = _ollama_show_capabilities(m)
        if show_caps is not None:
            return ModelCapabilities(
                backend=b,
                model=m,
                image=("vision" in show_caps),
                video=False,
                audio=("audio" in show_caps),
                source="ollama-show",
            )
        return capabilities_for_model(b, m)

    return capabilities_for_model(b, m)
