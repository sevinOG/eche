"""Voice catalog (owner: Rivet).

Matches Waerhouse's Kokoro dialog/voice catalog: preset Kokoro-82M voices,
default ``af_heart``. No Waerhouse imports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ENGINE = "kokoro"
DEFAULT_VOICE = "af_heart"

# Same ids Waerhouse voice_pipeline.FEMALE_VOICES / MALE_VOICES expose.
FEMALE_VOICES = (
    "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova",
    "af_jessica", "af_kore", "af_river", "af_alloy", "af_aoede",
    "bf_emma", "bf_isabella", "bf_alice", "bf_lily",
)
MALE_VOICES = (
    "am_adam", "am_michael", "am_eric", "am_liam", "am_onyx", "am_puck",
    "am_echo", "am_fenrir", "bm_george", "bm_lewis", "bm_daniel", "bm_fable",
)
ALL_VOICE_IDS = FEMALE_VOICES + MALE_VOICES


@dataclass
class Voice:
    id: str
    name: str
    engine: str
    description: str


def voice_label(name: str) -> str:
    """'af_heart' -> 'Heart (female, American)'."""
    prefix, _, rest = str(name).partition("_")
    accent = {"a": "American", "b": "British"}.get(prefix[:1], "")
    sex = {"f": "female", "m": "male"}.get(prefix[1:2], "")
    if rest:
        bits = ", ".join(x for x in (sex, accent) if x)
        return f"{rest.capitalize()} ({bits})" if bits else rest.capitalize()
    return str(name)


def _describe(voice_id: str) -> str:
    prefix, _, rest = voice_id.partition("_")
    accent = {"a": "American", "b": "British"}.get(prefix[:1], "")
    sex = {"f": "female", "m": "male"}.get(prefix[1:2], "")
    who = " ".join(x for x in (accent, sex) if x) or "preset"
    return f"Kokoro {who} voice {rest or voice_id}"


def list_voices() -> list[Voice]:
    return [
        Voice(id=vid, name=voice_label(vid), engine=ENGINE, description=_describe(vid))
        for vid in ALL_VOICE_IDS
    ]


def default_voice_id() -> str:
    return DEFAULT_VOICE


def resolve_voice_id(voice_id: str | None, available: list[str] | None = None) -> str:
    """A catalog id, else the default. Accepts 'af_heart', 'Heart', 'heart (female)'."""
    catalog = list(available) if available else list(ALL_VOICE_IDS)
    if not catalog:
        return DEFAULT_VOICE
    text = re.sub(r"[^a-z_]", "", str(voice_id or "").lower().split("(")[0].strip().replace(" ", "_"))
    if text in catalog:
        return text
    for item in catalog:
        if item.split("_", 1)[-1] == text:
            return item
    if DEFAULT_VOICE in catalog:
        return DEFAULT_VOICE
    return catalog[0]
