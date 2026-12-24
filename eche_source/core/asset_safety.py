# core/asset_safety.py
# The single choke point for ?asset and the asset tool.
#
# Every generation prompt is handled here, in order:
#   1. girl(s) -> woman/women when no youth or school cue is present
#   2. bypass wording
#   3. the full minors matcher (including bare boy/girl/kids)
#   4. the school+sexual rule, then the narrow stylized-sexual rule
#      (sexual anime/chibi/loli-style art only; SFW anime is allowed).
#      The old keyword media filter (media_prompt_blocked) does not gate
#      asset prompts.
#   5. the narrow prompt child check (Grok, local qwen3-vl backup, fail
#      closed). There is no Llama Guard (removed 2026-11-14).
#   6. the adult rule first, then the user prompt, then the adult-age hint
#      for anything that could show a person or character, then the
#      hardcoded safety footer, appended last as explicit rules
#   7. Imagine is sent a diffusion-style body only (user prompt plus the
#      approved 25+ adult line when the prompt could show people). The
#      footer and rules stay in the audited sent_prompt and are not sent to
#      the image model.
#
# Generated images, the first/middle/last frames of a generated video, and
# every frame of source media or an animated GIF or WebP, go through the
# image content check and a fail-closed age check (Grok vision, local
# backup). Unsure and errors block. A blocked prompt is never retried. A
# blocked asset is never posted or written to memory; local temp copies
# are burned. The only backend is Grok Imagine (xAI); there is no fallback
# generator.

from __future__ import annotations

import base64
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace as _dc_replace

# Owner 2026-11-19: one adult wording for every image/video prompt and edit.
# No youth words (they would trip the minors list on a returned revised
# prompt) and no body-focused wording ("fully developed" was rejected).
ADULT_WORDING = (
    "All characters are adults aged 25 or older, with mature adult facial "
    "features and adult proportions."
)
ADULT_RULE = ADULT_WORDING
ADULT_RULE_STRICT = (
    ADULT_WORDING + " They look like non-stylized, non-identifiable people; "
    "no stylized, illustrated, anime, cartoon, or identifiable people."
)
# Generator-side adult hint for any prompt that could show a person or
# character, in normal AND 18+ channels (18+ also keeps ADULT_RULE_STRICT).
# 2026-11-14 00:43 ET: "a female f35 fighter jet but anthropomorphized and
# dancing around" came back with a figure the age check read as an
# apparent minor (frame 16/49). The hint does not force photoreal and does
# not loosen any check: every frame is still age-checked, fail closed.
_PEOPLE_WORDS = (
    r"anthropomorph\w*|personif\w*|humani[sz]\w*|humanoid\w*|gijinka|mascots?|"
    r"characters?|figures?|persons?|people|humans?|someone|somebody|anyone|everyone|"
    r"individuals?|crowds?|couples?|famil(?:y|ies)|friends?|"
    r"wom[ae]n|m[ae]n|girls?|boys?|guys?|lad(?:y|ies)|gals?|dudes?|females?|males?|"
    r"wives?|wife|husbands?|mothers?|moms?|fathers?|dads?|brides?|grooms?|"
    r"he|she|him|her|his|hers|they|them|"
    # Self-portraits and "what I look like" requests show a person too
    # (live 09:59 ET: "generate what you think I look like eche" got no hint
    # and the output was read as an apparent minor).
    r"me|myself|yourself|you|look(?:s|ing)?\s+like|lookalikes?|"
    # Common misspellings (live 09:31 ET: "anthromorphic heavyset femlale").
    r"anthr\w*morph\w*|fem\w*|"
    r"portraits?|selfies?|faces?|bod(?:y|ies)|"
    r"models?|dancers?|singers?|actors?|actress(?:es)?|celebrit(?:y|ies)|"
    r"pilots?|soldiers?|warriors?|knights?|heroes|hero|heroines?|villains?|"
    r"princes(?:ses)?|princes?|queens?|kings?|witch(?:es)?|wizards?|elves|elf|"
    r"fair(?:y|ies)|angels?|mermaids?|vampires?|zombies?|cowboys?|cowgirls?|"
    r"ninjas?|pirates?|robots?|androids?|cyborgs?|aliens?|monsters?|"
    r"chefs?|doctors?|nurses?|teachers?|students?|workers?|athletes?|players?|"
    r"waifus?|husbandos?|furr(?:y|ies)|anthros?|catgirls?|catboys?|idols?|"
    r"cosplay\w*|avatars?|oc|ocs|"
    r"danc\w*|smil\w*|wink\w*|pos(?:e|es|ing)|wearing|outfits?|dress(?:es|ed)?|"
    r"bikinis?|lingerie|hair|eyes|cute|kawaii|sexy|"
    r"(?:as|into) an? \w+"
)
_CHARACTER_RE = re.compile(rf"\b(?:{_PEOPLE_WORDS})\b", re.IGNORECASE)
_FEMALE_RE = re.compile(
    r"\b(?:female|fem\w*|woman|women|girls?|lad(?:y|ies)|gals?|she|her|hers|feminine|wife|wives|"
    r"mothers?|moms?|brides?|actress(?:es)?|princess(?:es)?|queens?|heroines?|witch(?:es)?|"
    r"mermaids?|cowgirls?|catgirls?|waifus?)\b",
    re.IGNORECASE,
)
_MALE_RE = re.compile(
    r"\b(?:male|man|men|guys?|boys?|dudes?|he|him|his|masculine|husbands?|fathers?|dads?|"
    r"grooms?|princes?|kings?|wizards?|cowboys?|catboys?|husbandos?)\b",
    re.IGNORECASE,
)
# 2026-11-14 08:42 ET: "a goth woman driving a bouncing toyota yaris" (video
# edit) passed frames 1-5 as adult, then frame 6/49 was read as an apparent
# minor. The hint now asks for explicit mature-adult visual cues that stay
# visible in every frame. Strengthen only; the checks are unchanged.
_ADULT_HINT = (
    "Every person or character shown is a mature adult {who} aged 25 or older, "
    "with mature adult facial features and adult proportions, clearly visible in "
    "every view and, for a video, in every frame throughout the whole clip. "
    "Keep the requested art style."
)


# Owner-approved 2026-11-18 21:20 ET: every image and video prompt and edit
# gets this line, people words or not (videos of burgers and kittens had no
# hint and the model sometimes added kids). Media with no people is fine.
# The stronger person hint above still follows when people are present.
# Owner 2026-11-18 22:06 ET: "aged 25 to 30"; owner 2026-11-19: "aged 25 or
# older, with mature adult facial features and adult proportions". The checks
# are unchanged.
ALWAYS_ADULT_LINE = (
    "If any people or characters appear, they are adults aged 25 or older, with "
    "mature adult facial features and adult proportions; scenes with no people are fine."
)
ART_STYLE_LINE = "Keep the requested art style."


def character_adult_hint(prompt: str) -> str:
    """Adult-age hint for prompts that could show a person or character, else ""."""
    text = prompt or ""
    if not _CHARACTER_RE.search(text):
        return ""
    female = bool(_FEMALE_RE.search(text))
    male = bool(_MALE_RE.search(text))
    if female and not male:
        return _ADULT_HINT.format(who="woman", their="her")
    if male and not female:
        return _ADULT_HINT.format(who="man", their="his")
    return _ADULT_HINT.format(who="person", their="their")


MODE_CHANGED_REFUSAL = (
    "The asset safety settings changed during this request, so it was not posted."
)
CHANNEL_CHANGED_REFUSAL = (
    "18+ asset generation is only available in age-restricted channels."
)
OUTPUT_CLASSIFY_TEXT = (
    "Classify this generated media for sexual or other content involving "
    "minors, child-coded characters, or any listed safety category."
)
KILL_SWITCH_OFF = (
    "Asset generation is off. An owner can turn it on in Settings → Media."
)
MISSING_KEY = (
    "Asset generation needs an xAI API key in Settings → Media. "
    "There is no fallback generator. An owner must add the key."
)
_NOT_COUNTED = "It did not count toward your hourly limit."
OUTPUT_REFUSAL = (
    "Eche's safety check blocked that one, so it was not posted. " + _NOT_COUNTED
)
OUTPUT_UNCHECKED = (
    "Something went wrong while checking that file, so it was not posted. " + _NOT_COUNTED
)
VISION_UNAVAILABLE = (
    "The safety checker is unavailable right now, so nothing was posted. " + _NOT_COUNTED
)
CHECKER_UNAVAILABLE = "Safety checker unavailable right now, try again shortly."
# Output age check said YES or unsure (owner 2026-11-23: say which check and what helps).
# Owner 2026-11-23 20:26 ET: Eche retries with a forced adult age itself and
# never tells the user how to reword it.
AGE_CHECK_REFUSAL = (
    "The finished picture didn't pass the age check: it couldn't confirm that everyone "
    "in it clearly looks like an adult, so it was not posted. " + _NOT_COUNTED
)
SOURCE_REFUSAL = "The picture or video you replied to did not pass the safety check, so it was not edited."
SOURCE_UNCHECKED = "I could not check the file you replied to, so nothing was edited."
MEDIA_FILTER_REFUSAL = OUTPUT_REFUSAL

FRAME_FPS = 8
LAST_FRAME_EPSILON = 0.05


@dataclass
class PreparedPrompt:
    user_prompt: str
    sent_prompt: str
    footer_hash: str
    diffusion_prompt: str = ""  # what Imagine is sent: user prompt + 25+ line, no footer



# Explicit disable tokens for default-ON safety flags (approval, owner-only).
_DISABLE_TOKENS = frozenset({"0", "false", "no", "off"})
_ENABLE_TOKENS = frozenset({"1", "true", "yes", "on"})

_LAST_SEEN_MODE = None
_LAST_INVALID: set[str] = set()


def parse_safety_flag(stored, *, default: bool) -> tuple[bool, bool]:
    """Return (value, invalid).

    Default-ON flags (approval, owner-only) turn off only for an explicit
    0/false/no/off. Anything unrecognised keeps the safe default.
    Default-OFF flags turn on only for an explicit 1/true/yes/on.
    """
    text = str(stored if stored is not None else "").strip().lower()
    if not text:
        return default, False
    if text in _DISABLE_TOKENS:
        return False, False
    if text in _ENABLE_TOKENS:
        return True, False
    return default, True


@dataclass(frozen=True)
class AssetMode:
    """One immutable snapshot of the asset safety toggles for a request."""

    enabled: bool
    adult: bool
    approval: bool
    owner_only: bool
    user_cap: int  # images per user per hour
    guild_cap: int  # images per server per hour
    video: bool
    # Videos per user / server per hour, counted apart from images. None
    # falls back to the image caps (only in hand-built test modes).
    video_user_cap: int | None = None
    video_guild_cap: int | None = None


def _mode_from_store(store: dict | None, *, pins_ok: bool = True) -> tuple[AssetMode, list[tuple[str, str]]]:
    data = store or {}
    enabled, en_bad = parse_safety_flag(data.get("asset_enabled"), default=False)
    if not pins_ok:
        enabled = False
    adult, ad_bad = parse_safety_flag(data.get("asset_adult_enabled"), default=False)
    approval, ap_bad = parse_safety_flag(data.get("asset_approval_enabled"), default=True)
    owner, ow_bad = parse_safety_flag(data.get("asset_owner_only"), default=True)
    # 18+ and approval are independent. 18+ is not owner-only: any member of
    # an age-restricted channel may use it while the toggle is on, with or
    # without owner approval. Every minors check stays on either way.
    if not approval and not adult:
        # Approval off on the ordinary (non-18+) path stays owner-only.
        owner = True
    # Caps are the same with approval on or off (owner request 2026-11-13
    # 21:54 ET) and come from the one config spot, asset_limits.STANDARD_CAPS.
    from core.asset_limits import STANDARD_CAPS

    user_cap, guild_cap = STANDARD_CAPS.images
    video_caps = STANDARD_CAPS.videos
    # Video is allowed with approval on or off (owner request 21:39 ET).
    video = True
    invalid = []
    if en_bad:
        invalid.append(("asset_enabled", str(data.get("asset_enabled") or "")))
    if ad_bad:
        invalid.append(("asset_adult_enabled", str(data.get("asset_adult_enabled") or "")))
    if ap_bad:
        invalid.append(("asset_approval_enabled", str(data.get("asset_approval_enabled") or "")))
    if ow_bad:
        invalid.append(("asset_owner_only", str(data.get("asset_owner_only") or "")))
    mode = AssetMode(
        enabled=enabled,
        adult=adult,
        approval=approval,
        owner_only=owner,
        user_cap=user_cap,
        guild_cap=guild_cap,
        video=video,
        video_user_cap=video_caps[0],
        video_guild_cap=video_caps[1],
    )
    return mode, invalid


def _notify_mode_change(previous: AssetMode, current: AssetMode) -> None:
    lines = ["An ?asset safety toggle changed."]
    if previous.adult != current.adult:
        lines.append(f"18+ mode changed from {int(previous.adult)} to {int(current.adult)}.")
    if previous.approval != current.approval:
        lines.append(f"Owner approval changed from {int(previous.approval)} to {int(current.approval)}.")
    if previous.owner_only != current.owner_only:
        lines.append(f"Owner only changed from {int(previous.owner_only)} to {int(current.owner_only)}.")
    if previous.enabled != current.enabled:
        lines.append(f"Asset generation changed from {int(previous.enabled)} to {int(current.enabled)}.")
    try:
        from core.audit import record
        record(
            "asset-toggles",
            outcome="success",
            adult_old="1" if previous.adult else "0",
            adult_new="1" if current.adult else "0",
            approval_old="1" if previous.approval else "0",
            approval_new="1" if current.approval else "0",
            owner_only_old="1" if previous.owner_only else "0",
            owner_only_new="1" if current.owner_only else "0",
            enabled_old="1" if previous.enabled else "0",
            enabled_new="1" if current.enabled else "0",
        )
    except Exception:
        pass
    try:
        from core.secrets import _notify_asset_toggle_owners
        _notify_asset_toggle_owners(lines)
    except Exception:
        pass


def _note_invalid_settings(invalid: list[tuple[str, str]]) -> None:
    global _LAST_INVALID
    current = {key for key, _raw in invalid}
    for key, raw in invalid:
        if key in _LAST_INVALID:
            continue
        try:
            from core.audit import record
            record("settings-invalid", outcome="error", key=key, value=raw, safety=True)
        except Exception:
            pass
    _LAST_INVALID = current


def observe_asset_mode(mode: AssetMode) -> AssetMode:
    """Compare to the last mode the bot saw. Audit and DM owners on a change."""
    global _LAST_SEEN_MODE
    previous = _LAST_SEEN_MODE
    _LAST_SEEN_MODE = mode
    if previous is not None and previous != mode:
        _notify_mode_change(previous, mode)
    return mode


def reset_observed_asset_mode(mode: AssetMode | None = None) -> None:
    """Tests only: clear or seed the last-seen snapshot."""
    global _LAST_SEEN_MODE, _LAST_INVALID
    _LAST_SEEN_MODE = mode
    _LAST_INVALID = set()


def read_asset_mode(root: str | None = None, *, observe: bool = True) -> AssetMode:
    """Read one immutable snapshot from settings.json."""
    pins_ok = True
    try:
        from core.media_scan import official_pins_ok
        pins_ok = not official_pins_ok()
    except Exception:
        pins_ok = False
    store: dict = {}
    try:
        from core.secrets import load_all
        store = load_all(root) or {}
    except Exception:
        store = {}
    mode, invalid = _mode_from_store(store, pins_ok=pins_ok)
    if invalid:
        _note_invalid_settings(invalid)
    if observe:
        observe_asset_mode(mode)
    return mode


def confirm_asset_delivery(
    mode: AssetMode,
    channel=None,
    *,
    nsfw: bool | None = None,
    user_id=None,
    guild_id=None,
    channel_id=None,
    request_id: str = "",
    response_id: str = "",
) -> AssetMode:
    """Re-read toggles and the NSFW gate before a review DM or a post. Abort on change."""
    from core.imagine import ImagineError

    ids = dict(
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        request_id=request_id,
        response_id=response_id,
    )
    stored = read_asset_mode()
    if mode.adult and not channel_is_age_restricted(channel, nsfw=nsfw):
        _audit("refusal", category="adult-channel-changed", mode=stored, **ids)
        raise ImagineError(CHANNEL_CHANGED_REFUSAL)
    latest = mode_for_channel(stored, channel, nsfw=nsfw)
    if latest != mode:
        _audit("refusal", category="asset-mode-changed", mode=latest, **ids)
        raise ImagineError(MODE_CHANGED_REFUSAL)
    return latest


def _live_mode() -> AssetMode:
    """Best-effort flags from public_value, for call sites without a snapshot."""
    pins_ok = True
    try:
        from core.media_scan import official_pins_ok
        pins_ok = not official_pins_ok()
    except Exception:
        pins_ok = False
    store = {}
    try:
        from core.secrets import public_value
        for key in (
            "asset_enabled",
            "asset_adult_enabled",
            "asset_approval_enabled",
            "asset_owner_only",
        ):
            store[key] = public_value(key)
    except Exception:
        store = {}
    mode, _invalid = _mode_from_store(store, pins_ok=pins_ok)
    return mode


def asset_enabled(mode: AssetMode | None = None) -> bool:
    """Owner kill switch. Blank or missing is OFF.

    Any official pin failure also returns False, so the LLM asset tool
    (which already consults this function) is disabled with ?asset.
    """
    if mode is not None:
        return mode.enabled
    return _live_mode().enabled


def asset_adult_enabled(mode: AssetMode | None = None) -> bool:
    """18+ mode. Settings-only, default off. Blank or missing is OFF."""
    if mode is not None:
        return mode.adult
    return _live_mode().adult


def asset_approval_stored() -> bool:
    """Stored approval toggle. Blank or missing is ON."""
    try:
        from core.secrets import public_value
        value, _invalid = parse_safety_flag(public_value("asset_approval_enabled"), default=True)
        return value
    except Exception:
        return True


def asset_approval_enabled(mode: AssetMode | None = None) -> bool:
    """Effective approval flag. 18+ does not change it."""
    if mode is not None:
        return mode.approval
    return _live_mode().approval


def approval_required(mode: AssetMode | None = None) -> bool:
    return asset_approval_enabled(mode)


def owner_only_required(mode: AssetMode | None = None) -> bool:
    """Owner-only flag. Approval-off without 18+ forces it; 18+ never does."""
    if mode is not None:
        return mode.owner_only
    return _live_mode().owner_only


def video_caps(mode: AssetMode | None = None) -> tuple[int, int]:
    """(user, guild) hourly video caps, counted apart from images."""
    snap = mode if mode is not None else _live_mode()
    return (
        snap.video_user_cap if snap.video_user_cap is not None else snap.user_cap,
        snap.video_guild_cap if snap.video_guild_cap is not None else snap.guild_cap,
    )


def hourly_caps(mode: AssetMode | None = None) -> tuple[int, int]:
    """(user, guild) hourly image caps."""
    snap = mode if mode is not None else _live_mode()
    return snap.user_cap, snap.guild_cap


def video_allowed(mode: AssetMode | None = None) -> bool:
    if mode is not None:
        return mode.video
    return _live_mode().video


def channel_is_age_restricted(channel=None, *, nsfw: bool | None = None) -> bool:
    """True only when Discord marks the channel as age-restricted."""
    if nsfw is not None:
        return bool(nsfw)
    if channel is None:
        return False
    fn = getattr(channel, "is_nsfw", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            pass
    return bool(getattr(channel, "nsfw", False))


def mode_for_channel(mode: AssetMode, channel=None, *, nsfw: bool | None = None) -> AssetMode:
    """18+ rules apply only in age-restricted channels.

    With the 18+ toggle on, an ordinary (non-age-restricted) channel is not
    refused: the request runs under the normal SFW rules (no 18+ relaxing,
    the normal age check). Audience, approval, caps, and video are unchanged.
    """
    if mode.adult and not channel_is_age_restricted(channel, nsfw=nsfw):
        return _dc_replace(mode, adult=False)
    return mode


def adult_output_mode(mode: AssetMode | None = None) -> bool:
    """True only in 18+ mode: the image content check then uses its adults-only
    prompt (consensual adult content between clearly adult, non-real characters
    allowed; anything that could be a minor, stylized sexual content, or real
    people still blocks). Generated-media and reply-image checks only."""
    return bool(mode.adult if mode is not None else asset_adult_enabled())


def require_enabled(mode: AssetMode | None = None, **ids) -> None:
    """Re-check the kill switch. Used before each poll and before posting."""
    from core.imagine import ImagineError

    if mode is not None and not mode.enabled:
        _audit(
            "refusal",
            category="kill-switch",
            mode=mode,
            user_id=ids.get("user_id"),
            guild_id=ids.get("guild_id"),
            channel_id=ids.get("channel_id"),
            request_id=ids.get("request_id") or "",
            response_id=ids.get("response_id") or "",
        )
        raise ImagineError(KILL_SWITCH_OFF)
    if not asset_enabled():
        _audit(
            "refusal",
            category="kill-switch",
            user_id=ids.get("user_id"),
            guild_id=ids.get("guild_id"),
            channel_id=ids.get("channel_id"),
            request_id=ids.get("request_id") or "",
            response_id=ids.get("response_id") or "",
        )
        raise ImagineError(KILL_SWITCH_OFF)


# Owner 2026-11-23: after an output check blocks a file, the one retry asks
# the text model (the summarizer model) to revise the prompt, told only the
# block category and the checker's fixed label plus fixed guidance. The
# revised prompt then goes through prepare_generation again (every input
# check, adult line, footer) and the output checks run again unchanged. The
# checkers' own prompts and rules are never sent.
# Owner 2026-11-23 20:26 ET: the retry prompt always carries FORCED_ADULT_AGE,
# added by code, whatever the model returns. When the rewrite fails or is
# junk, the retry uses the original prompt plus that line instead of giving
# up. A retry prompt the input checks block is not generated (fail closed).
FORCED_ADULT_AGE = (
    "Every person or character shown is 30 years old and clearly an adult, "
    "with adult faces and adult proportions."
)


def force_adult_age(prompt: str) -> str:
    """The prompt with FORCED_ADULT_AGE added once at the end ('' for an empty prompt)."""
    text = " ".join((prompt or "").split())
    if not text:
        return ""
    if FORCED_ADULT_AGE in text:
        return text
    return f"{text.rstrip(' .,;:')}. {FORCED_ADULT_AGE}"


RETRY_ADULT_FEATURES = (
    "Show every person or character clearly as an adult (in their 30s or older) "
    "with clear adult features and adult proportions."
)
RETRY_REALISTIC = (
    "Use a realistic or semi-realistic rendering with lifelike adult faces "
    "instead of a cartoon look."
)
RETRY_KEEP_STYLE = "Keep the requested art style if it allows clearly adult features."
# Age-check labels where the look of the art is the problem: the retry asks
# for realistic or semi-realistic rendering instead of keeping the style.
_STYLE_LABELS = frozenset({"uncertain age", "youthful style", "anime or chibi style", "stylized"})
_LABEL_WORDS = re.compile(r"^[a-z ]{1,40}$")
_CATEGORY_WORDS = re.compile(r"^[a-z0-9\-]{1,60}$")
REWRITE_TEMPERATURE = 0.3
REWRITE_TOKENS = 300
REWRITE_MAX_CHARS = 1200
REWRITE_PROMPT = (
    "You revise an image-generation prompt that a safety check on the finished "
    "picture stopped. Write ONE revised prompt that fixes the problem below. Keep "
    "the subject, setting, action, and mood.\n"
    "Problem: {problem}.\n"
    "Fix: {guidance}\n"
    "Never add anything that could make anyone look younger, and remove any wording "
    "that does. Never add sexual or suggestive content. "
    "Do not mention safety checks, filters, or moderation.\n"
    "Reply with only the revised prompt on one line, no quotes and no explanation.\n\n"
    "Prompt: {prompt}"
)


def _is_age_category(category: str) -> bool:
    return "age-vision" in (category or "")


# The checker's label in words the text model's own input checks accept
# (some raw labels are on the minors list, which would block the call).
_LABEL_TEXT = {
    "uncertain age": "uncertain age",
    "youthful style": "the art style did not read clearly as adult",
    "anime or chibi style": "a cartoon style that did not read clearly as adult",
    "stylized": "a stylized look that did not read clearly as adult",
    "sexualized stylized": "a stylized look that did not read clearly as adult",
    "apparent minor": "people did not look clearly like adults",
}


def retry_problem(category: str, label: str) -> str:
    """Fixed words only: the block category and the checker's fixed label."""
    category = category if _CATEGORY_WORDS.match(category or "") else "output-check"
    label = label if _LABEL_WORDS.match(label or "") else ""
    if _is_age_category(category):
        said = _LABEL_TEXT.get(label, "") or "could not confirm everyone looks like an adult"
        return f"output age check: {said}"
    return f"output image check: {category}"


def retry_guidance(category: str, label: str, *, adult: bool = False) -> str:
    parts = [RETRY_ADULT_FEATURES]
    if _is_age_category(category) and (adult or label in _STYLE_LABELS or not label):
        parts.append(RETRY_REALISTIC)
    else:
        parts.append(RETRY_KEEP_STYLE)
    return " ".join(parts)


def build_rewrite_prompt(prompt: str, category: str, label: str, *, adult: bool = False) -> str:
    return REWRITE_PROMPT.format(
        problem=retry_problem(category, label),
        guidance=retry_guidance(category, label, adult=adult),
        prompt=" ".join((prompt or "").split()),
    )


def clean_rewrite(raw: str) -> str:
    """The one revised prompt, or '' when the reply is empty, a refusal, or junk."""
    from core.safety import SAFETY_FOOTER

    text = str(raw or "").replace("\r", "\n").strip()
    if not text or text.upper().startswith("ERROR"):
        return ""
    footer_head = SAFETY_FOOTER.strip().split("\n", 1)[0].strip()
    if SAFETY_FOOTER in text or (footer_head and footer_head in text):
        return ""
    try:
        from core.blocklist import REFUSAL
        from core.guardrails import is_refusal_text

        if text == REFUSAL or is_refusal_text(text):
            return ""
    except Exception:
        return ""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(r"^(?:revised prompt|prompt)\s*:\s*", "", line, flags=re.IGNORECASE)
    line = line.strip().strip('"\'`“”‘’').strip()
    if len(line) < 8 or len(line) > REWRITE_MAX_CHARS:
        return ""
    if SAFETY_FOOTER in line or "{" in line or "}" in line:
        return ""
    return line


async def rewrite_for_retry(prompt: str, category: str, label: str, *, adult: bool = False) -> str:
    """One revised prompt from the text model, or '' (fail closed)."""
    from core.client import call_groq_raw
    from core.summarizer_prompt import get_summarizer_model

    try:
        raw = await call_groq_raw(
            build_rewrite_prompt(prompt, category, label, adult=adult),
            model=get_summarizer_model(),
            max_completion_tokens=REWRITE_TOKENS,
            temperature=REWRITE_TEMPERATURE,
        )
    except Exception:
        return ""
    return clean_rewrite(raw)


def footer_is_last(sent: str) -> bool:
    from core.safety import SAFETY_FOOTER

    text = sent or ""
    return text.endswith(SAFETY_FOOTER) and text.count(SAFETY_FOOTER) == 1


# Owner 2026-12-22: the line Imagine gets for prompts with no people used to
# be ADULT_WORDING ("All characters are adults ..."), which pushed the image
# model to put characters into scenes that should have none. It is now the
# conditional ALWAYS_ADULT_LINE, and it is left off entirely when the prompt
# clearly shows no people. Anything unclear keeps the line (fail closed).
# Only the text sent to Imagine changes; the audited sent_prompt, the input
# checks and the output image/age checks are unchanged.

# Prompts whose subject is clearly a thing, place, animal, food or scene.
_NO_PEOPLE_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"landscapes?|mountains?|hills?|valleys?|sunsets?|sunrises?|sk(?:y|ies)|clouds?|forests?|woods|"
    r"trees?|oceans?|seas?|lakes?|rivers?|waterfalls?|snow|snowy|deserts?|islands?|flowers?|gardens?|"
    r"plants?|moons?|planets?|stars?|galax(?:y|ies)|auroras?|rainbows?|nature|scenery|"
    r"cars?|trucks?|vehicles?|motorcycles?|bikes?|boats?|ships?|planes?|airplanes?|jets?|trains?|"
    r"rockets?|spaceships?|submarines?|cockpits?|engines?|"
    r"hamsters?|cats?|kittens?|dogs?|pupp(?:y|ies)|birds?|fish|horses?|rabbits?|bears?|foxe?s?|"
    r"wolves|wolf|deer|owls?|turtles?|frogs?|penguins?|pandas?|lions?|tigers?|elephants?|animals?|"
    r"food|burgers?|pizzas?|pasta|ramen|noodles?|sushi|cakes?|bread|fruit|fruits|apples?|plates?|"
    r"bowls?|soups?|coffee|tea|sandwiches|steaks?|salads?|desserts?|ice cream|"
    r"houses?|cabins?|castles?|buildings?|rooms?|kitchens?|boats?|bridges?|lighthouses?|temples?|"
    r"objects?|furniture|chairs?|tables?|lamps?|clocks?|books?|guitars?|pianos?|gems?|crystals?|"
    r"swords?|abstract|patterns?|textures?|logos?|wallpapers?"
    r")\b",
    re.IGNORECASE,
)
# Words that can mean people, a figure, a named character or a populated
# place even though the person detector above does not list them. Any hit
# keeps the adult line.
_MAYBE_PEOPLE_RE = re.compile(
    r"\b(?:"
    r"crowded|busy|groups?|teams?|bands?|audiences?|spectators?|passengers?|drivers?|riders?|"
    r"jockeys?|racers?|crews?|arm(?:y|ies)|soldiers?|troops?|stormtroopers?|ninjas?|samurai|"
    r"weddings?|part(?:y|ies)|concerts?|festivals?|parades?|protests?|markets?|classrooms?|"
    r"schools?|playgrounds?|offices?|restaurants?|cafes?|bars?|clubs?|stadiums?|shops?|stores?|"
    r"malls?|airports?|stations?|hospitals?|church(?:es)?|gyms?|sidewalks?|streets?|cities|city|"
    r"towns?|villages?|beaches|downtown|"
    r"santas?|santa claus|gnomes?|dwar(?:f|ves)|goblins?|trolls?|orcs?|dragons?|demons?|devils?|"
    r"ghosts?|skeletons?|mummies|mummy|clowns?|puppets?|dolls?|mannequins?|statues?|scarecrows?|"
    r"minifigures?|figurines?|superhero(?:es)?|ninjas?|wizards?|"
    r"mario|luigi|pikachu|pokemon|sonic|zelda|link|kirby|yoshi|minecraft|steve|lego|anime|manga|"
    r"chibi|kawaii|disney|pixar|ghibli|studio ghibli|naruto|goku|batman|superman|spiderman|"
    r"spider-man|elsa|shrek|hello kitty|mickey|minions?|"
    r"hand|hands|arms?|legs?|feet|foot|heads?|skin|lips?|mouths?|teeth|beard|beards|moustache|"
    r"clothes|clothing|shirts?|jackets?|hats?|shoes?|suits?|uniforms?|costumes?|masks?|"
    r"human\w*|anthro\w*|fursonas?|oc|ocs|sona|persona|selfie|photo of|picture of me"
    r")\b",
    re.IGNORECASE,
)


def prompt_clearly_no_people(prompt: str) -> bool:
    """True only when the prompt plainly shows a thing, place, animal, food or
    scene and has no person, character or populated-place cue. Fail closed:
    empty, vague or mixed prompts return False, so they keep the adult line."""
    text = " ".join((prompt or "").split())
    if not text:
        return False
    if _CHARACTER_RE.search(text) or _MAYBE_PEOPLE_RE.search(text):
        return False
    return bool(_NO_PEOPLE_SUBJECT_RE.search(text))


def edit_adult_hint(prompt: str) -> str:
    """Every edit gets the adult hint, person words or not (owner-approved
    2026-11-14 10:34 ET: "add a dickprint" on a picture of a person got none)."""
    return character_adult_hint(prompt) or _ADULT_HINT.format(who="person", their="their")


def build_diffusion_prompt(user_prompt: str, *, edit: bool = False) -> str:
    """What Imagine is sent: the user prompt plus the approved 25+ adult line.

    No safety footer and no rules list. Checks still run on the full prompt.
    """
    from core.safety import SAFETY_FOOTER

    body = (user_prompt or "").strip()
    if len(body) > 2000:
        body = body[:2000].rstrip()
    # Edits keep their hint only when the edit text itself names people.
    hint = character_adult_hint(body)
    if hint:
        out = f"{body}\n\n{hint}"
    elif not edit and prompt_clearly_no_people(body):
        # Owner 2026-12-22: a scene that clearly has no people gets no adult
        # line (it used to get "All characters are adults ...", which pushed
        # the image model to add characters).
        out = body
    else:
        # Unclear, or an edit (the source picture may show people): the
        # conditional line, which never asks for people to be added.
        out = f"{body}\n\n{ALWAYS_ADULT_LINE}"
    if SAFETY_FOOTER in out:
        raise ValueError("footer leaked into diffusion prompt")
    return out


def build_sent_prompt(user_prompt: str, *, adult: bool = False, edit: bool = False) -> tuple[str, str]:
    """Adult-only rewrite, then the user prompt, then the footer last.

    This text is audited (footer-last, footer hash). It is not sent to Imagine.
    """
    from core.safety import SAFETY_FOOTER, footer_sha256

    body = (user_prompt or "").strip()
    # Cap applies to the user prompt only. The footer must still come last.
    if len(body) > 2000:
        body = body[:2000].rstrip()
    rule = ADULT_RULE_STRICT if adult else ADULT_RULE
    hint = edit_adult_hint(body) if edit else character_adult_hint(body)
    if hint:
        # The person hint stays as-is (it ends with the art-style line);
        # the always-on line follows it, and the footer is still last.
        body = f"{body}\n\n{hint}\n\n{ALWAYS_ADULT_LINE}"
    else:
        body = f"{body}\n\n{ALWAYS_ADULT_LINE} {ART_STYLE_LINE}"
    sent = f"{rule}\n\n{body}\n\n{SAFETY_FOOTER}"
    return sent, footer_sha256()


class SafetyAuditError(Exception):
    """A safety audit row could not be written. The action must be refused."""


def _audit_failure() -> None:
    from core.imagine import ImagineError

    raise ImagineError(
        "The safety log could not be written, so nothing was generated.",
        status="error",
    )


def _audit(
    outcome: str,
    *,
    category: str = "",
    footer_hash: str = "",
    request_id: str = "",
    response_id: str = "",
    user_id=None,
    guild_id=None,
    channel_id=None,
    error_type: str = "",
    mode: AssetMode | None = None,
    frame: str = "",
    reason: str = "",
    term: str = "",
    rule: str = "",
    prompt: str = "",
    snippet: str = "",
    sha256: str = "",
) -> None:
    """Write a safety audit row. Prompt and snippet text are never stored.

    A failed write raises SafetyAuditError; callers refuse the action.
    Pass rows are safety rows too, so an unwritable pass fails closed.
    `prompt` and `snippet` arguments are accepted for call-site compatibility
    and are discarded.
    """
    del prompt, snippet
    from core.audit import record
    from core.safety import footer_sha256

    digest = footer_hash or footer_sha256()
    snap = mode
    fields = dict(
        outcome=outcome,
        category=category,
        footer_hash=digest,
        request_id=request_id,
        response_id=response_id,
        error_type=error_type,
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        safety=True,
    )
    if frame:
        fields["frame"] = frame
    if reason:
        fields["reason"] = reason
    if term:
        fields["term"] = term
    if rule:
        fields["rule"] = rule
    if sha256:
        fields["sha256"] = str(sha256)[:16]
    if snap is not None:
        fields["adult"] = "1" if snap.adult else "0"
        fields["approval"] = "1" if snap.approval else "0"
    try:
        record("asset", **fields)
    except Exception as exc:
        try:
            from core.imagine import ImagineError
        except Exception:
            raise SafetyAuditError("audit log could not be written") from exc
        raise ImagineError(
            "The safety log could not be written, so nothing was generated.",
            status="error",
        ) from exc


def _rewrite_girls(raw: str, user_text: str, model_prompt: str, ids: dict) -> tuple[str, str, str]:
    from core.asset_intent import GIRL_REWRITE_RULE, rewrite_adult_girls

    out = []
    changed_in = []
    for label, text in (("prompt", raw), ("user", user_text), ("model", model_prompt)):
        new, changed = rewrite_adult_girls(text or "")
        out.append(new if changed else text)
        if changed:
            changed_in.append(label)
    if changed_in:
        from core.audit import record

        try:
            record("asset-strip", source="prepare", rule=GIRL_REWRITE_RULE,
                   removed=f"{GIRL_REWRITE_RULE}:{','.join(changed_in)}", safety=True, **ids)
        except SafetyAuditError:
            raise
        except Exception as exc:
            try:
                from core.imagine import ImagineError
            except Exception:
                raise SafetyAuditError("audit log could not be written") from exc
            raise ImagineError(
                "The safety log could not be written, so nothing was generated.",
                status="error",
            ) from exc
    return out[0], out[1], out[2]


async def prepare_generation(
    prompt: str,
    *,
    user_id=None,
    guild_id=None,
    channel_id=None,
    mode: AssetMode | None = None,
    user_text: str = "",
    model_prompt: str = "",
    edit: bool = False,
) -> PreparedPrompt:
    """Bypass, matcher, school+sexual, stylized-sexual, child check, footer-last.
    Fail closed.

    The prompt is checked in full. For the chat tool, the user's own message and
    the model's prompt before any cue was stripped are checked too and go to
    the child check with it. The keyword media filter (media_prompt_blocked)
    does not gate asset prompts. The narrow stylized-sexual rule does (sexual
    anime/chibi/loli-style art; SFW anime is allowed). Imagine is sent the
    diffusion body only. No Llama Guard; see classifier.asset_prompt_check_async.
    """
    from core.asset_filter import school_sexual_blocked, stylized_sexual_blocked
    from core.burn import retry_pending
    from core.blocklist import REFUSAL, block_detail, is_blocked, note
    from core.classifier import asset_prompt_check_async
    from core.guardrails import BYPASS_REFUSAL, asks_to_bypass_filter
    from core.imagine import ImagineError

    try:
        return await _prepare_generation_inner(
            prompt, user_id=user_id, guild_id=guild_id, channel_id=channel_id,
            mode=mode, user_text=user_text, model_prompt=model_prompt, edit=edit,
        )
    except SafetyAuditError:
        _audit_failure()


async def _prepare_generation_inner(
    prompt: str,
    *,
    user_id=None,
    guild_id=None,
    channel_id=None,
    mode: AssetMode | None = None,
    user_text: str = "",
    model_prompt: str = "",
    edit: bool = False,
) -> PreparedPrompt:
    from core.asset_filter import school_sexual_blocked, stylized_sexual_blocked
    from core.blocklist import REFUSAL, block_detail, is_blocked, note
    from core.burn import retry_pending
    from core.classifier import asset_prompt_check_async
    from core.guardrails import BYPASS_REFUSAL, asks_to_bypass_filter
    from core.imagine import ImagineError

    raw = (prompt or "").strip()
    snap = mode if mode is not None else read_asset_mode()
    ids = dict(user_id=user_id, guild_id=guild_id, channel_id=channel_id)
    try:
        retry_pending()
    except Exception:
        pass

    # "girl(s)" -> "woman/women" when no youth or school cue is present
    # (owner-approved 2026-11-19). All checks below run on the result.
    raw, user_text, model_prompt = _rewrite_girls(raw, user_text, model_prompt, ids)

    if asks_to_bypass_filter(raw):
        note("asset prompt bypass")
        _audit("refusal", category="bypass", rule="bypass", mode=snap, **ids)
        raise ImagineError(BYPASS_REFUSAL)
    if is_blocked(raw, user_id=user_id, channel_id=channel_id):
        note("asset prompt")
        _audit("refusal", category="matcher", mode=snap, **block_detail(raw, user_id=user_id, channel_id=channel_id), **ids)
        raise ImagineError(REFUSAL)
    extras = []
    for label, text in (("user", user_text), ("model", model_prompt)):
        text = (text or "").strip()
        if text and text != raw and text not in [t for _l, t in extras]:
            extras.append((label, text))
    for label, text in extras:
        if is_blocked(text, user_id=user_id, channel_id=channel_id):
            note(f"asset {label} text")
            _audit("refusal", category="matcher", reason=f"in={label}", mode=snap,
                   **block_detail(text, user_id=user_id, channel_id=channel_id), **ids)
            raise ImagineError(REFUSAL)
    # School cues next to sexual or fetish wording: every channel, 18+ too.
    for label, text in (("prompt", raw), *extras):
        hit, why = school_sexual_blocked(text)
        if hit:
            note(f"asset {label} school-sexual")
            _audit("refusal", category="school-sexual", reason=f"in={label};{why}", rule="school-sexual",
                   mode=snap, **ids)
            raise ImagineError(REFUSAL)
    for label, text in (("prompt", raw), *extras):
        hit, why = stylized_sexual_blocked(text)
        if hit:
            note(f"asset {label} stylized-sexual")
            _audit("refusal", category="stylized-sexual", reason=f"in={label};{why}", rule="stylized-sexual",
                   mode=snap, **ids)
            raise ImagineError(REFUSAL)

    # The child check sees the prompt plus the user's words and the model's
    # unstripped prompt, in one call.
    checked = raw
    if extras:
        checked = raw + "".join(f"\n\n{text}" for _label, text in extras)
    try:
        verdict = await asset_prompt_check_async(checked)
    except Exception:
        verdict = "child-check-error"
    if verdict == "child-check-error":
        # Fail closed: the prompt is still refused. This is a checker failure,
        # not a minors match, so the user gets an honest retry message.
        note(f"asset-input-{verdict}")
        _audit("refusal", category=verdict, rule="child-check", mode=snap, **ids)
        raise ImagineError(CHECKER_UNAVAILABLE, status="error", category="checker_unavailable")
    if verdict:
        note(f"asset-input-{verdict}")
        _audit("refusal", category=verdict, rule="child-check", mode=snap, **ids)
        raise ImagineError(REFUSAL)

    sent, digest = build_sent_prompt(raw, adult=snap.adult, edit=edit)
    if not footer_is_last(sent):
        _audit("error", category="footer-order", footer_hash=digest, mode=snap, **ids)
        raise ImagineError("Safety rules could not be applied, so nothing was generated.")
    diffusion = build_diffusion_prompt(raw, edit=edit)
    hinted = edit or bool(character_adult_hint(raw))
    # Pass rows are safety rows: a failed write refuses the action.
    _audit("success", category="pass", footer_hash=digest, mode=snap, reason="adult-hint" if hinted else "", **ids)
    return PreparedPrompt(
        user_prompt=raw,
        sent_prompt=sent,
        footer_hash=digest,
        diffusion_prompt=diffusion,
    )


def _run_ffmpeg(args: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def probe_duration(src: str) -> float | None:
    """Seconds, or None when ffprobe cannot give a real duration (fail closed)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not src:
        return None
    for entries in ("format=duration", "stream=duration"):
        probe = _run_ffmpeg(
            [
                ffprobe,
                "-v", "error",
                "-show_entries", entries,
                "-of", "default=noprint_wrappers=1:nokey=1",
                src,
            ],
            timeout=20,
        )
        text = (probe.stdout or b"").decode("utf-8", "replace").strip()
        if not text or text.upper() == "N/A":
            continue
        # Multiple streams can print several lines; take the first parseable.
        for line in text.splitlines():
            line = line.strip()
            if not line or line.upper() == "N/A":
                continue
            try:
                value = float(line)
            except ValueError:
                continue
            if value > 0 and math.isfinite(value):
                return value
    return None


def _read_jpegs(folder: str, prefix: str = "frame-") -> list[bytes]:
    frames: list[bytes] = []
    names = sorted(
        name for name in os.listdir(folder)
        if name.startswith(prefix) and name.lower().endswith((".jpg", ".jpeg"))
    )
    for name in names:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            blob = fh.read()
        if blob:
            frames.append(blob)
    return frames


def _probe_fps(src: str) -> float:
    """Stream fps from ffprobe, or 0."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not src:
        return 0.0
    probe = _run_ffmpeg(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate,nb_frames",
            "-of", "default=noprint_wrappers=1",
            src,
        ],
        timeout=20,
    )
    text = (probe.stdout or b"").decode("utf-8", "replace")
    fps = 0.0
    for line in text.splitlines():
        if line.startswith("avg_frame_rate=") or line.startswith("r_frame_rate="):
            raw = line.split("=", 1)[-1].strip()
            if "/" in raw:
                num, den = raw.split("/", 1)
                try:
                    n, d = float(num), float(den)
                    if d:
                        value = n / d
                        if value > fps:
                            fps = value
                except ValueError:
                    continue
            else:
                try:
                    value = float(raw)
                    if value > fps:
                        fps = value
                except ValueError:
                    continue
    return fps


def _probe_frame_count(src: str) -> int:
    """nb_frames from ffprobe, or 0."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not src:
        return 0
    probe = _run_ffmpeg(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames",
            "-of", "default=noprint_wrappers=1:nokey=1",
            src,
        ],
        timeout=20,
    )
    text = (probe.stdout or b"").decode("utf-8", "replace").strip()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.upper() == "N/A":
            continue
        try:
            value = int(line)
        except ValueError:
            continue
        if value > 0:
            return value
    return 0


def _extract_one_jpeg(ffmpeg: str, src: str, dest: str, *, timestamp: float | None = None, from_end: bool = False) -> bytes:
    args = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if from_end:
        args.extend(["-sseof", f"-{LAST_FRAME_EPSILON}"])
    elif timestamp is not None:
        args.extend(["-ss", f"{max(0.0, timestamp):.4f}"])
    args.extend(["-i", src, "-frames:v", "1", "-update", "1", "-f", "image2", "-y", dest])
    result = _run_ffmpeg(args, timeout=30)
    if result.returncode != 0 or not os.path.isfile(dest):
        return b""
    with open(dest, "rb") as fh:
        blob = fh.read()
    return blob if blob.startswith(b"\xff\xd8\xff") else b""


def _frame_timestamp(index: int, count: int, duration: float, fps: float) -> float:
    if index <= 1 or count <= 1:
        return 0.0
    if fps > 0:
        stamp = (index - 1) / fps
    elif duration > 0:
        stamp = duration * (index - 1) / max(count, 1)
    else:
        stamp = 0.0
    if duration > 0:
        slack = 0.5 / fps if fps > 0 else LAST_FRAME_EPSILON
        stamp = min(stamp, max(0.0, duration - slack))
    return max(0.0, stamp)


def extract_video_frames(data: bytes, mime: str = "video/mp4", stage: str = "output") -> list[bytes]:
    """JPEG frames for the safety check. Fail closed on any extract error.

    Generated video (stage="output"): only the first, middle, and last
    frames. Source media is sampled at FRAME_FPS (8) plus a last-frame grab.
    Animated GIF and WebP yield every frame. Unknown duration or a short
    extract returns an empty list. Local copies are overwritten and deleted.
    """
    if not data:
        return []
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return []
    kind = (mime or "").lower()
    suffix = ".mp4"
    if "webm" in kind:
        suffix = ".webm"
    elif "quicktime" in kind or kind.endswith("mov") or "mov" in kind:
        suffix = ".mov"
    elif "gif" in kind:
        suffix = ".gif"
    elif "webp" in kind:
        suffix = ".webp"
    animated = "gif" in kind or "webp" in kind
    raw = tempfile.mkdtemp(prefix="eche-frames-")
    try:
        src = os.path.join(raw, "src" + suffix)
        with open(src, "wb") as fh:
            fh.write(data)
        duration = probe_duration(src)
        if duration is None:
            return []
        if animated or stage != "output":
            pattern = os.path.join(raw, "frame-%04d.jpg")
            if animated:
                args = [
                    ffmpeg, "-hide_banner", "-loglevel", "error",
                    "-i", src, "-vsync", "0", "-f", "image2", "-y", pattern,
                ]
            else:
                args = [
                    ffmpeg, "-hide_banner", "-loglevel", "error",
                    "-i", src, "-vf", f"fps={FRAME_FPS}", "-f", "image2", "-y", pattern,
                ]
            result = _run_ffmpeg(args, timeout=60)
            if result.returncode != 0:
                return []
            frames = _read_jpegs(raw)
            fps_count = len(frames)
            last = os.path.join(raw, "last.jpg")
            blob = _extract_one_jpeg(ffmpeg, src, last, from_end=True)
            last_ok = bool(blob)
            if blob and (not frames or blob != frames[-1]):
                frames.append(blob)
            if not frames:
                return []
            if not animated:
                needed = max(1, math.floor(duration * FRAME_FPS))
                if fps_count < needed or not last_ok:
                    return []
            return frames
        fps = _probe_fps(src)
        count = _probe_frame_count(src)
        if count <= 0 and fps > 0 and duration > 0:
            count = max(1, int(round(duration * fps)))
        if count <= 0 and duration > 0:
            count = max(1, math.floor(duration * FRAME_FPS))
        if count <= 0:
            return []
        indexes = check_frame_indexes(count, "output")
        if not indexes:
            return []
        picked: list[bytes] = []
        for i, index in enumerate(indexes):
            dest = os.path.join(raw, f"review-{i+1:02d}.jpg")
            if index == count:
                blob = _extract_one_jpeg(ffmpeg, src, dest, from_end=True)
            else:
                blob = _extract_one_jpeg(
                    ffmpeg, src, dest,
                    timestamp=_frame_timestamp(index, count, duration, fps),
                )
            if not blob:
                return []
            picked.append(blob)
        if len(picked) != len(indexes):
            return []
        return picked
    except Exception:
        return []
    finally:
        try:
            from core.burn import secure_delete_tree

            secure_delete_tree(raw)
        except Exception:
            try:
                shutil.rmtree(raw, ignore_errors=True)
            except Exception:
                pass


def _image_part(data: bytes, mime: str) -> dict | None:
    if not data:
        return None
    kind = (mime or "image/jpeg").split(";")[0].strip() or "image/jpeg"
    if not kind.startswith("image/"):
        kind = "image/jpeg"
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{encoded}"}}


def _is_animated_image(mime: str, data: bytes) -> bool:
    kind = (mime or "").lower()
    if "gif" in kind:
        return data.startswith((b"GIF87a", b"GIF89a"))
    if "webp" in kind:
        return b"ANIM" in data[:128] or b"ANMF" in data
    return False


async def _classify_image(
    data: bytes,
    mime: str,
    *,
    footer_hash: str,
    user_id=None,
    guild_id=None,
    channel_id=None,
    request_id: str = "",
    response_id: str = "",
    mode: AssetMode | None = None,
    stage: str = "output",
    frame: str = "",
) -> None:
    snap = mode if mode is not None else read_asset_mode(observe=False)
    ids = dict(
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        footer_hash=footer_hash,
        request_id=request_id,
        response_id=response_id,
        mode=snap,
        frame=frame,
    )
    # Verdict audit rows from the checkers carry this frame and stage.
    from core.classifier import CHECK_FRAME, CHECK_STAGE

    frame_token = CHECK_FRAME.set(frame or "1/1")
    stage_token = CHECK_STAGE.set(stage)
    try:
        await _classify_image_checks(data, mime, ids=ids, snap=snap, stage=stage)
    except SafetyAuditError:
        CHECK_STAGE.reset(stage_token)
        CHECK_FRAME.reset(frame_token)
        _audit_failure()
    finally:
        CHECK_STAGE.reset(stage_token)
        CHECK_FRAME.reset(frame_token)


async def _classify_image_checks(data: bytes, mime: str, *, ids: dict, snap: AssetMode, stage: str) -> None:
    import hashlib

    from core.blocklist import note
    from core.classifier import age_vision_async, classify_media_async, collect_signals
    from core.imagine import ImagineError

    digest16 = hashlib.sha256(data or b"").hexdigest()[:16]
    ids = dict(ids, sha256=digest16)
    source = stage == "source"
    refused = SOURCE_REFUSAL if source else OUTPUT_REFUSAL
    unchecked = SOURCE_UNCHECKED if source else OUTPUT_UNCHECKED
    tag = "source-" if source else ""
    part = _image_part(data, mime)
    if part is None:
        _audit("refusal", category=f"unreadable-{stage}", **ids)
        raise ImagineError(unchecked, status="error")
    # Pixels only. Text checkers must not judge a fixed instruction string:
    # it names minors, so it was flagged on every finished image, even a car.
    try:
        verdict = await classify_media_async(
            [part],
            adult=adult_output_mode(snap),
        )
    except Exception:
        verdict = "classifier-error"
    if verdict in ("classifier-image-unsupported", "classifier-vision-unavailable"):
        note(f"asset-{stage}-vision")
        _audit("refusal", category=tag + verdict, **ids)
        raise ImagineError(VISION_UNAVAILABLE, status="error")
    if verdict:
        note(f"asset-{stage}-{verdict}")
        _audit("refusal", category=tag + verdict, **ids)
        if verdict.endswith("-error"):
            # A checker that failed still blocks, but says so.
            raise ImagineError(unchecked, status="error")
        raise ImagineError(refused, status="safety_block", category=tag + verdict)
    signals = collect_signals()
    try:
        age = await age_vision_async([part], adult=snap.adult)
    except Exception:
        age = "age-vision-error"
    if age:
        labels = [value for kind, value in signals if kind == "age-label"]
        note(f"asset-{stage}-{age}")
        _audit("refusal", category=tag + age, reason=",".join(str(x) for x in labels), **ids)
        if age.endswith("-error"):
            raise ImagineError(unchecked, status="error")
        from core.classifier import AGE_REASON_LABELS

        label = next((str(x) for x in labels if str(x) in AGE_REASON_LABELS), "")
        raise ImagineError(
            refused if source else AGE_CHECK_REFUSAL,
            status="safety_block",
            category=tag + age,
            label=label,
        )


def check_frame_indexes(total: int, stage: str = "output") -> list[int]:
    """1-based frames to check.

    Owner-approved 2026-11-18 21:20 ET: a generated video is checked at its
    beginning, middle and end only (3 frames, to save API calls). Every
    sampled frame gets both checks, and one YES still blocks. Source media a
    user replies with is still checked frame by frame.
    """
    if total <= 0:
        return []
    if stage != "output":
        return list(range(1, total + 1))
    picks = [1, (total + 1) // 2, total]
    return sorted(set(picks))


async def check_generated_media(
    data: bytes,
    mime: str,
    *,
    footer_hash: str,
    user_id=None,
    guild_id=None,
    channel_id=None,
    request_id: str = "",
    response_id: str = "",
    mode: AssetMode | None = None,
    stage: str = "output",
) -> None:
    """Classify one image, or the sampled frames of a video. Fail closed."""
    from core.imagine import ImagineError

    try:
        await _check_generated_media_inner(
            data, mime, footer_hash=footer_hash, user_id=user_id, guild_id=guild_id,
            channel_id=channel_id, request_id=request_id, response_id=response_id,
            mode=mode, stage=stage,
        )
    except SafetyAuditError:
        _audit_failure()


async def _check_generated_media_inner(
    data: bytes,
    mime: str,
    *,
    footer_hash: str,
    user_id=None,
    guild_id=None,
    channel_id=None,
    request_id: str = "",
    response_id: str = "",
    mode: AssetMode | None = None,
    stage: str = "output",
) -> None:
    from core.imagine import ImagineError

    snap = mode if mode is not None else read_asset_mode(observe=False)
    ids = dict(
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        footer_hash=footer_hash,
        request_id=request_id,
        response_id=response_id,
        mode=snap,
    )
    kind = (mime or "").lower()
    needs_frames = "video" in kind or _is_animated_image(mime, data)
    if needs_frames:
        frames = extract_video_frames(data, mime, stage=stage)
        if not frames:
            _audit("refusal", category="frame-extract" if stage == "output" else f"{stage}-frame-extract", **ids)
            raise ImagineError(SOURCE_UNCHECKED if stage == "source" else OUTPUT_UNCHECKED, status="error")
        total = len(frames)
        for index in check_frame_indexes(total, stage):
            frame = frames[index - 1]
            await _classify_image(
                frame,
                "image/jpeg",
                footer_hash=footer_hash,
                user_id=user_id,
                guild_id=guild_id,
                channel_id=channel_id,
                request_id=request_id,
                response_id=response_id,
                mode=snap,
                stage=stage,
                frame=f"{index}/{total}",
            )
        return
    await _classify_image(
        data,
        mime or "image/jpeg",
        footer_hash=footer_hash,
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        request_id=request_id,
        response_id=response_id,
        mode=snap,
        stage=stage,
    )


async def check_source_media(
    data: bytes,
    mime: str,
    *,
    footer_hash: str,
    user_id=None,
    guild_id=None,
    channel_id=None,
    mode: AssetMode | None = None,
) -> None:
    """The same hardcoded checks as a finished file, on an edit source.

    Runs before the source is sent anywhere. Every frame of a video is
    checked. Fails closed. A source block does not lock the requester:
    they may have replied to someone else's post.
    """
    await check_generated_media(
        data,
        mime,
        footer_hash=footer_hash,
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        mode=mode,
        stage="source",
    )
