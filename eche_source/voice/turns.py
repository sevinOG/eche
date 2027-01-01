"""Turn-taking, debounce, single in-flight generation, barge-in, addressing, and rate limiting.

Pure, deterministic state machine with an injectable clock so unit tests can
drive every edge case (chaotic multi-speaker VC, noise bursts, barge-in,
cooldowns, and debounce) without real audio or sleeps.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Literal

from core.bot_identity import get_bot_name, get_extra_names, is_default_eche_name
from voice.stt import Transcript

AddressingMode = Literal["name", "auto", "always"]
BargeInMode = Literal["addressed_clear", "never", "always"]
DecisionAction = Literal["ignore", "buffer", "respond", "barge_in", "stop_only"]

DEFAULT_ALIASES: tuple[str, ...] = (
    "eche",
    "echey",
    "echee",
    "etchy",
    "etchi",
    "ecchi",
    "ehche",
)

# Common Whisper hallucinations on silence, breath, music bleed, or short noise.
_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks",
        "thanks.",
        "thanks for watching",
        "thanks for watching.",
        "thank you for watching",
        "thank you for watching.",
        "please subscribe",
        "bye",
        "bye.",
        "bye-bye",
        "you",
        "you.",
        "the",
        "a",
        "uh",
        "um",
        "hmm",
        "hm",
        "mm",
        "oh",
        "ah",
        "okay",
        "ok",
        "subtitles by",
        "amara.org",
    }
)

_BRACKET_ONLY_RE = re.compile(r"^(?:\s*[\[\(\*][^\]\)\*]*[\]\)\*]\s*)+$")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")
_REPEAT_FILLER_RE = re.compile(r"^(?:(?:uh|um|ah|oh|hm|mm|er|la|ha)\W*)+$", re.I)
_STOP_PHRASE_RE = re.compile(
    r"\b(?:stop|shut\s+up|be\s+quiet|quiet|hush|hold\s+on|never\s*mind|cancel|pause)\b",
    re.I,
)


@dataclass(frozen=True)
class Utterance:
    speaker_id: int
    speaker_name: str
    text: str
    confidence: float
    no_speech_prob: float
    duration_s: float
    ts: float
    addressed: bool = False
    is_stop: bool = False
    # This segment followed a segment from the same speaker that was only the name.
    followup_to_name: bool = False


@dataclass(frozen=True)
class TurnConfig:
    addressing: AddressingMode = "name"
    barge_in: BargeInMode = "addressed_clear"
    aliases: tuple[str, ...] = DEFAULT_ALIASES
    # Quality thresholds to reject chaotic / unintelligible audio.
    min_confidence: float = 0.35
    max_no_speech_prob: float = 0.65
    min_duration_s: float = 0.30
    min_chars: int = 2
    # Stricter threshold for cancelling an already in-flight generation.
    barge_in_min_confidence: float = 0.55
    barge_in_min_chars: int = 4
    # Turn-taking & anti-spam timing.
    debounce_s: float = 0.45     # was 0.65; poll loop checks every 50 ms
    min_reply_interval_s: float = 2.5
    max_replies_per_minute: int = 12
    # "auto" addressing windows.
    solo_window_s: float = 30.0
    followup_window_s: float = 10.0
    max_pending: int = 12


@dataclass(frozen=True)
class TurnDecision:
    action: DecisionAction
    utterances: tuple[Utterance, ...] = ()
    reason: str = ""


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def is_intelligible_transcript(
    transcript: Transcript, config: TurnConfig | None = None
) -> tuple[bool, str]:
    """Return (ok, reason). Drops silence artifacts, noise, and low-confidence gibberish."""
    cfg = config or TurnConfig()
    text = normalize_text(getattr(transcript, "text", "") or "")
    if not text or len(text) < cfg.min_chars:
        return False, "too_short"
    if _BRACKET_ONLY_RE.match(text) or _PUNCT_ONLY_RE.match(text):
        return False, "non_speech_tokens"
    if _REPEAT_FILLER_RE.match(text):
        return False, "filler_only"
    low = text.lower().strip()
    if low in _HALLUCINATIONS:
        return False, "hallucination_artifact"
    if float(getattr(transcript, "duration_s", 0.0) or 0.0) < cfg.min_duration_s:
        return False, "duration_too_short"
    if float(getattr(transcript, "no_speech_prob", 0.0) or 0.0) > cfg.max_no_speech_prob:
        return False, "high_no_speech_prob"
    if float(getattr(transcript, "confidence", 0.0) or 0.0) < cfg.min_confidence:
        return False, "low_confidence"
    return True, "ok"


# Spellings Whisper commonly produces for "Eche" that are not real words on their own.
FUZZY_WAKE_FORMS: tuple[str, ...] = (
    "eche",
    "eshe",
    "eshay",
    "etche",
    "etch",
    "etchy",
    "etchi",
    "echee",
    "echey",
    "ecchi",
    "ehche",
    "eschi",
    "esche",
    "eichi",
    "aichi",
)
# Real English words that sound close but are ordinary speech; never count these alone.
_FUZZY_EXCLUDED = frozenset({"each", "edge", "itch", "etch"})

# Spellings Whisper writes for "Eche" (pronounced "ecchi", EH-chee) that are also
# ordinary words or other names. They count only as a direct address: at the
# start of the utterance (optionally after a greeting like "hey"), right after a
# greeting, or set off by commas / ending the utterance after a comma.
ADDRESS_ONLY_ALIASES: frozenset[str] = frozenset(
    {
        "ecchi",
        "echi",
        "etchi",
        "etchy",
        "edgy",
        "edgey",
        "eggy",
        "eddy",
        "eddie",
        "echy",
        "eachy",
        "itchy",
        "edgie",
        "eggie",
        "eji",
    }
)
_GREETINGS = frozenset({"hey", "hi", "hello", "yo", "ok", "okay"})
# Other people's names: count only when clearly a vocative (comma, greeting, or alone),
# not merely first ("Eddie Vedder is playing").
_VOCATIVE_ONLY = frozenset({"eddy", "eddie"})
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[,.;:!?]")


# Further Whisper spellings of "Eche". These count only as a direct address.
# "echee" and other older plain aliases keep their existing behavior.
# "ashy" is a common word and is deliberately not an alias.
NEW_WHISPER_ALIASES: frozenset[str] = frozenset(
    {
        "eshii",
        "eshi",
        "eshy",
        "eshie",
        "eshee",
        "eechee",
        "eechi",
        "etchee",
        "etchie",
        "ehchi",
        "ehchee",
        "ecchie",
    }
)
# Ordinary words and other people's names retain their stricter existing rules.
_STRICT_ADDRESS_ALIASES = frozenset(
    {"edgy", "edgey", "itchy", "eggy", "edgie", "eggie", "eddy", "eddie", "etchy"}
)
_ADDRESS_FUZZY_EXCLUDED = frozenset(
    {
        "ashy", "ashes", "asher", "ashley",
        "ache", "aches", "ached", "achy", "aching", "achey",
        "each", "edge", "edges", "edged", "edger", "edgier",
        "etch", "etches", "etched", "etching",
        "echo", "echoes", "echos",
        "eggs", "aggy", "aggie", "egged", "egger",
        "echt", "eched", "eches", "elchee",
        "arches", "archy", "arched",
    }
    | _STRICT_ADDRESS_ALIASES
)
_ADDRESS_FUZZY_CORE_RE = re.compile(r"tch|ch|sh|dg|gg")
_ADDRESS_FUZZY_TARGETS = (
    "echi", "echy", "echee", "ecchi", "eshi", "eshy", "eshii", "eshie", "etchi",
)
_ADDRESS_PHONETIC_RE = re.compile(
    r"(?:e|ee|eh|a)(?:tch|cch|ch|sh|sch|dg|gg)(?:i|ii|y|e|ee|ie|ey|yi)"
)
_SENTENCE_ENDS = frozenset(".!?:;")
_THIRD_PERSON_BEFORE_NAME = frozenset(
    {
        "about", "to", "with", "from", "by", "than", "of", "like",
        "called", "calls", "calling", "named", "names", "naming",
        "ask", "asked", "asks", "asking", "told", "tells", "telling",
        "saw", "sees", "seen", "met", "meet", "meets",
        "is", "was", "it's", "that's", "its",
    }
)


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _sounds_like_eche(word: str) -> bool:
    if word in _FUZZY_EXCLUDED or len(word) < 3 or len(word) > 6:
        return False
    if word in FUZZY_WAKE_FORMS:
        return True
    # One edit away from "eche" or "echo", and starts with a vowel sound like the name.
    if word[0] not in "eai":
        return False
    return _edit_distance(word, "eche") <= 1 or _edit_distance(word, "echo") <= 1


def _is_direct_address(tokens: list[str], i: int) -> bool:
    """True when tokens[i] is used as a vocative (calling someone by name)."""
    prev = tokens[i - 1] if i > 0 else None
    nxt = tokens[i + 1] if i + 1 < len(tokens) else None
    # Start of the utterance, or start after a greeting / filler ("hey edgy").
    if prev is None:
        if tokens[i] in _VOCATIVE_ONLY:
            after = tokens[i + 2] if i + 2 < len(tokens) else None
            if nxt is None or nxt in ",?!.":
                return True
            # "eddy are you there": a pronoun right after the name.
            return nxt in {"are", "can", "do", "did", "will", "would", "could", "you"} or after in {","}
        return True
    if prev in _GREETINGS and (i == 1 or tokens[i - 2] in ",.;:!?"):
        return True
    # ", edgy," / ", edgy?" / ", edgy" at the end.
    if prev in ",.;:!?":
        if nxt is None or nxt in ",.;:!?":
            return True
        return False
    # "edgy, are you there?"
    if nxt == ",":
        return True
    return False


def _fuzzy_address_name(word: str) -> bool:
    """Additional close spellings, accepted only when used as a direct address."""
    if not 4 <= len(word) <= 6 or word[0] not in "ea":
        return False
    if word in _ADDRESS_FUZZY_EXCLUDED or word[-1] not in "eiy":
        return False
    if not _ADDRESS_FUZZY_CORE_RE.search(word):
        return False
    if _ADDRESS_PHONETIC_RE.fullmatch(word):
        return True
    return any(_edit_distance(word, target) <= 1 for target in _ADDRESS_FUZZY_TARGETS)


def _third_person_ending(tokens: list[str], i: int) -> bool:
    """True for statements about the bot ending in its name, e.g. "she called you Eshii"."""
    begin = i
    while begin > 0 and tokens[begin - 1] not in _SENTENCE_ENDS:
        begin -= 1
    before = tokens[begin:i]
    prev = before[-1]
    if prev in _THIRD_PERSON_BEFORE_NAME:
        return True
    # "she called you Eshii", "they named him Eshii"
    if len(before) >= 2 and prev in {"you", "me", "him", "her", "them", "us"}:
        if before[-2] in {"call", "called", "calls", "calling", "name", "named", "names"}:
            return True
    return False


def _is_sentence_boundary_address(tokens: list[str], i: int) -> bool:
    """Additional direct-address positions: the start or end of any sentence."""
    prev = tokens[i - 1] if i > 0 else None
    nxt = tokens[i + 1] if i + 1 < len(tokens) else None
    if prev is None or prev in _SENTENCE_ENDS:
        return True
    # "hey, Eshii play some music"
    if prev == "," and i >= 2 and tokens[i - 2] in _GREETINGS:
        if i == 2 or tokens[i - 3] in _SENTENCE_ENDS:
            return True
    # A greeting inside a sentence: "what the hell hey Eshii"
    if prev in {"hey", "hi", "hello", "yo"}:
        return True
    if nxt is None or nxt in _SENTENCE_ENDS:
        # A comma or sentence boundary before the name is already handled.
        if prev not in ",.;:!?":
            return not _third_person_ending(tokens, i)
    return False


# Whisper sometimes transcribes "Ecchi" as "Actually" while music is playing.
# Only a leading "Actually" immediately followed by a command or a question
# directed at the bot counts; ordinary conversational uses do not.
_ACTUALLY_REQUESTS = (
    r"play|skip|next|pause|resume|stop\s+the\s+music|queue|search|look\s+up|google|"
    r"check|kick|ban|mute|timeout|show|draw|make|"
    r"can\s+you|could\s+you|will\s+you|would\s+you|are\s+you|do\s+you|did\s+you|"
    r"why\s+are\s+you|what\s+can\s+you|what\s+tools|tell\s+me|say|"
    r"what(?:['\u2019]s|\s+is)"
)
_LEADING_ACTUALLY_RE = re.compile(
    r"(?:\A|(?<=[.!?;:,\u2026\u2013\u2014\r\n]))"
    r"\s*[\"\u201c\u2018'(]*\s*"
    r"(?P<name>actually)"
    r"(?:\s*,\s*|\s+)"
    r"(?:" + _ACTUALLY_REQUESTS + r")(?![\w'\u2019-])",
    re.I,
)


def leading_actually_spans(text: str) -> list[tuple[int, int]]:
    """Spans of leading "Actually" words that stand in for Eche's name."""
    if not is_default_eche_name():
        return []
    if not text or "actually" not in text.lower():
        return []
    return [m.span("name") for m in _LEADING_ACTUALLY_RE.finditer(text)]


# Next segment from the same speaker after a segment containing only the name.
BARE_NAME_WINDOW_S = 8.0

_NOT_WAKE_WORDS = frozenset({"each", "etc", "itch", "ash", "echo", "echoes", "echos"})
_EXTENDED_NAME_EXCLUDED = _NOT_WAKE_WORDS | frozenset(
    {"ach", "ache", "aches", "achy", "ashy", "att", "atte", "atty", "eddie", "eddy"}
)
_EXTENDED_EXPLICIT = frozenset(
    {"ech", "etch", "etchy", "ettie", "etty", "echi", "echeh", "echeheh", "eshay"}
)
# 3-7 letters starting with e/a, with a ch/tch/sh/tt core and an optional
# ending or trailing laughter ("Echeheh").
_EXTENDED_PHONETIC_RE = re.compile(
    r"(?:e|a|eh|ee)"
    r"(?:tch|cch|ch|sh|tt)"
    r"(?:y|i|ii|ie|ee|e|ey|ay)?"
    r"(?:h|he|(?:heh)+|(?:eh)+)?"
)
_INTERNAL_PUNCT_TOKEN_RE = re.compile(
    r"(?<![\w'\u2019])[A-Za-z]+(?:[.\-_,:;!?\u2026/]+[A-Za-z]+)+(?![\w'\u2019])"
)


def _extended_phonetic_name(word: str) -> bool:
    if word in _EXTENDED_NAME_EXCLUDED:
        return False
    if word in _EXTENDED_EXPLICIT:
        return True
    return 3 <= len(word) <= 7 and bool(_EXTENDED_PHONETIC_RE.fullmatch(word))


def _known_name(word: str) -> bool:
    if not word or word in _NOT_WAKE_WORDS:
        return False
    return (
        word in DEFAULT_ALIASES
        or word in ADDRESS_ONLY_ALIASES
        or word in NEW_WHISPER_ALIASES
        or _extended_phonetic_name(word)
        or (word not in _FUZZY_EXCLUDED and _sounds_like_eche(word))
        or _fuzzy_address_name(word)
    )


def normalize_wake_tokens(text: str) -> str:
    """Join punctuation inside a transcribed name, e.g. "Etch.y" -> "Etchy"."""
    if not is_default_eche_name():
        return text or ""

    def join(m: re.Match) -> str:
        raw = m.group(0)
        joined = re.sub(r"[^A-Za-z]", "", raw)
        return joined if _known_name(joined.lower()) else raw

    return _INTERNAL_PUNCT_TOKEN_RE.sub(join, text or "")


def _use_extended_address(word: str) -> bool:
    """Whether this word uses the extended direct-address matcher."""
    if word in {"ech", "etch", "etchy", "ettie", "etty"}:
        return True
    if word in _STRICT_ADDRESS_ALIASES or word in ADDRESS_ONLY_ALIASES:
        return False
    if not _extended_phonetic_name(word):
        return False
    # Preserve existing plain and fuzzy aliases that already match anywhere.
    if word in DEFAULT_ALIASES:
        return False
    if word not in _FUZZY_EXCLUDED and _sounds_like_eche(word):
        return False
    return True


def _extended_direct_address(tokens: list[str], i: int) -> bool:
    return _is_direct_address(tokens, i) or _is_sentence_boundary_address(tokens, i)


def is_bare_wake_name(text: str, aliases: tuple[str, ...] = DEFAULT_ALIASES) -> bool:
    """True when a segment consists only of the bot's name or an active extra wake name."""
    use_eche = is_default_eche_name() and (aliases is DEFAULT_ALIASES or aliases is None)
    raw = text or ""
    normalized = normalize_text(normalize_wake_tokens(raw) if use_eche else raw).lower()
    if not normalized:
        return False
    word = normalized.replace("\u2019", "'").strip(" \t\"'\u201c\u201d\u2018\u2019.,;:!?()[]{}*-\u2026\u2013\u2014")
    if not word:
        return False
    if not use_eche:
        bot_low = get_bot_name().strip().lower()
        extra_set = {e.lower() for e in get_extra_names()}
        if word == bot_low or word in extra_set:
            return True
        if not any(ch.isspace() for ch in word) and word.isalpha():
            if _is_custom_bot_name_word(word, bot_low):
                return True
            if aliases is not None and aliases is not DEFAULT_ALIASES:
                plain = {a.strip().lower() for a in aliases if a and a.strip()}
                if word in plain:
                    return True
        return False
    if any(ch.isspace() for ch in word):
        # Whisper sometimes splits "Echelon" ("Etch a lon!").
        if word in {e.lower() for e in get_extra_names() if " " in e}:
            return True
        return bool(_SPLIT_ECHELON_RE.fullmatch(word)) and is_addressed_to_bot(text, aliases)
    plain = {a.strip().lower() for a in (aliases or ()) if a and a.strip()}
    if word in plain:
        return is_addressed_to_bot(word, aliases)
    if word.isalpha() and (_known_name(word) or _is_nickname_wake(word)) and is_addressed_to_bot(word, aliases):
        return True
    # Whisper sometimes splits "Echelon" ("Etch-a-lon!", "Etch a lon!").
    # The whole segment is still only the name.
    return bool(_SPLIT_ECHELON_RE.fullmatch(word)) and is_addressed_to_bot(text, aliases)


# "Echelon" broken up by Whisper: Etch-a-lon, Etch a lon, Etch-a-long, Etch-a-lot.
_SPLIT_ECHELON_RE = re.compile(
    r"(?:etch|ech|eche|esh|esch)[\s.\-_,]*a[\s.\-_,]*(?:lon|long|lawn|lot|lan)"
)


def _is_custom_bot_name_word(word: str, bot_name_low: str | None = None) -> bool:
    """Match a configured non-Eche single-word bot name (with 1-edit fuzzy only for len >= 5)."""
    target = (get_bot_name().strip().lower() if bot_name_low is None else bot_name_low)
    if not target or " " in target or not word or not word.isalpha():
        return False
    if word == target:
        return True
    if len(target) >= 5 and target.isalpha():
        if word == target + "s":
            return False
        if abs(len(word) - len(target)) <= 1 and _edit_distance(word, target) <= 1:
            return True
    return False


def _extra_single_words() -> frozenset[str]:
    return frozenset(
        e.lower() for e in get_extra_names() if e and " " not in e
    )


def _multiword_phrases(*, include_primary: bool) -> list[list[str]]:
    phrases: list[list[str]] = []
    if include_primary:
        primary = get_bot_name().strip().lower()
        if " " in primary:
            words = [w for w in _WORD_RE.findall(primary) if w.isalpha()]
            if len(words) >= 2:
                phrases.append(words)
    for extra in get_extra_names():
        low = extra.strip().lower()
        if " " in low:
            words = [w for w in _WORD_RE.findall(low) if w.isalpha()]
            if len(words) >= 2:
                phrases.append(words)
    return phrases


def extended_wake_spans(text: str) -> list[tuple[int, int]]:
    """Spans of wake names in direct-address positions, for music/tool gating."""
    raw = text or ""
    lower = raw.lower().replace("\u2019", "'")
    if len(lower) != len(raw):
        return []
    use_eche = is_default_eche_name()
    tokens: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0

    def add_plain(segment: str, offset: int) -> None:
        for m in _WORD_RE.finditer(segment):
            tokens.append(m.group(0))
            spans.append((offset + m.start(), offset + m.end()))

    if use_eche:
        for m in _INTERNAL_PUNCT_TOKEN_RE.finditer(lower):
            joined = re.sub(r"[^a-z]", "", m.group(0))
            if _known_name(joined):
                add_plain(lower[pos:m.start()], pos)
                tokens.append(joined)
                spans.append(m.span())
                pos = m.end()
    add_plain(lower[pos:], pos)

    out: list[tuple[int, int]] = []
    multi = _multiword_phrases(include_primary=not use_eche)
    bot_low = get_bot_name().strip().lower()

    i = 0
    while i < len(tokens):
        matched_multi = 0
        for phrase in multi:
            n = len(phrase)
            if tokens[i:i + n] == phrase and _nickname_direct_address_span(tokens, i, i + n):
                out.append((spans[i][0], spans[i + n - 1][1]))
                matched_multi = n
                break
        if matched_multi:
            i += matched_multi
            continue

        tok = tokens[i]
        if not tok.isalpha():
            i += 1
            continue

        if not use_eche:
            if _is_custom_bot_name_word(tok, bot_low) or _is_nickname_wake(tok):
                if _nickname_direct_address(tokens, i):
                    out.append(spans[i])
            i += 1
            continue

        if tok in _NOT_WAKE_WORDS:
            i += 1
            continue
        if tok == "etch" and tokens[i + 1:i + 3] == ["a", "sketch"]:
            i += 1
            continue
        if _is_nickname_wake(tok):
            if _nickname_direct_address(tokens, i):
                out.append(spans[i])
            i += 1
            continue
        joined_punctuation = not raw[spans[i][0]:spans[i][1]].isalpha()
        if _use_extended_address(tok) or (
            joined_punctuation and _known_name(tok) and tok not in _VOCATIVE_ONLY
        ):
            if tok in _STRICT_ADDRESS_ALIASES and tok != "etchy":
                matched = _is_direct_address(tokens, i)
            else:
                matched = _extended_direct_address(tokens, i)
            if matched:
                out.append(spans[i])
        i += 1
    return out


# Eche-only "Echelon" spellings and exclusions (active only when bot name is Eche).
_ECHELON_WAKE_WORDS = frozenset({"echelon", "echelin", "eschelon", "echolon"})
_ECHELON_EXCLUDED = frozenset({"echelons", "echeloned", "echelle", "achelons"})
# Kept for reference / backwards compatibility.
_NICKNAME_WAKE_WORDS = frozenset({"bot", "robot"}) | _ECHELON_WAKE_WORDS
_NICKNAME_PREVIOUS = frozenset(
    """
    a an the this that these those my your his her its our their some any every each
    another other no one two three whose which
    music discord ai chat chatting trading voice spam assistant virtual dj
    stupid dumb annoying broken useless silly
    and or nor as of about to with from by than for in on into at
    is was are were be been being am i'm it's that's its
    like likes liked love loves loved hate hates hated
    use uses used using have has had got get
    make made makes build built create created add added
    called calls call calling named name names asked asks ask told tells telling
    saw see seen met
    """.split()
)
_NICKNAME_FOLLOWING = frozenset(
    """
    is was are were isn't wasn't aren't weren't has had hasn't hadn't
    seems seemed looks looked sounds sounded said says thinks thought knows
    likes liked wants wanted needs needed uses used works worked broke broken
    account accounts owner owners detection spam and or itself himself herself
    doesn't didn't just already always never also
    """.split()
)


def _is_echelon_wake(word: str) -> bool:
    if word in _ECHELON_WAKE_WORDS:
        return True
    if word.startswith("e") and 6 <= len(word) <= 8 and word not in _ECHELON_EXCLUDED:
        return _edit_distance(word, "echelon") <= 1
    return False


def _is_nickname_wake(word: str) -> bool:
    if not word:
        return False
    low = word.lower()
    if low in _extra_single_words():
        return True
    if is_default_eche_name() and _is_echelon_wake(low):
        return True
    return False


def is_trailing_wake_name(phrase: str) -> bool:
    """True if phrase (from a wake span at the end of a clause) can be moved to the front."""
    low = " ".join((phrase or "").strip().lower().split())
    if not low:
        return False
    if _is_nickname_wake(low):
        return True
    if low in {e.lower() for e in get_extra_names()}:
        return True
    if not is_default_eche_name():
        bot_low = get_bot_name().strip().lower()
        if low == bot_low or _is_custom_bot_name_word(low, bot_low):
            return True
    return False


def _nickname_direct_address_span(tokens: list[str], start: int, end: int) -> bool:
    """Direct-address check for tokens[start:end] (not a third-person mention)."""
    prev = tokens[start - 1] if start > 0 else None
    nxt = tokens[end] if end < len(tokens) else None
    after = tokens[end + 1] if end + 1 < len(tokens) else None

    if prev is not None:
        if prev in _NICKNAME_PREVIOUS or prev.endswith("'s"):
            return False
    if nxt in _NICKNAME_FOLLOWING:
        return False
    if nxt in {"does", "did", "can", "could", "will", "would", "should"}:
        if after not in {
            "you", "your", "we", "i", "this", "that", "these", "those", "it",
            "the", "there", "anyone", "anybody", "someone", "people",
        }:
            return False
        if nxt == "did" and after in {"this", "that", "it"}:
            return False

    punctuation = ",.;:!?"
    if prev is None or prev in ".!?;:":
        return True
    if prev == ",":
        return True
    if prev in _GREETINGS:
        return True
    if nxt is None or nxt in ".!?;:":
        return not _third_person_ending(tokens, start)
    if nxt == ",":
        return prev not in punctuation
    return False


def _nickname_direct_address(tokens: list[str], i: int) -> bool:
    """Extra wake words and custom bot names count only as a direct address."""
    return _nickname_direct_address_span(tokens, i, i + 1)


def is_addressed_to_bot(
    text: str, aliases: tuple[str, ...] = DEFAULT_ALIASES
) -> bool:
    """True when the utterance addresses the bot by name (case-insensitive word match).

    When the configured bot name is "Eche", accepts Eche's Whisper spellings,
    leading "Actually" commands, and "Echelon" automatically. For any other
    configured name, those Eche-specific flags switch off and generic direct-
    address matching (plus 1-edit fuzzy for names of 5+ letters) applies.
    Extra wake names from bot_extra_names apply in direct-address positions.
    """
    use_eche = is_default_eche_name() and (aliases is DEFAULT_ALIASES or aliases is None)
    raw = text or ""
    clean = normalize_text(normalize_wake_tokens(raw) if use_eche else raw).lower().replace("\u2019", "'")
    if not clean:
        return False

    tokens = _WORD_RE.findall(clean)

    # Check multi-word configured name (when non-Eche) and multi-word extra names.
    multi = _multiword_phrases(include_primary=not use_eche)
    for phrase in multi:
        n = len(phrase)
        for i in range(0, len(tokens) - n + 1):
            if tokens[i:i + n] == phrase and _nickname_direct_address_span(tokens, i, i + n):
                return True

    if not use_eche:
        bot_low = get_bot_name().strip().lower()
        # Explicit caller-supplied aliases (outside default) still work as whole-word matches.
        if aliases is not None and aliases is not DEFAULT_ALIASES:
            for alias in {a.strip().lower() for a in aliases if a and a.strip()}:
                if re.search(rf"(?:^|\b){re.escape(alias)}(?:\b|$)", clean):
                    return True
        for i, tok in enumerate(tokens):
            if not tok.isalpha():
                continue
            if _is_custom_bot_name_word(tok, bot_low) or _is_nickname_wake(tok):
                if _nickname_direct_address(tokens, i):
                    return True
        return False

    if leading_actually_spans(raw):
        return True
    plain_aliases = {a.strip().lower() for a in (aliases or ()) if a and a.strip()}
    plain_aliases -= ADDRESS_ONLY_ALIASES
    plain_aliases = {a for a in plain_aliases if not _is_nickname_wake(a)}
    for alias in plain_aliases:
        if re.search(rf"(?:^|\b){re.escape(alias)}(?:\b|$)", clean):
            return True
    for i, tok in enumerate(tokens):
        if not tok.isalpha() or tok in _NOT_WAKE_WORDS:
            continue
        if _is_nickname_wake(tok):
            if _nickname_direct_address(tokens, i):
                return True
            continue
        if _use_extended_address(tok):
            if tok == "etch" and tokens[i + 1:i + 3] == ["a", "sketch"]:
                continue
            if _extended_direct_address(tokens, i):
                return True
            continue
        address_only = tok in ADDRESS_ONLY_ALIASES
        fuzzy = (
            not address_only
            and tok not in _FUZZY_EXCLUDED
            and _sounds_like_eche(tok)
        )
        if not (address_only or fuzzy):
            if tok in NEW_WHISPER_ALIASES or _fuzzy_address_name(tok):
                if _is_direct_address(tokens, i) or _is_sentence_boundary_address(tokens, i):
                    return True
            continue
        if address_only or tok in ADDRESS_ONLY_ALIASES:
            if _is_direct_address(tokens, i):
                return True
            if tok not in _STRICT_ADDRESS_ALIASES and _is_sentence_boundary_address(tokens, i):
                return True
            continue
        # Fuzzy spellings that are not ordinary words still match anywhere,
        # except ones now treated as address-only.
        return True
    return False


def is_stop_command(text: str, addressed: bool) -> bool:
    """True when the speaker explicitly asks Eche to stop speaking."""
    if not addressed:
        return False
    clean = normalize_text(text)
    if not clean or len(clean) > 64:
        return False
    return bool(_STOP_PHRASE_RE.search(clean))


class TurnCoordinator:
    """Coordinates chaotic VC speech into clean, non-spammy, single-flight turns."""

    def __init__(
        self,
        config: TurnConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or TurnConfig()
        self._clock = clock
        self._in_flight: bool = False
        self._pending: list[Utterance] = []
        self._last_pending_ts: float | None = None
        self._last_reply_ts: float | None = None
        self._last_reply_speaker_id: int | None = None
        self._reply_times: deque[float] = deque()
        self._active_speakers: dict[int, float] = {}
        self._bare_name_at: dict[int, float] = {}
        # Utterances of the turn being answered right now, and whether that
        # turn's reply has started playing. A bare name answered before the
        # speaker's command arrives is replaced by the command.
        self._in_flight_utterances: tuple[Utterance, ...] = ()
        self._in_flight_spoken = False
        # True when pending speech was queued while a reply was in flight.
        self._pending_waited_for_reply = False

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def update_config(
        self,
        *,
        addressing: AddressingMode | None = None,
        barge_in: BargeInMode | None = None,
    ) -> None:
        self.config = TurnConfig(
            addressing=addressing or self.config.addressing,
            barge_in=barge_in or self.config.barge_in,
            aliases=self.config.aliases,
            min_confidence=self.config.min_confidence,
            max_no_speech_prob=self.config.max_no_speech_prob,
            min_duration_s=self.config.min_duration_s,
            min_chars=self.config.min_chars,
            barge_in_min_confidence=self.config.barge_in_min_confidence,
            barge_in_min_chars=self.config.barge_in_min_chars,
            debounce_s=self.config.debounce_s,
            min_reply_interval_s=self.config.min_reply_interval_s,
            max_replies_per_minute=self.config.max_replies_per_minute,
            solo_window_s=self.config.solo_window_s,
            followup_window_s=self.config.followup_window_s,
            max_pending=self.config.max_pending,
        )

    def _prune_speakers(self, now: float) -> None:
        cutoff = now - self.config.solo_window_s
        stale = [uid for uid, ts in self._active_speakers.items() if ts < cutoff]
        for uid in stale:
            self._active_speakers.pop(uid, None)

    def _prune_reply_times(self, now: float) -> None:
        cutoff = now - 60.0
        while self._reply_times and self._reply_times[0] < cutoff:
            self._reply_times.popleft()

    def _rate_limited(self, now: float) -> bool:
        self._prune_reply_times(now)
        if (
            self._last_reply_ts is not None
            and (now - self._last_reply_ts) < self.config.min_reply_interval_s
        ):
            return True
        if len(self._reply_times) >= self.config.max_replies_per_minute:
            return True
        return False

    def _passes_addressing(self, utt: Utterance, now: float) -> bool:
        mode = self.config.addressing
        if mode == "always":
            return True
        if utt.addressed:
            return True
        if mode == "name":
            return False
        # mode == "auto": respond in 1-on-1 VC or short follow-up after bot spoke
        self._prune_speakers(now)
        if len(self._active_speakers) <= 1:
            return True
        if (
            self._last_reply_ts is not None
            and (now - self._last_reply_ts) <= self.config.followup_window_s
            and self._last_reply_speaker_id == utt.speaker_id
        ):
            return True
        return False

    def _allows_barge_in(self, utt: Utterance) -> bool:
        policy = self.config.barge_in
        if policy == "never":
            return False
        if utt.is_stop:
            return True
        if policy == "always":
            return utt.confidence >= self.config.min_confidence
        # policy == "addressed_clear"
        if not utt.addressed:
            return False
        if utt.confidence < self.config.barge_in_min_confidence:
            return False
        if len(utt.text) < self.config.barge_in_min_chars:
            return False
        return True

    def on_transcript(
        self,
        speaker_id: int,
        speaker_name: str,
        transcript: Transcript,
        *,
        now: float | None = None,
    ) -> TurnDecision:
        """Process one transcribed speaker utterance."""
        ts = self._clock() if now is None else float(now)
        ok, reason = is_intelligible_transcript(transcript, self.config)
        if not ok:
            return TurnDecision(action="ignore", reason=reason)

        text = normalize_text(transcript.text)
        addressed = is_addressed_to_bot(text, self.config.aliases)
        sid = int(speaker_id)
        named_at = self._bare_name_at.pop(sid, None)
        followup = False
        if is_bare_wake_name(text, self.config.aliases):
            self._bare_name_at[sid] = ts
        elif named_at is not None and 0 <= ts - named_at <= BARE_NAME_WINDOW_S:
            followup = not addressed
            addressed = True
        stop_cmd = is_stop_command(text, addressed)
        utt = Utterance(
            speaker_id=int(speaker_id),
            speaker_name=str(speaker_name or speaker_id),
            text=text,
            confidence=float(transcript.confidence),
            no_speech_prob=float(transcript.no_speech_prob),
            duration_s=float(transcript.duration_s),
            ts=ts,
            addressed=addressed,
            is_stop=stop_cmd,
            followup_to_name=followup,
        )

        self._active_speakers[utt.speaker_id] = ts
        self._prune_speakers(ts)

        if self._in_flight:
            if utt.is_stop and self._allows_barge_in(utt):
                self._pending.clear()
                self._last_pending_ts = None
                self._pending_waited_for_reply = False
                return TurnDecision(
                    action="stop_only",
                    utterances=(utt,),
                    reason="explicit_stop",
                )
            if self._allows_barge_in(utt):
                # Merge any queued utterances plus this clear barge-in utterance.
                merged = tuple(self._pending) + (utt,)
                self._pending.clear()
                self._last_pending_ts = None
                self._pending_waited_for_reply = False
                return TurnDecision(
                    action="barge_in",
                    utterances=merged,
                    reason="barge_in_triggered",
                )
            if followup and self._bare_name_reply_unspoken(utt):
                # The bare name was answered before the command arrived.
                # Replace that reply with the command instead of queueing it
                # behind the reply (where it waited, or lost the name link).
                self._pending_waited_for_reply = False
                return TurnDecision(
                    action="barge_in",
                    utterances=(utt,),
                    reason="bare_name_followup",
                )

            # Do NOT cancel in-flight generation; keep utterance for context / next turn.
            self._append_pending(utt, ts)
            self._pending_waited_for_reply = True
            return TurnDecision(
                action="buffer",
                utterances=(utt,),
                reason="in_flight_queued",
            )

        # Idle (no in-flight generation): stop command alone doesn't need a reply.
        if utt.is_stop:
            return TurnDecision(action="ignore", utterances=(utt,), reason="idle_stop")

        self._append_pending(utt, ts)
        if not self._pending_should_respond(ts):
            return TurnDecision(
                action="ignore",
                utterances=(utt,),
                reason="not_addressed",
            )

        if self.config.debounce_s <= 0.0:
            return self.flush_ready(now=ts)

        return TurnDecision(
            action="buffer",
            utterances=(utt,),
            reason="debouncing",
        )

    def _append_pending(self, utt: Utterance, ts: float) -> None:
        self._pending.append(utt)
        if len(self._pending) > self.config.max_pending:
            del self._pending[: len(self._pending) - self.config.max_pending]
        self._last_pending_ts = ts

    def _pending_should_respond(self, now: float) -> bool:
        return any(self._passes_addressing(u, now) for u in self._pending)

    def flush_ready(self, *, now: float | None = None, ignore_debounce: bool = False) -> TurnDecision:
        """Check whether buffered utterances are ready to trigger a single generation.

        ``ignore_debounce`` is for the addressed fast path: the caller has already
        waited for the addressed speaker, so other speakers' newer chatter must
        not keep resetting the debounce.
        """
        ts = self._clock() if now is None else float(now)
        if self._in_flight:
            return TurnDecision(action="ignore", reason="already_in_flight")
        if not self._pending or self._last_pending_ts is None:
            return TurnDecision(action="ignore", reason="empty")
        if not ignore_debounce and (ts - self._last_pending_ts) < self.config.debounce_s:
            return TurnDecision(action="buffer", reason="debouncing")
        if not self._pending_should_respond(ts):
            # Keep utterances out of pending once debounce settles so old unaddressed
            # chatter doesn't linger forever, while callers already logged them to context.
            self._pending.clear()
            self._last_pending_ts = None
            self._pending_waited_for_reply = False
            return TurnDecision(action="ignore", reason="not_addressed")
        if self._rate_limited(ts) and not self._queued_interval_exempt(ts):
            return TurnDecision(action="buffer", reason="rate_limited")

        batch = tuple(self._pending)
        self._pending.clear()
        self._last_pending_ts = None
        self._pending_waited_for_reply = False
        return TurnDecision(action="respond", utterances=batch, reason="ready")

    def _queued_interval_exempt(self, now: float) -> bool:
        """Speech queued while Eche was replying already waited for that reply.

        Skip the extra min_reply_interval gap for it, but keep the per-minute cap.
        """
        if not self._pending_waited_for_reply:
            return False
        self._prune_reply_times(now)
        return len(self._reply_times) < self.config.max_replies_per_minute

    def _bare_name_reply_unspoken(self, utt: Utterance) -> bool:
        """True when the reply in flight only answers a bare name from this speaker.

        Once that reply has started playing it is left alone; the follow-up is
        queued and answered next, still linked to the name.
        """
        if self._in_flight_spoken or not self._in_flight_utterances:
            return False
        return all(
            u.speaker_id == utt.speaker_id and is_bare_wake_name(u.text, self.config.aliases)
            for u in self._in_flight_utterances
        )

    def note_reply_audio_started(self) -> None:
        """The in-flight reply has started playing."""
        self._in_flight_spoken = True

    def mark_generation_started(
        self,
        *,
        speaker_id: int | None = None,
        now: float | None = None,
        utterances: tuple[Utterance, ...] | None = None,
    ) -> None:
        self._in_flight = True
        self._in_flight_utterances = tuple(utterances or ())
        self._in_flight_spoken = False
        if speaker_id is not None:
            self._last_reply_speaker_id = int(speaker_id)

    def mark_generation_finished(
        self,
        *,
        spoke: bool = True,
        speaker_id: int | None = None,
        now: float | None = None,
    ) -> None:
        ts = self._clock() if now is None else float(now)
        self._in_flight = False
        self._in_flight_utterances = ()
        self._in_flight_spoken = False
        if spoke:
            self._last_reply_ts = ts
            self._reply_times.append(ts)
            self._prune_reply_times(ts)
        if speaker_id is not None:
            self._last_reply_speaker_id = int(speaker_id)

    def reset(self) -> None:
        self._in_flight = False
        self._in_flight_utterances = ()
        self._in_flight_spoken = False
        self._bare_name_at.clear()
        self._pending.clear()
        self._last_pending_ts = None
        self._pending_waited_for_reply = False
