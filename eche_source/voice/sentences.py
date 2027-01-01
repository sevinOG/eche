"""Incremental sentence splitting for streamed voice replies."""

from __future__ import annotations

import re

_THINK_OPEN = re.compile(
    r"<(?:think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>", re.I
)
_THINK_CLOSE = re.compile(
    r"</(?:think|thinking|thought|thoughts|reasoning|analysis)>", re.I
)
_TAG = re.compile(r"</?(?:reply|thoughts)>", re.I)
_BOUNDARY = re.compile(r"([.!?…]+)([\"')\]]*)(\s+|$)")
_ABBREV = frozenset(
    {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "jr", "sr", "prof"}
)
# A first chunk with no sentence end yet is spoken early once it reaches a
# clause break past this length, so a long opening sentence does not delay audio.
FIRST_CLAUSE_MIN_CHARS = 60
_CLAUSE = re.compile(r"[,;:]\s+")


class VisibleText:
    """Turns raw streamed model text into speakable text.

    Holds back text while a think block is open, drops think blocks, and
    holds back a trailing partial tag so a tag split across deltas is not spoken.
    ``native`` becomes True if Inkling-style <|...|> sections appear; the caller
    then waits for the full reply and uses the normal finalizer.
    """

    def __init__(self) -> None:
        self.raw = ""
        self._sent = 0  # chars of visible text already returned
        self.native = False

    def feed(self, delta: str) -> str:
        self.raw += delta or ""
        return self._visible_new(final=False)

    def finish(self) -> str:
        return self._visible_new(final=True)

    def _visible(self, final: bool) -> str:
        text = self.raw
        if "<|" in text:
            self.native = True
        # Drop closed think blocks, then cut an unclosed one.
        text = re.sub(
            r"<(think|thinking|thought|thoughts|reasoning|analysis)\b[^>]*>[\s\S]*?</\1>",
            "",
            text,
            flags=re.I,
        )
        opens = list(_THINK_OPEN.finditer(text))
        if opens:
            last = opens[-1]
            if not _THINK_CLOSE.search(text, last.end()):
                text = text[: last.start()]
        text = _TAG.sub("", text)
        if not final:
            # Hold a trailing '<' fragment that may become a tag.
            idx = text.rfind("<")
            if idx != -1 and ">" not in text[idx:] and len(text) - idx < 16:
                text = text[:idx]
        return text

    def _visible_new(self, final: bool) -> str:
        vis = self._visible(final)
        if self.native:
            return ""
        if len(vis) < self._sent:
            # Visible text shrank (e.g. a late closer). Do not repeat.
            self._sent = len(vis)
            return ""
        new = vis[self._sent :]
        self._sent = len(vis)
        return new


class SentenceSplitter:
    """Collects text and returns complete sentences as they finish."""

    def __init__(self, *, early_first_clause: bool = True) -> None:
        self.buf = ""
        self.emitted = 0
        self.early_first_clause = early_first_clause

    def feed(self, text: str) -> list[str]:
        self.buf += text or ""
        out: list[str] = []
        while True:
            cut = self._next_cut(final=False)
            if cut is None:
                break
            piece = self.buf[:cut].strip()
            self.buf = self.buf[cut:]
            if piece:
                out.append(piece)
                self.emitted += 1
        return out

    def finish(self) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._next_cut(final=True)
            if cut is None:
                break
            piece = self.buf[:cut].strip()
            self.buf = self.buf[cut:]
            if piece:
                out.append(piece)
                self.emitted += 1
        rest = self.buf.strip()
        self.buf = ""
        if rest:
            out.append(rest)
            self.emitted += 1
        return out

    def _next_cut(self, final: bool) -> int | None:
        for m in _BOUNDARY.finditer(self.buf):
            end = m.end()
            if m.group(3) == "" and not final:
                # Punctuation at the very end: wait for more text to know it ended.
                continue
            before = self.buf[: m.start()].rstrip()
            word = re.split(r"\s", before)[-1].lower().strip("(\"'") if before else ""
            if m.group(1) == "." and (word in _ABBREV or (len(word) == 1 and word.isalpha())):
                continue
            if m.group(1) == "." and before[-1:].isdigit() and self.buf[end : end + 1].isdigit():
                continue
            return end
        nl = self.buf.find("\n")
        if nl != -1:
            return nl + 1
        if self.early_first_clause and self.emitted == 0 and len(self.buf) >= FIRST_CLAUSE_MIN_CHARS:
            last = None
            for m in _CLAUSE.finditer(self.buf):
                if m.end() >= 20:
                    last = m
            if last is not None and last.end() <= len(self.buf) - 1:
                return last.end()
        return None


def split_sentences(text: str) -> list[str]:
    s = SentenceSplitter(early_first_clause=True)
    return s.feed(text or "") + s.finish()
