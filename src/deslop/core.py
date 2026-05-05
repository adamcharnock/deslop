"""Core data types and shared text helpers."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    rule_id: str
    message: str
    line: int       # 1-indexed
    col: int        # 1-indexed
    severity: str   # "error" | "warning" | "info"
    snippet: str = ""


_FENCED = re.compile(r"(^|\n)(```|~~~)[^\n]*\n.*?\n\2(?=\n|$)", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_TABLE_ROW = re.compile(r"^[ \t]*\|.*\|[ \t]*$", re.MULTILINE)


def mask_code(text: str) -> str:
    """Replace markdown code regions with spaces, preserving offsets and newlines.

    Why offsets are preserved: rules report (line, col) positions against the
    *original* text. Replacing characters one-for-one keeps line breaks intact
    so the offset → (line, col) translation is correct.

    Also blanks markdown table rows: their pipe-delimited content otherwise
    confuses the POS parser (`| SLOP001 | Cliché phrases |` gets tokenised
    into pseudo-noun-piles).
    """
    def blank(m: re.Match[str]) -> str:
        s = m.group(0)
        return "".join(c if c == "\n" else " " for c in s)

    text = _FENCED.sub(blank, text)
    text = _INLINE_CODE.sub(blank, text)
    text = _TABLE_ROW.sub(blank, text)
    return text


class LineIndex:
    """Translate a character offset in a string into 1-indexed (line, col)."""

    def __init__(self, text: str) -> None:
        self._line_starts = [0]
        for i, ch in enumerate(text):
            if ch == "\n":
                self._line_starts.append(i + 1)

    def locate(self, offset: int) -> tuple[int, int]:
        # Binary search for the largest line_start <= offset.
        lo, hi = 0, len(self._line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._line_starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1, offset - self._line_starts[lo] + 1


_BULLET_RE = re.compile(r"^[-*+]\s")
_NUMBERED_RE = re.compile(r"^\d+\.\s")
_TABLE_ROW_RE = re.compile(r"^\|.*\|\s*$")


def split_paragraphs(text: str) -> list[tuple[int, str]]:
    """Return (start_line, paragraph_text) pairs for prose paragraphs.

    A paragraph is a run of non-blank, non-structural lines. Headings, blockquotes,
    bullets, numbered list items, and table rows are treated as structural and break
    paragraphs. Code regions arrive already blanked-out from `mask_code`, so they
    appear as whitespace and don't accidentally merge with surrounding prose.
    """
    paragraphs: list[tuple[int, str]] = []
    current: list[str] = []
    start_lineno = 1
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        is_structural = (
            line == ""
            or line.startswith("#")
            or line.startswith(">")
            or _BULLET_RE.match(line) is not None
            or _NUMBERED_RE.match(line) is not None
            or _TABLE_ROW_RE.match(line) is not None
        )
        if is_structural:
            if current:
                paragraphs.append((start_lineno, " ".join(current)))
                current = []
        else:
            if not current:
                start_lineno = lineno
            current.append(line)
    if current:
        paragraphs.append((start_lineno, " ".join(current)))
    return paragraphs


_VOWELS = set("aeiouy")
_NON_ALPHA = re.compile(r"[^a-z]")


def count_syllables(word: str) -> int:
    """Vowel-group syllable estimate with silent-e adjustment.

    Good enough for relative ranking in Flesch — the formula is robust to small
    miscounts and we use it to compare documents, not to grade-level kids.
    """
    w = _NON_ALPHA.sub("", word.lower())
    if not w:
        return 0
    count = 0
    prev_vowel = False
    for ch in w:
        is_vowel = ch in _VOWELS
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if w.endswith("e") and not w.endswith("le") and count > 1:
        count -= 1
    return max(1, count)


_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_WORD_RE = re.compile(r"[A-Za-z']+")


def flesch_reading_ease(text: str) -> float | None:
    """Standard Flesch formula; returns None when the text is too short to score."""
    sentences = [s for s in _SENT_END.split(text.strip()) if s.strip()]
    words: list[str] = []
    for s in sentences:
        words.extend(_WORD_RE.findall(s))
    if len(sentences) < 2 or len(words) < 30:
        return None
    syllables = sum(count_syllables(w) for w in words)
    if syllables == 0:
        return None
    return 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllables / len(words))


_IGNORE_RE = re.compile(r"deslop:\s*ignore(?:=([A-Z0-9, ]+))?", re.IGNORECASE)


def parse_ignores(text: str) -> dict[int, set[str] | None]:
    """Map line number → ignored rule ids. None means "ignore all rules on this line"."""
    result: dict[int, set[str] | None] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = _IGNORE_RE.search(line)
        if not m:
            continue
        rules = m.group(1)
        if rules is None:
            result[lineno] = None
        else:
            ids = {r.strip().upper() for r in rules.split(",") if r.strip()}
            result[lineno] = ids
    return result


def is_ignored(ignores: dict[int, set[str] | None], line: int, rule_id: str) -> bool:
    if line not in ignores:
        return False
    rules = ignores[line]
    if rules is None:
        return True
    return rule_id in rules
