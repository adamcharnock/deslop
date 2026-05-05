"""spaCy pipeline loader and parsed-document container.

The pipeline is loaded lazily on first use and cached for the process lifetime.
Code regions are masked (blanked to whitespace) before the parse so that prose
rules don't see identifiers from code samples — and because mask_code preserves
character offsets, spaCy token positions translate directly to (line, col) in
the original text.
"""
from __future__ import annotations

import functools
import sys
from dataclasses import dataclass

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from deslop.core import LineIndex, mask_code

_MODEL_NAME = "en_core_web_sm"
# We don't use NER; excluding it cuts ~30% off parse time.
_EXCLUDE = ["ner"]


@functools.lru_cache(maxsize=1)
def get_nlp() -> Language:
    try:
        return spacy.load(_MODEL_NAME, exclude=_EXCLUDE)
    except OSError as e:
        # The model wheel should be installed automatically as a dependency.
        # If it's missing anyway, point the user at the explicit fallback.
        sys.stderr.write(
            f"deslop: spaCy English model '{_MODEL_NAME}' is not installed.\n"
            f"Install it with:\n"
            f"    python -m spacy download {_MODEL_NAME}\n"
        )
        raise SystemExit(2) from e


@dataclass
class ParsedDoc:
    """A document plus its spaCy parse and offset utilities.

    `text` is what the user wrote. `masked` is `text` with code regions blanked.
    `doc` is the spaCy parse of `masked`. Token char offsets (`token.idx`) are
    valid against the original `text` because `mask_code` preserves length.
    """
    text: str
    masked: str
    doc: Doc
    line_index: LineIndex


def parse(text: str) -> ParsedDoc:
    masked = mask_code(text)
    doc = get_nlp()(masked)
    return ParsedDoc(text=text, masked=masked, doc=doc, line_index=LineIndex(text))
