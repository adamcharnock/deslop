"""All detection rules.

Rules receive a `ParsedDoc` (original text, masked text, spaCy `Doc`, line index)
and the merged config. Each rule yields `Finding` objects.

Some rules use the spaCy parse directly (POS tags, lemmas, dependency labels,
sentence boundaries). Others stay regex-based because they test character-level
or markdown-formatting properties that NLP doesn't help with.
"""
from __future__ import annotations

import re
import statistics
from typing import Callable, Iterable

from spacy.matcher import Matcher
from spacy.tokens import Token

from deslop.core import Finding, count_syllables, split_paragraphs
from deslop.engine import ParsedDoc, get_nlp


# ---------------------------------------------------------------------------
# Rule infrastructure
# ---------------------------------------------------------------------------

RuleFn = Callable[[ParsedDoc, dict], Iterable[Finding]]
RULES: dict[str, dict] = {}


def rule(rule_id: str, description: str, severity: str = "warning"):
    def deco(fn: RuleFn) -> RuleFn:
        RULES[rule_id] = {"description": description, "severity": severity, "fn": fn}
        return fn
    return deco


# ---------------------------------------------------------------------------
# Reference data — phrase / token patterns used by SLOP001, SLOP002, SLOP020
# ---------------------------------------------------------------------------

# Multi-word clichés. Each entry is a list of token specs for spaCy's Matcher.
# Lemma and lowercase matching, optional plurals/inflections expressed with
# alternation, OP="?" for optional tokens.
PHRASE_PATTERNS: list[tuple[str, list[dict]]] = [
    ("in today's <fast-paced> world", [
        {"LOWER": "in"}, {"LOWER": "today"}, {"LOWER": "'s"},
        {"LOWER": {"IN": ["fast", "fast-paced", "digital", "ever-evolving",
                          "competitive", "hyper-connected", "complex", "modern"]}},
        {"LOWER": "-", "OP": "?"},
        {"LOWER": {"IN": ["paced", "evolving", "connected"]}, "OP": "?"},
        {"LOWER": {"IN": ["world", "landscape", "era", "age", "society"]}},
    ]),
    ("in the realm of", [
        {"LOWER": "in"}, {"LOWER": "the"},
        {"LOWER": {"IN": ["realm", "world", "landscape", "annals"]}},
        {"LOWER": "of"},
    ]),
    ("in conclusion / summary / essence", [
        {"LOWER": "in"},
        {"LOWER": {"IN": ["conclusion", "summary", "essence"]}},
    ]),
    ("it's important/worth to note", [
        {"LOWER": {"IN": ["it", "it's"]}},
        {"LOWER": "'s", "OP": "?"},
        {"LOWER": {"IN": ["important", "worth"]}},
        {"LOWER": "to", "OP": "?"},
        {"LEMMA": {"IN": ["note", "noting"]}},
        {"LOWER": "that", "OP": "?"},
    ]),
    ("a testament to", [{"LOWER": "a"}, {"LOWER": "testament"}, {"LOWER": "to"}]),
    ("stands as a testament", [
        {"LEMMA": "stand"}, {"LOWER": "as"}, {"LOWER": "a"}, {"LOWER": "testament"},
    ]),
    ("navigate the complexities of", [
        {"LEMMA": "navigate"}, {"LOWER": "the"}, {"LOWER": "complexities"}, {"LOWER": "of"},
    ]),
    ("a beacon of", [{"LOWER": "a"}, {"LOWER": "beacon"}, {"LOWER": "of"}]),
    ("a tapestry of", [{"LOWER": "a"}, {"LOWER": "tapestry"}, {"LOWER": "of"}]),
    ("a treasure trove of", [
        {"LOWER": "a"}, {"LOWER": "treasure"}, {"LOWER": "trove"}, {"LOWER": "of"},
    ]),
    ("delve into", [
        {"LEMMA": "delve"},
        {"LOWER": {"IN": ["into", "in", "to"]}},
    ]),
    ("deep dive into", [
        {"LOWER": "deep"}, {"LEMMA": "dive"},
        {"LOWER": {"IN": ["into", "in", "to"]}},
    ]),
    ("embark on a journey", [
        {"LEMMA": "embark"}, {"LOWER": "on"},
        {"LOWER": {"IN": ["a", "this", "the", "your"]}},
        {"LOWER": "journey"},
    ]),
    ("pave the way", [{"LEMMA": "pave"}, {"LOWER": "the"}, {"LOWER": "way"}]),
    ("harness the power of", [
        {"LEMMA": "harness"}, {"LOWER": "the"}, {"LOWER": "power"}, {"LOWER": "of"},
    ]),
    ("unlock the (full) potential", [
        {"LEMMA": "unlock"}, {"LOWER": "the"},
        {"LOWER": "full", "OP": "?"}, {"LOWER": "potential"},
    ]),
    ("at the forefront", [{"LOWER": "at"}, {"LOWER": "the"}, {"LOWER": "forefront"}]),
    ("plays a crucial role", [
        {"LEMMA": "play"}, {"LOWER": "a"},
        {"LOWER": {"IN": ["crucial", "pivotal", "vital", "key", "significant"]}},
        {"LOWER": "role"},
    ]),
    ("ever-evolving", [
        {"LOWER": "ever"}, {"LOWER": "-", "OP": "?"},
        {"LOWER": {"IN": ["evolving", "changing", "expanding", "shifting", "growing", "present"]}},
    ]),
    ("left an indelible mark", [
        {"LEMMA": "leave"}, {"LOWER": "an"}, {"LOWER": "indelible"}, {"LOWER": "mark"},
    ]),
    ("the transformative power of", [
        {"LOWER": "the"}, {"LOWER": "transformative"}, {"LOWER": "power"}, {"LOWER": "of"},
    ]),
    ("timeless elegance", [{"LOWER": "timeless"}, {"LOWER": "elegance"}]),
    ("enduring allure", [{"LOWER": "enduring"}, {"LOWER": "allure"}]),
    ("has revolutionized", [
        {"LEMMA": {"IN": ["have", "has"]}},
        {"LEMMA": "revolutionize"},
    ]),
    ("profound impact", [{"LOWER": "profound"}, {"LOWER": "impact"}]),
    ("in the digital/modern age", [
        {"LOWER": "in"}, {"LOWER": "the"},
        {"LOWER": {"IN": ["digital", "modern"]}}, {"LOWER": "age"},
    ]),
    ("master the art of", [
        {"LEMMA": "master"}, {"LOWER": "the"}, {"LOWER": "art"}, {"LOWER": "of"},
    ]),
    ("the art and science of", [
        {"LOWER": "the"}, {"LOWER": "art"}, {"LOWER": "and"}, {"LOWER": "science"}, {"LOWER": "of"},
    ]),
    ("shape the future of", [
        {"LEMMA": "shape"}, {"LOWER": "the"}, {"LOWER": "future"}, {"LOWER": "of"},
    ]),
    ("usher in a new era", [
        {"LEMMA": "usher"}, {"LOWER": "in"},
        {"LOWER": {"IN": ["a", "the"]}}, {"LOWER": "new"},
        {"LOWER": {"IN": ["era", "age", "chapter"]}},
    ]),
    ("when it comes to", [
        {"LOWER": "when"}, {"LOWER": "it"}, {"LEMMA": "come"}, {"LOWER": "to"},
    ]),
    ("needless to say", [{"LOWER": "needless"}, {"LOWER": "to"}, {"LOWER": "say"}]),
    ("when all is said and done", [
        {"LOWER": "when"}, {"LOWER": "all"}, {"LOWER": "is"},
        {"LOWER": "said"}, {"LOWER": "and"}, {"LOWER": "done"},
    ]),
    ("at the end of the day", [
        {"LOWER": "at"}, {"LOWER": "the"}, {"LOWER": "end"},
        {"LOWER": "of"}, {"LOWER": "the"}, {"LOWER": "day"},
    ]),
    ("more than just", [{"LOWER": "more"}, {"LOWER": "than"}, {"LOWER": "just"}]),
    ("more crucial than ever", [
        {"LOWER": "more"}, {"LOWER": "crucial"}, {"LOWER": "than"}, {"LOWER": "ever"},
    ]),
    ("hustle and bustle", [
        {"LOWER": "hustle"}, {"LOWER": "and"}, {"LOWER": "bustle"},
    ]),
    ("diverse / wide array of", [
        {"LOWER": {"IN": ["diverse", "wide"]}},
        {"LOWER": {"IN": ["array", "range"]}},
        {"LOWER": "of"},
    ]),
    ("holistic approach", [{"LOWER": "holistic"}, {"LOWER": "approach"}]),
    ("core principles/components", [
        {"LOWER": "core"},
        {"LOWER": {"IN": ["principles", "components", "tenets"]}},
    ]),
    ("foundational elements", [
        {"LOWER": {"IN": ["foundational", "fundamental"]}},
        {"LOWER": {"IN": ["elements", "principles"]}},
        {"LOWER": "of", "OP": "?"},
    ]),
    ("by leveraging/harnessing/embracing", [
        {"LOWER": "by"},
        {"LEMMA": {"IN": ["leverage", "harness", "embrace"]}},
    ]),
    ("actionable tips/insights", [
        {"LOWER": "actionable"},
        {"LOWER": {"IN": ["tips", "insights", "advice"]}},
    ]),
    ("valuable insights", [
        {"LOWER": {"IN": ["valuable", "actionable"]}}, {"LOWER": "insights"},
    ]),
    ("provide valuable insights", [
        {"LEMMA": "provide"}, {"LOWER": "valuable"}, {"LOWER": "insights"},
    ]),
    ("join us as we", [
        {"LEMMA": "join"}, {"LOWER": "us"}, {"LOWER": "as"}, {"LOWER": "we"},
    ]),
    ("let's dive/delve", [
        {"LOWER": {"IN": ["let", "let's"]}},
        {"LOWER": "'s", "OP": "?"},
        {"LEMMA": {"IN": ["dive", "delve"]}},
    ]),
    ("so go ahead", [{"LOWER": "so"}, {"LEMMA": "go"}, {"LOWER": "ahead"}]),
]

# Single-word AI tells. Lemma-based; spaCy collapses inflections automatically.
TELL_LEMMAS: tuple[str, ...] = (
    "delve", "tapestry", "multifaceted", "elucidate",
)

# Density-flagged words (legitimate vocabulary; only flagged when overused).
# Lemma-based grouping means "leverage / leverages / leveraged / leveraging"
# all collapse into a single bucket without manual enumeration.
OVERUSED_LEMMAS: tuple[str, ...] = (
    "robust", "leverage", "foster", "showcase", "pivotal", "crucial",
    "intricate", "vibrant", "meticulous", "seamless", "underscore",
    "garner", "underpin", "harness", "navigate", "elevate",
)

# Parallelism cliché token patterns for SLOP020.
# The middle-span uses `{"OP": "{1,N}"}` (any tokens, including punctuation)
# because phrases like "not just a tool, but a paradigm" contain commas that
# mustn't break the match.
PARALLELISM_PATTERNS: list[tuple[str, list[dict]]] = [
    ("not just X but Y", [
        {"LOWER": "not"}, {"LOWER": "just"},
        {"OP": "{1,6}"},
        {"LOWER": "but"},
        {"LOWER": "also", "OP": "?"},
    ]),
    ("not only X but also Y", [
        {"LOWER": "not"}, {"LOWER": "only"},
        {"OP": "{1,7}"},
        {"LOWER": "but"},
        {"LOWER": "also", "OP": "?"},
    ]),
    ("X is not just Y but Z", [
        {"LEMMA": "be"},
        {"LOWER": "not"}, {"LOWER": "just"},
        {"OP": "{1,6}"},
        {"LOWER": "but"},
    ]),
    ("it's not X, it's Y", [
        {"LOWER": {"IN": ["it", "it's"]}}, {"LOWER": "'s", "OP": "?"},
        {"LOWER": "not"},
        {"OP": "{1,6}"},
        {"IS_PUNCT": True},
        {"LOWER": {"IN": ["it", "it's"]}}, {"LOWER": "'s", "OP": "?"},
    ]),
    ("despite ... faces", [
        {"LOWER": "despite"},
        {"LOWER": {"IN": ["its", "the"]}},
        {"OP": "{1,12}"},
        {"LEMMA": "face"},
    ]),
]

# Cliché sentence-opening transitions. Checked against the first content token.
CLICHE_OPENERS: frozenset[str] = frozenset({
    "certainly", "moreover", "furthermore", "additionally", "indeed", "notably",
})


# Suffix set for nominalisation detection. Length sanity check applied to skip
# short words (e.g. "lion" ends in "ion" but isn't a nominalisation; "report"
# ends in "ment"-ish but is fine).
NOMINALISATION_SUFFIXES: tuple[str, ...] = (
    "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ization", "isation",
)
NOMINALISATION_MIN_LEN = 7

# Weak verbs whose lemma at sentence root is the canonical AI-prose anchor.
WEAK_VERB_LEMMAS: frozenset[str] = frozenset({"be", "have", "do", "get", "make"})


# ---------------------------------------------------------------------------
# Compiled matchers — built once per process via lru_cache on get_nlp()
# ---------------------------------------------------------------------------


def _build_matchers() -> tuple[Matcher, Matcher, Matcher, dict[int, str], dict[int, str], dict[int, str]]:
    nlp = get_nlp()
    phrase_matcher = Matcher(nlp.vocab)
    parallelism_matcher = Matcher(nlp.vocab)
    tell_matcher = Matcher(nlp.vocab)
    phrase_labels: dict[int, str] = {}
    parallelism_labels: dict[int, str] = {}
    tell_labels: dict[int, str] = {}

    for i, (label, pat) in enumerate(PHRASE_PATTERNS):
        key = nlp.vocab.strings.add(f"PHRASE_{i}")
        phrase_matcher.add(f"PHRASE_{i}", [pat])
        phrase_labels[key] = label

    for i, (label, pat) in enumerate(PARALLELISM_PATTERNS):
        key = nlp.vocab.strings.add(f"PARA_{i}")
        parallelism_matcher.add(f"PARA_{i}", [pat])
        parallelism_labels[key] = label

    for lemma in TELL_LEMMAS:
        key = nlp.vocab.strings.add(f"TELL_{lemma}")
        tell_matcher.add(f"TELL_{lemma}", [[{"LEMMA": lemma}]])
        tell_labels[key] = lemma

    return phrase_matcher, parallelism_matcher, tell_matcher, phrase_labels, parallelism_labels, tell_labels


_matchers_cache: dict | None = None


def _matchers():
    global _matchers_cache
    if _matchers_cache is None:
        pm, parm, tm, pl, parl, tl = _build_matchers()
        _matchers_cache = {
            "phrase": pm,
            "parallelism": parm,
            "tell": tm,
            "phrase_labels": pl,
            "parallelism_labels": parl,
            "tell_labels": tl,
        }
    return _matchers_cache


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _locate(parsed: ParsedDoc, char_offset: int) -> tuple[int, int]:
    return parsed.line_index.locate(char_offset)


def _is_imperative(sent) -> bool:
    """Heuristic: a sentence is imperative if its first content token looks like
    a bare verb that isn't governed by a subject.

    spaCy frequently mistags sentence-initial bare verbs (`Sandbox the call.`
    → PROPN), so we accept VERB, AUX, and PROPN at the first non-punctuation
    position when no nominal subject is present. We deliberately do NOT
    require `is_sent_start` on the head token because markdown headings
    (`## Sandbox the call.`) put `##` at the actual sent_start.
    """
    head = next((t for t in sent if not t.is_punct and not t.is_space), None)
    if head is None:
        return False
    has_nsubj = any(t.dep_ in ("nsubj", "nsubjpass") for t in sent)
    if has_nsubj:
        return False
    if head.pos_ in ("VERB", "AUX"):
        return True
    if head.pos_ == "PROPN" and head.text[:1].isupper():
        return True
    return False


# ---------------------------------------------------------------------------
# Lexical / phrase rules (spaCy-powered)
# ---------------------------------------------------------------------------


@rule("SLOP001", "Cliché AI phrase", severity="warning")
def rule_phrases(parsed: ParsedDoc, _cfg: dict):
    m = _matchers()
    seen: set[tuple[int, int]] = set()
    for match_id, start, end in m["phrase"](parsed.doc):
        # Deduplicate overlapping matches at the same span.
        if (start, end) in seen:
            continue
        seen.add((start, end))
        span = parsed.doc[start:end]
        line, col = _locate(parsed, span.start_char)
        label = m["phrase_labels"].get(match_id, "phrase")
        yield Finding(
            rule_id="SLOP001",
            message=f'cliché phrase "{span.text}" ({label})',
            line=line, col=col, severity="warning",
            snippet=span.text,
        )


@rule("SLOP002", "AI-tell single word", severity="warning")
def rule_tell_words(parsed: ParsedDoc, _cfg: dict):
    m = _matchers()
    for match_id, start, end in m["tell"](parsed.doc):
        token = parsed.doc[start]
        line, col = _locate(parsed, token.idx)
        yield Finding(
            rule_id="SLOP002",
            message=f'"{token.text}" (lemma "{token.lemma_}") is a strong AI tell',
            line=line, col=col, severity="warning",
            snippet=token.text,
        )


@rule("SLOP003", "Overused word density", severity="warning")
def rule_overused_words(parsed: ParsedDoc, cfg: dict):
    threshold = int(cfg.get("overused_word_threshold", 3))
    min_words = int(cfg.get("min_words_for_density", 200))
    word_tokens = [t for t in parsed.doc if t.is_alpha]
    if len(word_tokens) < min_words:
        return
    overused = set(OVERUSED_LEMMAS)
    buckets: dict[str, list[Token]] = {}
    for t in word_tokens:
        if t.lemma_.lower() in overused:
            buckets.setdefault(t.lemma_.lower(), []).append(t)
    for lemma, tokens in buckets.items():
        if len(tokens) >= threshold:
            first = tokens[0]
            line, col = _locate(parsed, first.idx)
            yield Finding(
                rule_id="SLOP003",
                message=f'"{lemma}" used {len(tokens)}× (threshold {threshold})',
                line=line, col=col, severity="warning",
                snippet=first.text,
            )


# ---------------------------------------------------------------------------
# Punctuation density rules (regex on masked text — spaCy adds nothing)
# ---------------------------------------------------------------------------


@rule("SLOP010", "Em-dash density", severity="warning")
def rule_em_dash(parsed: ParsedDoc, cfg: dict):
    threshold = float(cfg.get("em_dash_per_500_words", 14))
    min_count = int(cfg.get("min_em_dashes", 6))
    # Count words via regex on masked text (matches calibration baseline:
    # spaCy's is_alpha drops numbers/alphanumerics, which inflates density
    # in business prose with many figures).
    word_count = len(re.findall(r"\b\w+\b", parsed.masked)) or 1
    em_dashes = list(re.finditer(r"—", parsed.masked))
    if len(em_dashes) < min_count or word_count < 100:
        return
    density = len(em_dashes) * 500.0 / word_count
    if density > threshold:
        first = em_dashes[0]
        line, col = _locate(parsed, first.start())
        yield Finding(
            rule_id="SLOP010",
            message=f"em-dash density {density:.1f}/500 words exceeds {threshold} ({len(em_dashes)} in {word_count} words)",
            line=line, col=col, severity="warning",
            snippet="—",
        )


@rule("SLOP011", "Exclamation density", severity="warning")
def rule_exclamation(parsed: ParsedDoc, cfg: dict):
    threshold = float(cfg.get("exclamation_per_500_words", 2))
    word_count = len(re.findall(r"\b\w+\b", parsed.masked)) or 1
    excls = list(re.finditer(r"!", parsed.masked))
    if not excls:
        return
    density = len(excls) * 500.0 / word_count
    if density > threshold and word_count >= 100:
        first = excls[0]
        line, col = _locate(parsed, first.start())
        yield Finding(
            rule_id="SLOP011",
            message=f"exclamation density {density:.1f}/500 words exceeds {threshold}",
            line=line, col=col, severity="warning",
            snippet="!",
        )


# ---------------------------------------------------------------------------
# Em-dash listicle (NEW — spaCy-powered)
# ---------------------------------------------------------------------------


@rule("SLOP012", "Em-dash listicle", severity="warning")
def rule_em_dash_listicle(parsed: ParsedDoc, _cfg: dict):
    """An em-dash followed by 3+ comma-separated noun phrases.

    The pattern: a dash that introduces a list rather than a parenthetical aside.
    The Wetware copy "Your agent might touch dozens of tools—your code, MCP
    servers, code generated at runtime, and tools passed in by other agents"
    is the canonical example. Counted as items: noun chunks separated by commas.
    """
    for token in parsed.doc:
        if token.text != "—":
            continue
        # Span from after the dash to the end of the sentence.
        sent = token.sent
        span_start = token.i + 1
        span_end = sent.end
        if span_end - span_start < 4:
            continue
        sub = parsed.doc[span_start:span_end]
        # Count noun chunks within this span. Noun chunks are pre-computed by
        # spaCy and are robust to modifiers ("third-party MCP servers").
        chunks_in_span = [c for c in parsed.doc.noun_chunks if c.start >= span_start and c.end <= span_end]
        # Count commas in the span; a list of N items has N-1 separating commas
        # (or N-2 plus an "and" — we just require at least 2 commas).
        commas = sum(1 for t in sub if t.text == ",")
        if len(chunks_in_span) >= 3 and commas >= 2:
            line, col = _locate(parsed, token.idx)
            yield Finding(
                rule_id="SLOP012",
                message=f"em-dash introduces a list of {len(chunks_in_span)} items; break it out as bullets or sentences",
                line=line, col=col, severity="warning",
                snippet="—" + sub.text[:60],
            )


# ---------------------------------------------------------------------------
# Parallelism (spaCy Matcher)
# ---------------------------------------------------------------------------


@rule("SLOP020", "Parallelism cliché", severity="warning")
def rule_parallelism(parsed: ParsedDoc, _cfg: dict):
    m = _matchers()
    seen: set[tuple[int, int]] = set()
    for match_id, start, end in m["parallelism"](parsed.doc):
        if (start, end) in seen:
            continue
        seen.add((start, end))
        span = parsed.doc[start:end]
        line, col = _locate(parsed, span.start_char)
        label = m["parallelism_labels"].get(match_id, "parallelism")
        yield Finding(
            rule_id="SLOP020",
            message=f'parallelism cliché ({label}): "{span.text[:60]}"',
            line=line, col=col, severity="warning",
            snippet=span.text[:60],
        )


# ---------------------------------------------------------------------------
# Imperative-negation parallelism (NEW — spaCy)
# ---------------------------------------------------------------------------


@rule("SLOP021", "Imperative-negation parallelism", severity="warning")
def rule_imperative_negation(parsed: ParsedDoc, _cfg: dict):
    """`Sandbox the call. Not the process.` — short imperative trailing clause
    followed by a `Not <NP>` fragment.

    We examine the trailing clause of the previous sentence rather than the
    whole previous sentence, because spaCy may merge several markdown lines
    (e.g. an H1 + H2 heading) into a single "sentence" when intermediate
    lines have no terminal punctuation.
    """
    doc = parsed.doc
    sents = list(doc.sents)
    for i, sent in enumerate(sents):
        if i == 0:
            continue
        head = next((t for t in sent if not t.is_punct and not t.is_space), None)
        if head is None or head.text.lower() != "not":
            continue
        # Fragment shape: 2-8 content tokens, no finite verb of its own.
        content = [t for t in sent if not t.is_punct and not t.is_space]
        if not (2 <= len(content) <= 8):
            continue
        if any(t.pos_ == "VERB" and "Fin" in (t.morph.get("VerbForm") or []) for t in sent):
            continue
        # Find the trailing clause of the previous sentence: tokens after the
        # last internal sentence-ending punctuation OR the last line break.
        # The line-break case matters when spaCy merges multiple markdown
        # heading lines into one "sentence" because the upper headings lacked
        # terminal punctuation.
        prev = sents[i - 1]
        last_clause_start = prev.start
        for t in prev[:-1]:
            if t.text in (".", "!", "?"):
                last_clause_start = t.i + 1
            elif t.is_space and "\n" in t.text:
                last_clause_start = t.i + 1
        last_clause = doc[last_clause_start:prev.end]
        last_clause_content = [t for t in last_clause if not t.is_punct and not t.is_space]
        if not (1 <= len(last_clause_content) <= 6):
            continue
        if not _is_imperative(last_clause):
            continue
        line, col = _locate(parsed, head.idx)
        snippet = f"{last_clause.text.strip()} {sent.text.strip()}"
        yield Finding(
            rule_id="SLOP021",
            message=f"imperative-negation parallelism: \"{snippet[:80]}\"",
            line=line, col=col, severity="warning",
            snippet=snippet[:80],
        )


# ---------------------------------------------------------------------------
# Cliché openers (spaCy sentence segmentation)
# ---------------------------------------------------------------------------


@rule("SLOP022", "Cliché sentence opener", severity="warning")
def rule_opener(parsed: ParsedDoc, _cfg: dict):
    for sent in parsed.doc.sents:
        head = next((t for t in sent if not t.is_punct and not t.is_space), None)
        if head is None:
            continue
        if head.text.lower() in CLICHE_OPENERS:
            line, col = _locate(parsed, head.idx)
            yield Finding(
                rule_id="SLOP022",
                message=f'cliché sentence opener "{head.text}"',
                line=line, col=col, severity="warning",
                snippet=head.text,
            )


# ---------------------------------------------------------------------------
# Markdown-formatting rules (regex — line-level patterns, no NLP needed)
# ---------------------------------------------------------------------------


_BOLD_HEADED_BULLET = re.compile(r"^\s*[-*+]\s+\*\*[A-Z][^*\n]{1,60}(?::\*\*|\*\*:)")
_EMOJI_BULLET = re.compile(
    r"^\s*(?:[\U0001F300-\U0001FAFF\U00002600-\U000027BF✀-➿])\s+\S",
    re.MULTILINE,
)
_DECORATIVE_UNICODE = re.compile(r"[→←↑↓⇒⇐➤➔➜✓✔✗✘★☆]")


@rule("SLOP030", "Emoji bullet", severity="warning")
def rule_emoji_bullet(parsed: ParsedDoc, _cfg: dict):
    for match in _EMOJI_BULLET.finditer(parsed.masked):
        line, col = _locate(parsed, match.start())
        yield Finding(
            rule_id="SLOP030",
            message="emoji-led bullet point",
            line=line, col=col, severity="warning",
            snippet=match.group(0).strip()[:30],
        )


@rule("SLOP031", "Bold-headed bullet pattern", severity="warning")
def rule_bold_bullet(parsed: ParsedDoc, _cfg: dict):
    matches: list[tuple[int, str]] = []
    for lineno, line in enumerate(parsed.masked.splitlines(), start=1):
        if _BOLD_HEADED_BULLET.match(line):
            matches.append((lineno, line))
    if len(matches) < 3:
        return
    lineno, _ = matches[0]
    yield Finding(
        rule_id="SLOP031",
        message=f"{len(matches)} bold-headed bullets in document (a strong AI formatting tell)",
        line=lineno, col=1, severity="warning",
        snippet="**Header:**",
    )


@rule("SLOP032", "Decorative unicode flourish", severity="info")
def rule_decorative_unicode(parsed: ParsedDoc, _cfg: dict):
    for match in _DECORATIVE_UNICODE.finditer(parsed.masked):
        line, col = _locate(parsed, match.start())
        yield Finding(
            rule_id="SLOP032",
            message=f'decorative unicode "{match.group(0)}"',
            line=line, col=col, severity="info",
            snippet=match.group(0),
        )


# ---------------------------------------------------------------------------
# Sentence-length uniformity (spaCy sentence segmentation)
# ---------------------------------------------------------------------------


@rule("SLOP040", "Uniform sentence length (AI cadence)", severity="info")
def rule_sentence_uniformity(parsed: ParsedDoc, cfg: dict):
    threshold = float(cfg.get("sentence_cv_threshold", 0.35))
    min_sentences = int(cfg.get("min_sentences_for_uniformity", 8))
    word_counts: list[int] = []
    for sent in parsed.doc.sents:
        wc = sum(1 for t in sent if t.is_alpha)
        if wc > 0:
            word_counts.append(wc)
    if len(word_counts) < min_sentences:
        return
    mean = statistics.fmean(word_counts)
    if mean == 0:
        return
    stdev = statistics.pstdev(word_counts)
    cv = stdev / mean
    if cv < threshold:
        yield Finding(
            rule_id="SLOP040",
            message=f"low sentence-length variation (CV={cv:.2f}, threshold {threshold}); AI prose tends toward uniform cadence",
            line=1, col=1, severity="info",
            snippet=f"{len(word_counts)} sentences, mean {mean:.1f} words",
        )


# ---------------------------------------------------------------------------
# Density / readability rules
# ---------------------------------------------------------------------------


@rule("SLOP050", "Wall-of-text paragraph", severity="warning")
def rule_wall_of_text(parsed: ParsedDoc, cfg: dict):
    threshold = int(cfg.get("max_paragraph_words", 120))
    for start_line, paragraph in split_paragraphs(parsed.masked):
        words = len(re.findall(r"\b\w+\b", paragraph))
        if words > threshold:
            yield Finding(
                rule_id="SLOP050",
                message=f"paragraph is {words} words (max {threshold}); break it up so the reader has somewhere to breathe",
                line=start_line, col=1, severity="warning",
                snippet=f"{words} words",
            )


@rule("SLOP051", "Semicolon stitching", severity="warning")
def rule_semicolons(parsed: ParsedDoc, cfg: dict):
    threshold = int(cfg.get("max_semicolons_per_paragraph", 1))
    for start_line, paragraph in split_paragraphs(parsed.masked):
        count = paragraph.count(";")
        if count > threshold:
            yield Finding(
                rule_id="SLOP051",
                message=f"{count} semicolons in one paragraph (max {threshold}); fact-stitching is hard to read",
                line=start_line, col=1, severity="warning",
                snippet=";" * count,
            )


@rule("SLOP053", "Difficult readability (Flesch)", severity="info")
def rule_flesch(parsed: ParsedDoc, cfg: dict):
    floor = float(cfg.get("flesch_reading_ease_floor", 40))
    sentences = list(parsed.doc.sents)
    words = [t for t in parsed.doc if t.is_alpha]
    if len(sentences) < 2 or len(words) < 30:
        return
    syllables = sum(count_syllables(t.text) for t in words)
    if syllables == 0:
        return
    score = 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllables / len(words))
    if score < floor:
        yield Finding(
            rule_id="SLOP053",
            message=f"Flesch reading ease {score:.0f} (floor {floor:.0f}); shorten sentences or simplify vocabulary",
            line=1, col=1, severity="info",
            snippet=f"Flesch={score:.0f}",
        )


# ---------------------------------------------------------------------------
# POS-based prose rules (NEW — spaCy)
# ---------------------------------------------------------------------------


@rule("SLOP060", "Passive voice density", severity="warning")
def rule_passive_voice(parsed: ParsedDoc, cfg: dict):
    """Flag when passive constructions exceed a configurable share of finite verbs."""
    ratio_threshold = float(cfg.get("passive_voice_ratio", 0.30))
    min_verbs = int(cfg.get("min_finite_verbs_for_passive", 6))

    finite_verbs: list[Token] = []
    passive_verbs: list[Token] = []
    for token in parsed.doc:
        if token.pos_ not in ("VERB", "AUX"):
            continue
        if token.dep_ in ("aux", "auxpass"):
            continue  # skip auxiliaries; we want the head verb
        finite_verbs.append(token)
        children_deps = {c.dep_ for c in token.children}
        if "nsubjpass" in children_deps or "auxpass" in children_deps:
            passive_verbs.append(token)

    if len(finite_verbs) < min_verbs:
        return
    ratio = len(passive_verbs) / len(finite_verbs)
    if ratio > ratio_threshold:
        first = passive_verbs[0]
        line, col = _locate(parsed, first.idx)
        yield Finding(
            rule_id="SLOP060",
            message=f"passive voice {ratio:.0%} of {len(finite_verbs)} verbs (threshold {ratio_threshold:.0%})",
            line=line, col=col, severity="warning",
            snippet=first.text,
        )


@rule("SLOP061", "Nominalisation overuse", severity="warning")
def rule_nominalisation(parsed: ParsedDoc, cfg: dict):
    """High density of abstract nouns formed by suffix (`-tion`, `-ment`, ...).

    Calibration-sensitive: technical writing legitimately has elevated
    nominalisation. Default threshold is conservative.
    """
    per_100 = float(cfg.get("nominalisation_per_100_words", 8))
    min_words = int(cfg.get("nominalisation_min_words", 100))

    words = [t for t in parsed.doc if t.is_alpha]
    if len(words) < min_words:
        return
    nominalisations: list[Token] = []
    for token in parsed.doc:
        if token.pos_ != "NOUN":
            continue
        lemma = token.lemma_.lower()
        if len(lemma) < NOMINALISATION_MIN_LEN:
            continue
        if any(lemma.endswith(suf) for suf in NOMINALISATION_SUFFIXES):
            nominalisations.append(token)
    density = len(nominalisations) * 100.0 / len(words)
    if density > per_100:
        first = nominalisations[0]
        line, col = _locate(parsed, first.idx)
        yield Finding(
            rule_id="SLOP061",
            message=f"nominalisation density {density:.1f}/100 words (threshold {per_100})",
            line=line, col=col, severity="warning",
            snippet=first.text,
        )


@rule("SLOP062", "Weak-verb density", severity="warning")
def rule_weak_verbs(parsed: ParsedDoc, cfg: dict):
    """Flag when sentence-root verbs lean heavily on `be / have / do / get / make`."""
    ratio_threshold = float(cfg.get("weak_verb_ratio", 0.50))
    min_roots = int(cfg.get("min_root_verbs", 8))

    root_verbs: list[Token] = []
    weak_verbs: list[Token] = []
    for token in parsed.doc:
        if token.dep_ != "ROOT":
            continue
        if token.pos_ not in ("VERB", "AUX"):
            continue
        root_verbs.append(token)
        if token.lemma_.lower() in WEAK_VERB_LEMMAS:
            weak_verbs.append(token)

    if len(root_verbs) < min_roots:
        return
    ratio = len(weak_verbs) / len(root_verbs)
    if ratio > ratio_threshold:
        first = weak_verbs[0] if weak_verbs else root_verbs[0]
        line, col = _locate(parsed, first.idx)
        yield Finding(
            rule_id="SLOP062",
            message=f"weak-verb density {ratio:.0%} of {len(root_verbs)} root verbs are be/have/do/get/make (threshold {ratio_threshold:.0%})",
            line=line, col=col, severity="warning",
            snippet=first.text,
        )


@rule("SLOP063", "Noun-pile syndrome", severity="info")
def rule_noun_pile(parsed: ParsedDoc, cfg: dict):
    """Flag runs of 4+ consecutive content nouns/proper nouns.

    Also excludes tokens flagged `is_punct=True` even when spaCy tags them
    POS=NOUN (hyphens in compound words like `mid-market` are a known quirk).
    Three-noun compounds are common in technical writing (`service mesh
    control`); bumping the default to 4 drops legitimate compounds while
    keeping AI noun-piles like `Kubernetes infrastructure cost optimization
    strategy`.
    """
    min_length = int(cfg.get("noun_pile_min_length", 4))
    severity = str(cfg.get("noun_pile_severity", "info"))

    run: list[Token] = []
    spans: list[list[Token]] = []
    for token in parsed.doc:
        if token.pos_ in ("NOUN", "PROPN") and not token.is_punct:
            run.append(token)
        else:
            if len(run) >= min_length:
                spans.append(run)
            run = []
    if len(run) >= min_length:
        spans.append(run)

    for span in spans:
        first = span[0]
        line, col = _locate(parsed, first.idx)
        text = " ".join(t.text for t in span)
        yield Finding(
            rule_id="SLOP063",
            message=f"{len(span)}-noun pile: \"{text}\"",
            line=line, col=col, severity=severity,
            snippet=text,
        )
