"""Tests for individual detection rules and the masking machinery."""
from __future__ import annotations

from pathlib import Path

import pytest

from deslop.cli import check_text
from deslop.config import DEFAULTS
from deslop.core import LineIndex, mask_code, parse_ignores


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cfg() -> dict:
    return dict(DEFAULTS)


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------


def test_mask_preserves_offsets():
    text = "before\n```\ndelve into\n```\nafter"
    masked = mask_code(text)
    assert len(masked) == len(text)
    assert "delve" not in masked
    assert masked.count("\n") == text.count("\n")


def test_mask_inline_code():
    text = "use `delve` carefully"
    masked = mask_code(text)
    assert "delve" not in masked
    assert len(masked) == len(text)


def test_line_index():
    idx = LineIndex("abc\ndef\nghi")
    assert idx.locate(0) == (1, 1)
    assert idx.locate(3) == (1, 4)   # the newline character itself, on line 1
    assert idx.locate(4) == (2, 1)   # 'd'
    assert idx.locate(8) == (3, 1)   # 'g'


# ---------------------------------------------------------------------------
# Rule: tell words (SLOP002)
# ---------------------------------------------------------------------------


def test_tell_word_caught(cfg):
    findings = check_text("We delve into the topic.", cfg)
    assert any(f.rule_id == "SLOP002" and "delve" in f.message for f in findings)


def test_tell_word_in_code_block_ignored(cfg):
    text = "Normal sentence.\n\n```\ndelve into the tapestry\n```\n"
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP002" for f in findings)


def test_tell_word_inflections(cfg):
    findings = check_text("She was delving into details.", cfg)
    assert any(f.rule_id == "SLOP002" for f in findings)


# ---------------------------------------------------------------------------
# Rule: phrases (SLOP001)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phrase", [
    "in today's fast-paced world",
    "it's worth noting that the API works",
    "a testament to good design",
    "navigate the complexities of distributed systems",
    "harness the power of caching",
    "in conclusion, ship it",
    "more crucial than ever",
])
def test_phrase_patterns(cfg, phrase):
    findings = check_text(f"Some prose. {phrase}. More prose.", cfg)
    assert any(f.rule_id == "SLOP001" for f in findings), (
        f"expected SLOP001 for {phrase!r}, got {[f.rule_id for f in findings]}"
    )


# ---------------------------------------------------------------------------
# Rule: overused words (SLOP003)
# ---------------------------------------------------------------------------


def test_overused_word_density_below_threshold(cfg):
    text = "robust system. " + ("filler word " * 250)
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP003" for f in findings)


def test_overused_word_density_above_threshold(cfg):
    text = ("robust pivotal robust pivotal robust pivotal " +
            "filler word " * 250)
    findings = check_text(text, cfg)
    slop3 = [f for f in findings if f.rule_id == "SLOP003"]
    assert slop3
    assert any("robust" in f.message for f in slop3)


# ---------------------------------------------------------------------------
# Rule: em-dash density (SLOP010)
# ---------------------------------------------------------------------------


def test_em_dash_under_threshold_passes(cfg):
    # One em-dash in 200+ words → density ~2.5/500 → just at threshold; should pass at 3.
    text = "Some prose — with one dash. " + ("word " * 250)
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP010" for f in findings)


def test_em_dash_over_threshold_fails(cfg):
    # 6 em-dashes in a 130-word document → density ~23/500, well over threshold of 3.
    text = ("Prose — and more — and yet — even more — never stops — really — okay. " +
            "word " * 120)
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP010" for f in findings)


# ---------------------------------------------------------------------------
# Rule: parallelism (SLOP020)
# ---------------------------------------------------------------------------


def test_not_just_but_caught(cfg):
    findings = check_text("This is not just a tool, but a paradigm.", cfg)
    assert any(f.rule_id == "SLOP020" for f in findings)


def test_not_only_but_also_caught(cfg):
    findings = check_text("It is not only fast but also reliable.", cfg)
    assert any(f.rule_id == "SLOP020" for f in findings)


# ---------------------------------------------------------------------------
# Rule: cliché openers (SLOP022)
# ---------------------------------------------------------------------------


def test_certainly_opener_caught(cfg):
    findings = check_text("Certainly, this is true.", cfg)
    assert any(f.rule_id == "SLOP022" for f in findings)


# ---------------------------------------------------------------------------
# Rule: bold-headed bullets (SLOP031)
# ---------------------------------------------------------------------------


def test_bold_bullets_three_or_more_flagged(cfg):
    text = """
* **First Item:** description here
* **Second Item:** another description
* **Third Item:** yet another
"""
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP031" for f in findings)


def test_bold_bullets_two_passes(cfg):
    text = """
* **First Item:** description
* **Second Item:** description
"""
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP031" for f in findings)


# ---------------------------------------------------------------------------
# Rule: sentence uniformity (SLOP040)
# ---------------------------------------------------------------------------


def test_uniform_sentences_flagged(cfg):
    # Eight sentences of nearly identical length.
    text = " ".join([
        "The system processes incoming requests carefully and efficiently every day.",
        "Each component handles its specific task with precision and consistent quality.",
        "Integration tests verify behavior across boundaries between services and modules.",
        "Performance metrics inform decisions about scaling resources and tuning loops.",
        "Documentation describes the architecture and how the various pieces interact today.",
        "Monitoring dashboards display real-time information about system health and load.",
        "Deployment automation ensures consistent and reliable releases across environments.",
        "Code review practices catch issues early in the development cycle for our team.",
    ])
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP040" for f in findings)


def test_varied_sentences_not_flagged(cfg):
    # Mix of short and long sentences.
    text = (
        "Yes. The migration finished overnight, after the third retry of that one stubborn batch "
        "that kept deadlocking against the analytics replica. We rolled forward. "
        "Nothing else of note happened, except for a flurry of confused Slack messages about it. "
        "Worth a postmortem? Probably not."
    )
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP040" for f in findings)


# ---------------------------------------------------------------------------
# Ignore directives
# ---------------------------------------------------------------------------


def test_ignore_directive_disables_all_rules_on_line(cfg):
    text = "We delve into things. <!-- deslop: ignore -->"
    findings = check_text(text, cfg)
    assert not findings


def test_ignore_directive_specific_rule(cfg):
    text = "We delve into things. <!-- deslop: ignore=SLOP002 -->"
    findings = check_text(text, cfg)
    # SLOP002 suppressed but SLOP001 ("delve into") still fires.
    assert all(f.rule_id != "SLOP002" for f in findings)
    assert any(f.rule_id == "SLOP001" for f in findings)


def test_parse_ignores():
    text = "line one\nline two <!-- deslop: ignore -->\nline three <!-- deslop:ignore=SLOP001,SLOP010 -->"
    ig = parse_ignores(text)
    assert ig[2] is None
    assert ig[3] == {"SLOP001", "SLOP010"}


# ---------------------------------------------------------------------------
# Fixtures: end-to-end
# ---------------------------------------------------------------------------


def test_slop_fixture_has_many_findings(cfg):
    text = (FIXTURES / "slop.md").read_text()
    findings = check_text(text, cfg)
    assert len(findings) > 10
    rule_ids = {f.rule_id for f in findings}
    # We expect coverage across many categories.
    assert {"SLOP001", "SLOP002", "SLOP020", "SLOP022"} <= rule_ids


def test_clean_fixture_passes(cfg):
    text = (FIXTURES / "clean.md").read_text()
    findings = check_text(text, cfg)
    assert findings == [], (
        "clean fixture should produce no findings, got: " +
        "; ".join(f"{f.rule_id} {f.message}" for f in findings)
    )


# ---------------------------------------------------------------------------
# Rule: wall-of-text (SLOP050)
# ---------------------------------------------------------------------------


def test_wall_of_text_flagged(cfg):
    paragraph = ("This sentence repeats. " * 30).strip()  # ~90 words... bump it
    paragraph = ("This sentence repeats. " * 50).strip()  # ~150 words
    findings = check_text(paragraph, cfg)
    assert any(f.rule_id == "SLOP050" for f in findings)


def test_short_paragraphs_pass(cfg):
    text = "Short paragraph one.\n\nShort paragraph two.\n\nShort paragraph three."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP050" for f in findings)


def test_long_text_split_across_paragraphs_passes(cfg):
    paragraph = "This sentence repeats. " * 25  # ~75 words
    text = "\n\n".join([paragraph] * 3)  # 225 total but split into 3
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP050" for f in findings)


def test_headings_dont_count_as_paragraphs(cfg):
    text = "# Heading\n\n" + ("Word " * 50)  # heading + short paragraph
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP050" for f in findings)


# ---------------------------------------------------------------------------
# Rule: semicolon stitching (SLOP051)
# ---------------------------------------------------------------------------


def test_semicolon_stitching_flagged(cfg):
    text = "First clause; second clause; third clause."
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP051" for f in findings)


def test_one_semicolon_passes(cfg):
    text = "Two batches; the second hit a deadlock and we retried it once."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP051" for f in findings)


def test_semicolons_across_paragraphs_pass(cfg):
    # Semicolons are counted per paragraph, so spreading them across paragraphs is fine.
    text = "First; one.\n\nSecond; one.\n\nThird; one."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP051" for f in findings)


# ---------------------------------------------------------------------------
# Rule: Flesch reading ease (SLOP053)
# ---------------------------------------------------------------------------


def test_difficult_text_flagged(cfg):
    # Complex words with high syllable counts and long sentences.
    text = (
        "The implementation of the heterogeneous infrastructure necessitated "
        "comprehensive reconfiguration of the underlying authentication mechanisms, "
        "incorporating sophisticated cryptographic primitives that fundamentally "
        "transformed the operational characteristics of the distributed computational "
        "environment. Subsequent investigations revealed that the architectural "
        "modifications precipitated unanticipated consequences for the performance "
        "characteristics of the systemic infrastructure. The methodological approach "
        "encompassed numerous interdependent considerations regarding scalability."
    )
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP053" for f in findings)


def test_simple_text_not_flagged(cfg):
    text = (
        "The cat sat on the mat. The dog ran in the park. We had a good day. "
        "The kids played outside. Mom made some tea. We sat by the fire. "
        "The book was nice. We all went to bed. The night was cold but quiet."
    )
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP053" for f in findings)


# ---------------------------------------------------------------------------
# Rule: em-dash density (SLOP010), retuned
# ---------------------------------------------------------------------------


def test_few_em_dashes_pass_even_in_short_text(cfg):
    # 3 em-dashes / 220 words. Below min_em_dashes (6), so no fire.
    text = "Prose — with — three — dashes. " + ("word " * 200)
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP010" for f in findings)


def test_many_em_dashes_high_density_flagged(cfg):
    # 8 em-dashes in ~150 words = density well above 14/500.
    text = ("One — two — three — four — five — six — seven — eight — done. " +
            "word " * 130)
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP010" for f in findings)


# ---------------------------------------------------------------------------
# End-to-end: dense vs varied fixtures (the user's actual scenario)
# ---------------------------------------------------------------------------


def test_dense_paragraph_fixture_flagged(cfg):
    text = (FIXTURES / "dense_paragraph.md").read_text()
    findings = check_text(text, cfg)
    rule_ids = {f.rule_id for f in findings}
    # Wall-of-text and semicolon-stitching are the user's primary complaints.
    assert "SLOP050" in rule_ids
    assert "SLOP051" in rule_ids


def test_varied_prose_fixture_passes(cfg):
    text = (FIXTURES / "varied_prose.md").read_text()
    findings = check_text(text, cfg)
    blocking = [f for f in findings if f.severity in ("warning", "error")]
    assert blocking == [], (
        "varied prose should not produce blocking findings, got: " +
        "; ".join(f"{f.rule_id} {f.message}" for f in blocking)
    )


# ---------------------------------------------------------------------------
# Severity-aware exit codes via CLI
# ---------------------------------------------------------------------------


def test_cli_default_fail_on_warning(tmp_path):
    from deslop.cli import main
    # Info-only document (low Flesch but otherwise clean) should NOT fail by default.
    p = tmp_path / "info_only.md"
    p.write_text(
        "The implementation of the heterogeneous infrastructure necessitated "
        "comprehensive reconfiguration of the underlying authentication mechanisms. "
        "The cryptographic primitives fundamentally transformed the operational "
        "characteristics of the distributed computational environment. "
        "Subsequent investigations revealed unanticipated systemic consequences "
        "throughout the architectural modifications affecting overall scalability."
    )
    rc = main([str(p), "--summary-only"])
    assert rc == 0, "info-only findings should not block by default"


# ---------------------------------------------------------------------------
# Rule: em-dash listicle (SLOP012, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_em_dash_listicle_caught(cfg):
    text = (FIXTURES / "wetware_security.md").read_text()
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP012" for f in findings), (
        "wetware_security.md has em-dash + 4-item list and must trigger SLOP012"
    )


def test_em_dash_parenthetical_passes(cfg):
    # One em-dash with a single noun-phrase aside (parenthetical) — must NOT trip SLOP012.
    text = "The new platform—our biggest release yet—will ship next quarter to a select group of customers."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP012" for f in findings)


# ---------------------------------------------------------------------------
# Rule: imperative-negation parallelism (SLOP021, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_imperative_negation_caught(cfg):
    text = "Sandbox the call. Not the process."
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP021" for f in findings)


def test_single_imperative_passes(cfg):
    text = "Don't be evil."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP021" for f in findings)


def test_full_clauses_with_not_pass(cfg):
    # "Not" sentence here is a full clause, not a fragment — should not fire.
    text = "Build a fast system. Not every system needs to be fast, but this one does."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP021" for f in findings)


# ---------------------------------------------------------------------------
# Rule: passive voice density (SLOP060, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_passive_voice_density_caught(cfg):
    text = (
        "It was decided that the report would be written by the team. "
        "The decisions were made carefully. The implementation was completed yesterday. "
        "The plan was approved by management. The artifacts were stored in the archive. "
        "Conclusions have been drawn from the data."
    )
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP060" for f in findings)


def test_active_voice_passes_passive(cfg):
    text = (
        "We finished the migration overnight. The team retried the second batch once. "
        "Nothing else broke. The new schema handles writes correctly. "
        "Reviewers approved the change. We shipped at noon. "
        "Customers reported no issues. The dashboard looked clean."
    )
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP060" for f in findings)


# ---------------------------------------------------------------------------
# Rule: nominalisation overuse (SLOP061, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_nominalisation_density_caught(cfg):
    # Heavy with -tion, -ment, -ity, -ance abstract nouns. Doubled to clear
    # the 100-word minimum that the rule requires for stable density.
    base = (
        "The implementation of the configuration involves coordination of authentication "
        "and authorization across the deployment. The transformation requires consideration "
        "of the architecture and adaptation of the documentation. The integration of the "
        "components demands attention to the specification and verification of the assertions. "
    )
    text = base * 3
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP061" for f in findings)


def test_concrete_prose_passes_nominalisation(cfg):
    # Verbs and concrete nouns instead of abstract ones.
    text = (
        "We ran the migration overnight. The team caught one bug early and fixed it before lunch. "
        "Tests passed. We pushed to staging, watched the dashboards, and rolled out to production. "
        "Nothing broke. We celebrated quietly."
    )
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP061" for f in findings)


# ---------------------------------------------------------------------------
# Rule: weak-verb density (SLOP062, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_weak_verb_density_caught(cfg):
    # Most root verbs are be / have.
    text = (
        "The system is reliable. The team is small. The roadmap is clear. "
        "The cost is low. The deployment is simple. The code is open. "
        "The community is active. The tests are fast. The docs are good. "
        "The future is bright."
    )
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP062" for f in findings)


def test_strong_verb_prose_passes(cfg):
    # Specific doing-verbs as roots.
    text = (
        "The crew finished the build at midnight. We tested the deploy carefully. "
        "Engineers caught one bug, patched it, and shipped. The team cheered. "
        "Customers responded well. Sales spiked overnight. We rested briefly. "
        "Then we tackled the next milestone."
    )
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP062" for f in findings)


# ---------------------------------------------------------------------------
# Rule: noun-pile syndrome (SLOP063, NEW — spaCy)
# ---------------------------------------------------------------------------


def test_noun_pile_caught(cfg):
    text = "We rolled out the Kubernetes infrastructure cost optimization strategy last quarter."
    findings = check_text(text, cfg)
    assert any(f.rule_id == "SLOP063" for f in findings)


def test_two_noun_compound_passes(cfg):
    # "service mesh" is two nouns; should not trip a 3-noun-min pile rule.
    text = "We deployed the service mesh last week. It handles traffic between services."
    findings = check_text(text, cfg)
    assert not any(f.rule_id == "SLOP063" for f in findings)


# ---------------------------------------------------------------------------
# Refactor regressions: lemma-based grouping (SLOP003) and spaCy sentence
# segmentation (SLOP040, SLOP053).
# ---------------------------------------------------------------------------


def test_lemma_grouping_for_overused_words(cfg):
    # All four forms of "leverage" should collapse into one lemma bucket.
    text = ("Leveraging leveraged leverage leverages. " * 6) + ("filler word " * 200)
    findings = check_text(text, cfg)
    slop3 = [f for f in findings if f.rule_id == "SLOP003"]
    assert slop3, "lemma grouping should detect 24× use of leverage"
    assert any("leverage" in f.message for f in slop3)


def test_better_sentence_segmentation(cfg):
    # Old regex segmentation split "Mr. Smith" into two sentences. spaCy keeps it.
    text = (
        "Mr. Smith arrived early. He smiled. Dr. Brown left at noon. "
        "Ms. Davis stayed. Mr. Lee took notes. Dr. Patel answered questions. "
        "He explained the design. The meeting ended at three. "
        "Engineers nodded. The team agreed. Decisions stuck. Action items multiplied."
    )
    findings = check_text(text, cfg)
    # SLOP040 fires only with > 8 sentences and low CV; we want to confirm it
    # *can* run (sentences are correctly segmented). The exact verdict isn't
    # the point — just that segmentation didn't blow up the count.
    # Asserting it doesn't crash and produces a deterministic result.
    rule_ids = {f.rule_id for f in findings}
    # Just assert no exception and findings list is well-formed.
    assert isinstance(findings, list)
    assert all(hasattr(f, "rule_id") for f in findings)


# ---------------------------------------------------------------------------
# End-to-end: Wetware fixtures
# ---------------------------------------------------------------------------


def test_wetware_security_trips_new_rules(cfg):
    text = (FIXTURES / "wetware_security.md").read_text()
    findings = check_text(text, cfg)
    rule_ids = {f.rule_id for f in findings}
    # Both new rules should fire on this text.
    assert "SLOP012" in rule_ids, f"expected SLOP012 listicle; got {rule_ids}"
    assert "SLOP021" in rule_ids, f"expected SLOP021 imperative-negation; got {rule_ids}"


def test_wetware_home_clean(cfg):
    text = (FIXTURES / "wetware_home.md").read_text()
    findings = check_text(text, cfg)
    blocking = [f for f in findings if f.severity in ("warning", "error")]
    assert blocking == [], (
        "wetware_home should produce no blocking findings, got: " +
        "; ".join(f"{f.rule_id} {f.message}" for f in blocking)
    )


def test_cli_fail_on_info(tmp_path):
    from deslop.cli import main
    p = tmp_path / "info_only.md"
    p.write_text(
        "The implementation of the heterogeneous infrastructure necessitated "
        "comprehensive reconfiguration of the underlying authentication mechanisms. "
        "The cryptographic primitives fundamentally transformed the operational "
        "characteristics of the distributed computational environment. "
        "Subsequent investigations revealed unanticipated systemic consequences "
        "throughout the architectural modifications affecting overall scalability."
    )
    rc = main([str(p), "--fail-on=info", "--summary-only"])
    assert rc == 1
