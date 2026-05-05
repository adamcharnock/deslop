"""Config loading from pyproject.toml or .deslop.toml."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


DEFAULTS: dict[str, Any] = {
    # Em-dash density: tuned to require both bulk count and density. Two em-dashes
    # in a short paragraph are stylistic; eight in 200 words are AI dash-spam.
    "em_dash_per_500_words": 14,
    "min_em_dashes": 6,
    "exclamation_per_500_words": 2,
    "sentence_cv_threshold": 0.35,
    "min_sentences_for_uniformity": 8,
    "overused_word_threshold": 3,
    "min_words_for_density": 200,
    # Density / readability:
    "max_paragraph_words": 120,
    "max_semicolons_per_paragraph": 1,
    "flesch_reading_ease_floor": 40,
    # POS-aware rules:
    "passive_voice_ratio": 0.30,
    "min_finite_verbs_for_passive": 6,
    "nominalisation_per_100_words": 8,
    "nominalisation_min_words": 100,
    "weak_verb_ratio": 0.50,
    "min_root_verbs": 8,
    "noun_pile_min_length": 4,
    "noun_pile_severity": "info",
    "disable": [],
}


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_config(start: Path | None = None) -> dict[str, Any]:
    """Walk up from `start` looking for .deslop.toml or pyproject.toml [tool.deslop]."""
    cfg = dict(DEFAULTS)
    cwd = (start or Path.cwd()).resolve()
    for d in [cwd, *cwd.parents]:
        deslop_toml = d / ".deslop.toml"
        if deslop_toml.is_file():
            cfg.update(_read_toml(deslop_toml))
            return cfg
        pyproject = d / "pyproject.toml"
        if pyproject.is_file():
            data = _read_toml(pyproject)
            tool = data.get("tool", {}).get("deslop", {})
            if tool:
                cfg.update(tool)
                return cfg
    return cfg
