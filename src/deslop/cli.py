"""Command-line entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from deslop.config import load_config
from deslop.core import Finding, is_ignored, parse_ignores
from deslop.engine import parse
from deslop.rules import RULES


def check_text(text: str, cfg: dict) -> list[Finding]:
    parsed = parse(text)
    ignores = parse_ignores(text)
    disabled = {r.upper() for r in cfg.get("disable", [])}

    findings: list[Finding] = []
    for rule_id, rule in RULES.items():
        if rule_id in disabled:
            continue
        for f in rule["fn"](parsed, cfg):
            if is_ignored(ignores, f.line, f.rule_id):
                continue
            findings.append(f)
    findings.sort(key=lambda f: (f.line, f.col, f.rule_id))
    return findings


def format_finding(path: str, f: Finding) -> str:
    return f"{path}:{f.line}:{f.col}: {f.severity}: {f.rule_id} {f.message}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="deslop",
        description="Detect common AI writing patterns. Pattern-based, no LLM.",
    )
    parser.add_argument("paths", nargs="*", help="Files to check (defaults to stdin if empty)")
    parser.add_argument("--stdin", action="store_true", help="Read text from stdin")
    parser.add_argument("--summary-only", action="store_true", help="Suppress per-finding output")
    parser.add_argument(
        "--max-findings", type=int, default=0,
        help="Exit non-zero only if blocking findings exceed this number (default: any blocking finding fails)",
    )
    parser.add_argument(
        "--fail-on", choices=["info", "warning", "error"], default="warning",
        help="Severity floor that causes exit 1. Findings below this are reported but don't block (default: warning).",
    )
    parser.add_argument(
        "--list-rules", action="store_true", help="Print all rule IDs and descriptions, then exit",
    )
    args = parser.parse_args(argv)

    severity_rank = {"info": 0, "warning": 1, "error": 2}
    fail_floor = severity_rank[args.fail_on]

    if args.list_rules:
        for rid, r in RULES.items():
            print(f"{rid}\t{r['severity']}\t{r['description']}")
        return 0

    cfg = load_config()
    total = 0
    blocking = 0
    files_with_findings = 0

    inputs: list[tuple[str, str]] = []
    if args.stdin or (not args.paths and not sys.stdin.isatty()):
        inputs.append(("<stdin>", sys.stdin.read()))
    for p in args.paths:
        path = Path(p)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            print(f"{p}: cannot read ({e})", file=sys.stderr)
            continue
        inputs.append((str(path), text))

    if not inputs:
        parser.print_help()
        return 0

    for path, text in inputs:
        findings = check_text(text, cfg)
        if findings:
            files_with_findings += 1
            total += len(findings)
            blocking += sum(1 for f in findings if severity_rank.get(f.severity, 1) >= fail_floor)
            if not args.summary_only:
                for f in findings:
                    print(format_finding(path, f))

    if total:
        suffix = ""
        if blocking != total:
            suffix = f" ({blocking} at or above {args.fail_on}, {total - blocking} advisory)"
        print(
            f"\nFound {total} slop signal{'s' if total != 1 else ''} "
            f"across {files_with_findings} file{'s' if files_with_findings != 1 else ''}{suffix}.",
            file=sys.stderr,
        )

    if blocking > args.max_findings:
        return 1
    return 0
