#!/usr/bin/env python3
"""Idempotently update Paper PDF badge and BibTeX entries to an official arXiv ID.

Usage:
  python scripts/update_arxiv_links.py --arxiv-id 2612.12345 --repo-dir . [--cards-dir path/to/cards] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
PAPER_BADGE_RE = re.compile(
    r"\[!\[Paper PDF\]\(https://img\.shields\.io/badge/Paper-PDF-b31b1b\.svg\)\]\([^)]+\)"
)
ARXIV_BADGE_RE = re.compile(
    r"\[!\[arXiv\]\(https://img\.shields\.io/badge/arXiv-[^)]+\)\]\(https://arxiv\.org/abs/[^)]+\)"
)
BIBTEX_ENTRY_RE = re.compile(r"(@article\{xu2026subpolar,\s*.*?\n\})", re.S)


def update_text(text: str, arxiv_id: str) -> tuple[str, int]:
    changes = 0
    new_badge = f"[![arXiv](https://img.shields.io/badge/arXiv-{arxiv_id}-b31b1b.svg)](https://arxiv.org/abs/{arxiv_id})"

    text_next, n1 = PAPER_BADGE_RE.subn(new_badge, text)
    if n1:
        changes += n1
        text = text_next
    else:
        text_next, n1b = ARXIV_BADGE_RE.subn(new_badge, text)
        if n1b and text_next != text:
            changes += n1b
            text = text_next

    def _rewrite_bib(m: re.Match[str]) -> str:
        nonlocal changes
        block = m.group(1)
        orig = block
        block = re.sub(
            r"journal\s*=\s*\{(?:Preprint|arXiv preprint arXiv:[^}]+)\}",
            f"journal={{arXiv preprint arXiv:{arxiv_id}}}",
            block,
        )
        if "eprint={" not in block and "eprint =" not in block:
            block = re.sub(
                r"(year\s*=\s*\{[^}]+\},)",
                f"\\1\n  eprint={{{arxiv_id}}},\n  archivePrefix={{arXiv}},\n  primaryClass={{cs.LG}},",
                block,
                count=1,
            )
        else:
            block = re.sub(r"eprint\s*=\s*\{[^}]+}", f"eprint={{{arxiv_id}}}", block)
        block = re.sub(
            r"url\s*=\s*\{https://(?:github\.com/BellXP/subpolar|arxiv\.org/abs/[^}]+)\}",
            f"url={{https://arxiv.org/abs/{arxiv_id}}}",
            block,
        )
        if block != orig:
            changes += 1
        return block

    text = BIBTEX_ENTRY_RE.sub(_rewrite_bib, text)
    return text, changes


def main() -> int:
    ap = argparse.ArgumentParser(description="Update SubPolar docs and HF cards to an official arXiv ID.")
    ap.add_argument("--arxiv-id", required=True, help="arXiv identifier (e.g. 2612.12345 or 2612.12345v1)")
    ap.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to subpolar repository root")
    ap.add_argument("--cards-dir", type=Path, default=None, help="Optional directory containing staged HF README.md cards")
    ap.add_argument("--dry-run", action="store_true", help="Report planned edits without writing files")
    args = ap.parse_args()

    if not ARXIV_ID_RE.match(args.arxiv_id):
        print(f"ERROR: invalid --arxiv-id {args.arxiv_id!r} (expected YYMM.NNNNN[vN])", file=sys.stderr)
        return 2

    targets: list[Path] = []
    for rel in ("README.md", "docs/REPRODUCE.md"):
        p = args.repo_dir / rel
        if p.is_file():
            targets.append(p)
    if args.cards_dir and args.cards_dir.is_dir():
        for p in sorted(args.cards_dir.rglob("README.md")):
            targets.append(p)

    if not targets:
        print("ERROR: no target Markdown files found", file=sys.stderr)
        return 1

    total_changes = 0
    for p in targets:
        orig = p.read_text(encoding="utf-8")
        updated, n = update_text(orig, args.arxiv_id)
        total_changes += n
        action = "DRY-RUN" if args.dry_run else "UPDATED"
        if n > 0:
            if not args.dry_run:
                p.write_text(updated, encoding="utf-8")
            print(f"[{action}] {p} ({n} replacement(s))")
        else:
            print(f"[NOOP] {p}")

    print(f"=== update_arxiv_links complete: {len(targets)} file(s), {total_changes} replacement(s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
