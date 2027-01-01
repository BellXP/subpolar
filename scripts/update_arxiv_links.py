#!/usr/bin/env python3
"""Idempotently update Paper PDF badge and BibTeX entries to an official arXiv ID.

Usage:
  python scripts/update_arxiv_links.py --arxiv-id 2701.12345 --repo-dir . [--cards-dir path/to/cards] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

EXPECTED_TITLE = "SubPolar: Moving-Subspace Polar Optimization Across Language Model Training"
ARXIV_ID_RE = re.compile(r"^(\d{2})\d{2}\.\d{4,5}(?:v\d+)?$")
PAPER_BADGE_RE = re.compile(
    r"\[!\[Paper PDF\]\(https://img\.shields\.io/badge/Paper-PDF-b31b1b\.svg\)\]\([^)]+\)"
)
ARXIV_BADGE_RE = re.compile(
    r"\[!\[arXiv\]\(https://img\.shields\.io/badge/arXiv-[^)]+\)\]\(https://arxiv\.org/abs/[^)]+\)"
)
BIBTEX_ENTRY_RE = re.compile(r"(@article\{xu202[67]subpolar,\s*.*?\n\})", re.S)
REPRO_ARXIV_CLI_RE = re.compile(r"(update_arxiv_links\.py\s+--arxiv-id\s+)(\d{4}\.\d{4,5}(?:v\d+)?)")


def inject_hf_yaml_arxiv_tag(text: str, base_id: str) -> tuple[str, int]:
    """Ensure YAML frontmatter `tags:` list includes `- arxiv:<base_id>`."""
    if not text.startswith("---\n"):
        return text, 0
    end_idx = text.find("\n---\n", 4)
    if end_idx < 0:
        return text, 0
    fm = text[4:end_idx]
    rest = text[end_idx:]
    tag_line = f"- arxiv:{base_id}"
    if re.search(rf"^\s*-\s*['\"]?arxiv:{re.escape(base_id)}['\"]?\s*$", fm, flags=re.M):
        return text, 0
    fm_next, n_rep = re.subn(
        r"^(\s*-\s*)['\"]?arxiv:\d{4}\.\d{4,5}['\"]?\s*$",
        rf"\1arxiv:{base_id}",
        fm,
        flags=re.M,
    )
    if n_rep > 0:
        return "---\n" + fm_next + rest, n_rep
    m_tags = re.search(r"(^tags:\s*\n(?:\s*-\s*[^\n]+\n)+)", fm, flags=re.M)
    if m_tags:
        blk = m_tags.group(1)
        indent_m = re.search(r"^(\s*)-\s*", blk.splitlines()[1])
        indent = indent_m.group(1) if indent_m else "  "
        new_blk = blk + f"{indent}{tag_line}\n"
        fm_next = fm[: m_tags.start(1)] + new_blk + fm[m_tags.end(1) :]
        return "---\n" + fm_next + rest, 1
    return text, 0


def update_text(
    text: str,
    arxiv_id: str,
    title: str = EXPECTED_TITLE,
    *,
    is_hf_card: bool = False,
) -> tuple[str, int]:
    m_id = ARXIV_ID_RE.match(arxiv_id)
    assert m_id is not None
    pub_year = f"20{int(m_id.group(1)):02d}"
    base_id = re.sub(r"v\d+$", "", arxiv_id)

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

    if is_hf_card:
        text, n_yaml = inject_hf_yaml_arxiv_tag(text, base_id)
        changes += n_yaml

    def _rewrite_bib(m: re.Match[str]) -> str:
        nonlocal changes
        block = m.group(1)
        orig = block
        block = re.sub(r"^@article\{xu202[67]subpolar,", f"@article{{xu{pub_year}subpolar,", block)
        block = re.sub(r"title\s*=\s*\{[^}]+\}", f"title={{{title}}}", block, count=1)
        block = re.sub(
            r"journal\s*=\s*\{(?:Preprint|arXiv preprint arXiv:[^}]+)\}",
            f"journal={{arXiv preprint arXiv:{arxiv_id}}}",
            block,
        )
        block = re.sub(r"year\s*=\s*\{202[67]\}", f"year={{{pub_year}}}", block)
        if "eprint={" not in block and "eprint =" not in block:
            block = re.sub(
                r"(year\s*=\s*\{[^}]+\},)",
                f"\\1\n  eprint={{{arxiv_id}}},\n  archivePrefix={{arXiv}},\n  primaryClass={{cs.LG}},",
                block,
                count=1,
            )
        else:
            block = re.sub(r"eprint\s*=\s*\{[^}]+\}", f"eprint={{{arxiv_id}}}", block)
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


def update_reproduce_md(text: str, arxiv_id: str) -> tuple[str, int]:
    """Update placeholder arXiv IDs in docs/REPRODUCE.md CLI examples."""
    changes = 0

    def _rep(m: re.Match[str]) -> str:
        nonlocal changes
        if m.group(2) != arxiv_id:
            changes += 1
        return f"{m.group(1)}{arxiv_id}"

    return REPRO_ARXIV_CLI_RE.sub(_rep, text), changes


def verify_reproduce_md(text: str, arxiv_id: str) -> list[str]:
    matches = REPRO_ARXIV_CLI_RE.findall(text)
    if not matches:
        return ["missing update_arxiv_links.py --arxiv-id example in docs/REPRODUCE.md"]
    bad = sorted({m[1] for m in matches if m[1] != arxiv_id})
    if bad:
        return [f"docs/REPRODUCE.md still references stale arXiv ID(s): {', '.join(bad)}"]
    return []


def verify_target(
    text: str,
    arxiv_id: str,
    title: str = EXPECTED_TITLE,
    *,
    is_hf_card: bool = False,
) -> list[str]:
    errors: list[str] = []
    expected_badge = f"[![arXiv](https://img.shields.io/badge/arXiv-{arxiv_id}-b31b1b.svg)](https://arxiv.org/abs/{arxiv_id})"
    if expected_badge not in text:
        errors.append(f"missing arXiv badge for {arxiv_id}")
    m_bib = BIBTEX_ENTRY_RE.search(text)
    if not m_bib:
        errors.append("missing @article{xu202[67]subpolar, ...} BibTeX entry")
    else:
        bib = m_bib.group(1)
        m_id = ARXIV_ID_RE.match(arxiv_id)
        pub_year = f"20{int(m_id.group(1)):02d}" if m_id else "2027"
        if f"eprint={{{arxiv_id}}}" not in bib:
            errors.append(f"BibTeX missing eprint={{{arxiv_id}}}")
        if f"year={{{pub_year}}}" not in bib:
            errors.append(f"BibTeX missing year={{{pub_year}}}")
        if f"title={{{title}}}" not in bib:
            errors.append("BibTeX title mismatch")
    if is_hf_card:
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        if not re.search(rf"^\s*-\s*['\"]?arxiv:{re.escape(base_id)}['\"]?\s*$", text, flags=re.M):
            errors.append(f"HF YAML frontmatter missing arxiv:{base_id} tag")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Update SubPolar docs and HF cards to an official arXiv ID.")
    ap.add_argument("--arxiv-id", required=True, help="arXiv identifier (e.g. 2701.12345 or 2701.12345v1)")
    ap.add_argument("--title", default=EXPECTED_TITLE, help="Canonical paper title for BibTeX sync")
    ap.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to subpolar repository root")
    ap.add_argument("--cards-dir", type=Path, default=None, help="Optional directory containing local HF README.md cards")
    ap.add_argument("--dry-run", action="store_true", help="Report planned edits without writing files")
    args = ap.parse_args()

    if not ARXIV_ID_RE.match(args.arxiv_id):
        print(f"ERROR: invalid --arxiv-id {args.arxiv_id!r} (expected YYMM.NNNNN[vN])", file=sys.stderr)
        return 2

    targets: list[tuple[Path, str]] = []
    readme = args.repo_dir / "README.md"
    if readme.is_file():
        targets.append((readme, "md"))
    repro = args.repo_dir / "docs" / "REPRODUCE.md"
    if repro.is_file():
        targets.append((repro, "repro"))
    if args.cards_dir and args.cards_dir.is_dir():
        for p in sorted(args.cards_dir.rglob("README.md")):
            targets.append((p, "hf"))

    if not targets:
        print("ERROR: no target Markdown files found", file=sys.stderr)
        return 1

    total_changes = 0
    failures = 0
    for p, kind in targets:
        orig = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        if kind == "repro":
            updated, n = update_reproduce_md(orig, args.arxiv_id)
            errs = verify_reproduce_md(updated, args.arxiv_id)
        else:
            is_hf = kind == "hf"
            updated, n = update_text(orig, args.arxiv_id, title=args.title, is_hf_card=is_hf)
            errs = verify_target(updated, args.arxiv_id, title=args.title, is_hf_card=is_hf)
        if errs:
            failures += 1
            print(f"[ERROR] {p}: " + "; ".join(errs), file=sys.stderr)
            continue
        total_changes += n
        action = "DRY-RUN" if args.dry_run else "UPDATED"
        if n > 0 and updated != orig:
            if not args.dry_run:
                p.write_text(updated, encoding="utf-8", newline="\n")
            print(f"[{action}] {p} ({n} replacement(s))")
        else:
            print(f"[OK-NOOP] {p} (already matches {args.arxiv_id})")

    if failures:
        print(f"=== update_arxiv_links FAILED: {failures} file(s) failed verification ===", file=sys.stderr)
        return 1

    print(f"=== update_arxiv_links complete: {len(targets)} file(s), {total_changes} replacement(s), 0 errors ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
