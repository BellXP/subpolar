#!/usr/bin/env python3
"""Standardize community math RLVR and evaluation benchmarks into schema-verified JSONL files.

Supports:
  - dapo          : Deduplicates DAPO-Math-17k Parquet into <data_dir>/DAPO-Math-17k/unique_17k.jsonl
  - deepmath      : Exports DeepMath-103K Parquet into <data_dir>/DeepMath-103K/rl_train.jsonl
  - amc23         : Standardizes AMC23 (40) into <data_dir>/amc23/test.jsonl
  - olympiadbench : Standardizes OlympiadBench-EN-Math (674) into <data_dir>/olympiadbench/test.jsonl
  - math500       : Materializes MATH-500 (500) into <data_dir>/math500/test.jsonl (with --download_hf)
  - aime24        : Materializes AIME24 (30) into <data_dir>/aime24/test.jsonl (with --download_hf)
  - aime25        : Materializes AIME25 (30) into <data_dir>/aime25/test.jsonl (with --download_hf)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def parse_maybe_literal(val):
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return ast.literal_eval(val)
    return val


def _maybe_download_repo(target_dir: Path, repo_id: str, download_hf: bool) -> None:
    if not download_hf:
        return
    if any(target_dir.rglob("*.parquet")):
        return
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_datasets] downloading {repo_id} -> {target_dir}...", flush=True)
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(target_dir))


def prep_dapo(data_dir: Path, download_hf: bool = False) -> None:
    import pyarrow.parquet as pq

    p_dir = data_dir / "DAPO-Math-17k"
    _maybe_download_repo(p_dir, "BytedTsinghua-SIA/DAPO-Math-17k", download_hf)
    pqs = sorted(p_dir.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP DAPO-Math-17k (no parquet in {p_dir})")
        return
    seen = set()
    out_path = p_dir / "unique_17k.jsonl"
    rows = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for fp in pqs:
            t = pq.read_table(fp)
            cols = {c: t[c].to_pylist() for c in t.column_names}
            for i in range(t.num_rows):
                extra = parse_maybe_literal(cols["extra_info"][i])
                uid = extra.get("index") if isinstance(extra, dict) else None
                prompt_obj = parse_maybe_literal(cols["prompt"][i])
                q = prompt_obj[-1].get("content", "") if isinstance(prompt_obj, list) and prompt_obj else str(prompt_obj)
                key = uid or q
                if key in seen:
                    continue
                seen.add(key)
                rm = parse_maybe_literal(cols["reward_model"][i])
                ans = rm.get("ground_truth", "") if isinstance(rm, dict) else str(rm)
                rec = {"id": str(key), "problem": q.strip(), "answer": str(ans).strip(), "level": 5}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows += 1
    print(f"DONE DAPO-Math-17k unique_17k.jsonl: {rows} unique problems -> {out_path}")


def prep_deepmath(data_dir: Path, download_hf: bool = False) -> None:
    import pyarrow.parquet as pq

    p_dir = data_dir / "DeepMath-103K"
    _maybe_download_repo(p_dir, "zwhe99/DeepMath-103K", download_hf)
    pqs = sorted(p_dir.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP DeepMath-103K (no parquet in {p_dir})")
        return
    out_path = p_dir / "rl_train.jsonl"
    rows = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for fp in pqs:
            t = pq.read_table(fp)
            cols = {c: t[c].to_pylist() for c in t.column_names}
            for i in range(t.num_rows):
                q = str(cols["question"][i]).strip()
                ans = str(cols["final_answer"][i]).strip()
                diff = float(cols["difficulty"][i]) if cols["difficulty"][i] is not None else 5.0
                rec = {
                    "id": f"deepmath_{rows}",
                    "problem": q,
                    "answer": ans,
                    "difficulty": diff,
                    "topic": str(cols.get("topic", [""] * t.num_rows)[i]),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows += 1
    print(f"DONE DeepMath-103K rl_train.jsonl: {rows} problems -> {out_path}")


def prep_amc23(data_dir: Path, download_hf: bool = False) -> None:
    import pyarrow.parquet as pq

    p_dir = data_dir / "amc23"
    _maybe_download_repo(p_dir, "math-ai/amc23", download_hf)
    pqs = sorted(p_dir.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP amc23 (no parquet in {p_dir})")
        return
    out_path = p_dir / "test.jsonl"
    t = pq.read_table(pqs[0])
    cols = {c: t[c].to_pylist() for c in t.column_names}
    with open(out_path, "w", encoding="utf-8") as out:
        for i in range(t.num_rows):
            ans_raw = str(cols["answer"][i]).strip()
            if ans_raw.endswith(".0"):
                ans_raw = ans_raw[:-2]
            rec = {"id": str(cols["id"][i]), "problem": str(cols["question"][i]).strip(), "answer": ans_raw}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"DONE amc23 test.jsonl: {t.num_rows} problems -> {out_path}")


def prep_olympiadbench(data_dir: Path, download_hf: bool = False) -> None:
    import pyarrow.parquet as pq

    p_dir = data_dir / "olympiadbench"
    _maybe_download_repo(p_dir, "Hothan/OlympiadBench", download_hf)
    pqs = sorted(p_dir.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP olympiadbench (no parquet in {p_dir})")
        return
    out_path = p_dir / "test.jsonl"
    t = pq.read_table(pqs[0])
    cols = {c: t[c].to_pylist() for c in t.column_names}
    rows = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for i in range(t.num_rows):
            fa = parse_maybe_literal(cols["final_answer"][i])
            ans = str(fa[0]).strip() if isinstance(fa, list) and fa else str(fa).strip()
            rec = {
                "id": str(cols["id"][i]),
                "problem": str(cols["question"][i]).strip(),
                "answer": ans,
                "subfield": str(cols.get("subfield", [""] * t.num_rows)[i]),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows += 1
    print(f"DONE olympiadbench test.jsonl: {rows} problems -> {out_path}")


def _prep_hf_math_eval(data_dir: Path, name: str, repo_id: str, split: str, download_hf: bool) -> None:
    p_dir = data_dir / name
    out_path = p_dir / "test.jsonl"
    if not download_hf and not out_path.exists():
        print(f"SKIP {name} (pass --download_hf to materialize {out_path} from {repo_id})")
        return
    import datasets

    p_dir.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset(repo_id, split=split)
    rows = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, row in enumerate(ds):
            q = str(row.get("problem") or row.get("question") or "").strip()
            ans = str(row.get("answer") or row.get("final_answer") or "").strip()
            rec = {"id": str(row.get("id", row.get("unique_id", idx))), "problem": q, "answer": ans}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows += 1
    print(f"DONE {name} test.jsonl: {rows} problems -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standardize community math RLVR and eval datasets into JSONL.")
    ap.add_argument(
        "--data_dir",
        default=os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"),
        help="Root directory holding dataset folders (default: $SUBPOLAR_DATA_DIR or data/datasets).",
    )
    ap.add_argument(
        "--datasets",
        default="dapo,deepmath,amc23,olympiadbench",
        help="Comma-separated datasets from {all,dapo,deepmath,amc23,olympiadbench,math500,aime24,aime25}.",
    )
    ap.add_argument(
        "--download_hf",
        action="store_true",
        help="Download missing source datasets from HuggingFace Hub before converting.",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    all_names = ["dapo", "deepmath", "amc23", "olympiadbench", "math500", "aime24", "aime25"]
    req = all_names if args.datasets.strip().lower() == "all" else [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    unknown = set(req) - set(all_names)
    if unknown:
        raise ValueError(f"Unknown dataset(s): {sorted(unknown)}; valid choices are {all_names} or 'all'.")

    dispatch = {
        "dapo": lambda: prep_dapo(data_dir, args.download_hf),
        "deepmath": lambda: prep_deepmath(data_dir, args.download_hf),
        "amc23": lambda: prep_amc23(data_dir, args.download_hf),
        "olympiadbench": lambda: prep_olympiadbench(data_dir, args.download_hf),
        "math500": lambda: _prep_hf_math_eval(data_dir, "math500", "HuggingFaceH4/MATH-500", "test", args.download_hf),
        "aime24": lambda: _prep_hf_math_eval(data_dir, "aime24", "HuggingFaceH4/aime_2024", "train", args.download_hf),
        "aime25": lambda: _prep_hf_math_eval(data_dir, "aime25", "yentinglin/aime_2025", "train", args.download_hf),
    }
    for name in req:
        dispatch[name]()


if __name__ == "__main__":
    main()
