#!/usr/bin/env python3
"""Convert {tulu-3-sft-mixture, OpenThoughts-114k, commonsense_170k} Parquet into unified messages JSONL.

Each line: {"id": ..., "messages": [{"role": "system"|"user"|"assistant", "content": ...}]}
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def parse_obj(v):
    if isinstance(v, (list, dict)):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return ast.literal_eval(v)
    return v


def convert_tulu3(data_dir: Path, overwrite: bool = False) -> None:
    import pyarrow.parquet as pq

    d = data_dir / "tulu-3-sft-mixture"
    out_p = d / "standardized_sft.jsonl"
    if not overwrite and out_p.exists() and out_p.stat().st_size > 100_000_000:
        print(f"SKIP tulu-3-sft-mixture ({out_p})")
        return
    pqs = sorted(d.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP tulu-3-sft-mixture (no parquet in {d})")
        return
    n = 0
    with open(out_p, "w", encoding="utf-8") as out:
        for fp in pqs:
            t = pq.read_table(fp)
            ids = t["id"].to_pylist()
            msgs_col = t["messages"].to_pylist()
            for uid, raw_m in zip(ids, msgs_col):
                ms = parse_obj(raw_m)
                if not isinstance(ms, list) or len(ms) < 2:
                    continue
                clean_m = [{"role": str(m["role"]), "content": str(m["content"])} for m in ms if m.get("content")]
                if len(clean_m) >= 2 and any(m["role"] == "assistant" for m in clean_m):
                    out.write(json.dumps({"id": str(uid), "messages": clean_m}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"DONE tulu-3-sft-mixture: {n:,} conversations -> {out_p}")


def convert_openthoughts(data_dir: Path, overwrite: bool = False) -> None:
    import pyarrow.parquet as pq

    d = data_dir / "OpenThoughts-114k"
    out_p = d / "standardized_sft.jsonl"
    if not overwrite and out_p.exists() and out_p.stat().st_size > 100_000_000:
        print(f"SKIP OpenThoughts-114k ({out_p})")
        return
    pqs = sorted(d.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP OpenThoughts-114k (no parquet in {d})")
        return
    data_pqs = [p for p in pqs if "metadata" not in str(p)] or pqs
    n = 0
    seen_q = set()
    with open(out_p, "w", encoding="utf-8") as out:
        for fp in data_pqs:
            t = pq.read_table(fp)
            cols = t.column_names
            if "conversations" in cols:
                sys_col = t["system"].to_pylist() if "system" in cols else [""] * t.num_rows
                conv_col = t["conversations"].to_pylist()
                for sys_p, raw_c in zip(sys_col, conv_col):
                    cs = parse_obj(raw_c)
                    if not isinstance(cs, list) or len(cs) < 2:
                        continue
                    ms = []
                    if sys_p:
                        ms.append({"role": "system", "content": str(sys_p)})
                    q_key = None
                    for turn in cs:
                        fr = str(turn.get("from", turn.get("role", ""))).lower()
                        val = str(turn.get("value", turn.get("content", "")))
                        role = "user" if fr in ("user", "human") else ("assistant" if fr in ("assistant", "gpt", "model") else fr)
                        if role == "user" and q_key is None:
                            q_key = val[:200]
                        if val:
                            ms.append({"role": role, "content": val})
                    if q_key and q_key in seen_q:
                        continue
                    if q_key:
                        seen_q.add(q_key)
                    if len(ms) >= 2 and any(m["role"] == "assistant" for m in ms):
                        out.write(json.dumps({"id": f"ot_{n}", "messages": ms}, ensure_ascii=False) + "\n")
                        n += 1
    print(f"DONE OpenThoughts-114k: {n:,} conversations -> {out_p}")


def convert_commonsense170k(data_dir: Path, overwrite: bool = False) -> None:
    import pyarrow.parquet as pq

    d = data_dir / "commonsense_170k"
    out_p = d / "standardized_sft.jsonl"
    if not overwrite and out_p.exists() and out_p.stat().st_size > 10_000_000:
        print(f"SKIP commonsense_170k ({out_p})")
        return
    pqs = sorted(d.rglob("*.parquet"))
    if not pqs:
        print(f"SKIP commonsense_170k (no parquet in {d})")
        return
    n = 0
    with open(out_p, "w", encoding="utf-8") as out:
        for fp in pqs:
            t = pq.read_table(fp)
            insts = t["instruction"].to_pylist()
            inps = t["input"].to_pylist()
            outs = t["output"].to_pylist()
            for inst, inp, resp in zip(insts, inps, outs):
                u = f"{inst}\n{inp}".strip() if inp else str(inst).strip()
                a = str(resp).strip()
                if u and a:
                    ms = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                    out.write(json.dumps({"id": f"cs_{n}", "messages": ms}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"DONE commonsense_170k: {n:,} conversations -> {out_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert community SFT Parquet datasets into unified messages JSONL.")
    ap.add_argument(
        "--data_dir",
        default=os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"),
        help="Root directory holding dataset folders (default: $SUBPOLAR_DATA_DIR or data/datasets).",
    )
    ap.add_argument(
        "--datasets",
        default="all",
        help="Comma-separated datasets from {all,tulu3,openthoughts,commonsense170k}.",
    )
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing standardized_sft.jsonl files.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    all_names = ["commonsense170k", "openthoughts", "tulu3"]
    req = all_names if args.datasets.strip().lower() == "all" else [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    unknown = set(req) - set(all_names)
    if unknown:
        raise ValueError(f"Unknown dataset(s): {sorted(unknown)}; valid choices are {all_names} or 'all'.")

    dispatch = {
        "commonsense170k": convert_commonsense170k,
        "openthoughts": convert_openthoughts,
        "tulu3": convert_tulu3,
    }
    for name in req:
        dispatch[name](data_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
