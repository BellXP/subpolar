#!/usr/bin/env python3
"""Multiprocessing Rust-backed Qwen3 uint32 tokenizer for FineWeb-Edu JSONL shards.

Produces inside --out_dir:
  1. val.bin       (--val_tokens uint32 tokens, from the final shard)
  2. train_4b.bin  (--train_4b_tokens uint32 tokens, optional prefix snapshot)
  3. train_22b.bin (--train_22b_tokens uint32 tokens, full pretraining binary)
  4. meta.json     (tokenizer provenance, counts, dtype)
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

_G_TOK = None
_G_EOS = 151643


def _load_tokenizer(tok_spec: str):
    from tokenizers import Tokenizer

    p = Path(tok_spec)
    if p.is_file():
        return Tokenizer.from_file(str(p))
    if p.is_dir() and (p / "tokenizer.json").is_file():
        return Tokenizer.from_file(str(p / "tokenizer.json"))
    return Tokenizer.from_pretrained(tok_spec)


def _init_worker(tok_spec: str, eos_token_id: int) -> None:
    global _G_TOK, _G_EOS
    _G_TOK = _load_tokenizer(tok_spec)
    _G_EOS = int(eos_token_id)


def _tokenize_shard(args):
    import numpy as np

    shard_path, max_tokens = args
    tok = _G_TOK
    eos = _G_EOS
    chunks = []
    total = 0
    batch = []
    with open(shard_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("content") or ""
            if not txt:
                continue
            batch.append(txt)
            if len(batch) >= 2048:
                encs = tok.encode_batch(batch, add_special_tokens=False)
                arrs = []
                for e in encs:
                    ids = e.ids
                    if ids:
                        arrs.extend(ids)
                        arrs.append(eos)
                if arrs:
                    a = np.asarray(arrs, dtype=np.uint32)
                    chunks.append(a)
                    total += len(a)
                batch.clear()
                if max_tokens and total >= max_tokens:
                    break
        if batch and (not max_tokens or total < max_tokens):
            encs = tok.encode_batch(batch, add_special_tokens=False)
            arrs = []
            for e in encs:
                ids = e.ids
                if ids:
                    arrs.extend(ids)
                    arrs.append(eos)
            if arrs:
                a = np.asarray(arrs, dtype=np.uint32)
                chunks.append(a)
                total += len(a)
    if not chunks:
        return np.empty(0, dtype=np.uint32)
    out = np.concatenate(chunks)
    if max_tokens and len(out) > max_tokens:
        out = out[:max_tokens]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenize FineWeb-Edu JSONL shards into uint32 binaries.")
    ap.add_argument(
        "--shard_dir",
        default=os.environ.get("SUBPOLAR_FINEWEB_SHARDS", "data/fineweb-edu-100B/jsonl_shards"),
        help="Directory containing fineweb_shard_*.jsonl files.",
    )
    ap.add_argument(
        "--out_dir",
        default=os.environ.get("SUBPOLAR_FINEWEB_OUT", "data/fineweb-edu-qwen3-u32"),
        help="Output directory for val.bin / train_4b.bin / train_22b.bin.",
    )
    ap.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-4B-Base",
        help="Path to tokenizer.json, local model directory, or HuggingFace repo ID.",
    )
    ap.add_argument("--eos_token_id", type=int, default=151643, help="EOS token ID appended after each document.")
    ap.add_argument("--val_tokens", type=int, default=20_000_000)
    ap.add_argument("--train_4b_tokens", type=int, default=4_000_000_000)
    ap.add_argument("--train_22b_tokens", type=int, default=22_000_000_000)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    ap.add_argument("--min_shards", type=int, default=2)
    ap.add_argument("--shard_glob", default="fineweb_shard_*.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(glob.glob(str(shard_dir / args.shard_glob)))
    if len(shards) < args.min_shards:
        raise RuntimeError(f"Expected >={args.min_shards} shards in {shard_dir}, found {len(shards)}")

    tok_probe = _load_tokenizer(args.tokenizer)
    vocab_size = int(tok_probe.get_vocab_size())
    del tok_probe
    print(f"Found {len(shards)} shards; tokenizer={args.tokenizer} (vocab={vocab_size})", flush=True)

    val_path = out_dir / "val.bin"
    if not val_path.exists() or val_path.stat().st_size < args.val_tokens * 4:
        print(f"Building {val_path} from {shards[-1]}...", flush=True)
        _init_worker(args.tokenizer, args.eos_token_id)
        val_arr = _tokenize_shard((shards[-1], args.val_tokens))
        tmp_val = out_dir / "val.bin.tmp"
        val_arr.tofile(tmp_val)
        tmp_val.replace(val_path)
        print(
            f"DONE val.bin: {len(val_arr):,} uint32 tokens ({val_path.stat().st_size / 1e6:.1f} MB) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )
    else:
        print(f"SKIP val.bin (already exists: {val_path.stat().st_size // 4:,} tokens)", flush=True)

    train_4b_path = out_dir / "train_4b.bin"
    train_22b_path = out_dir / "train_22b.bin"
    target_4b = int(args.train_4b_tokens)
    target_22b = int(args.train_22b_tokens)
    if (
        train_22b_path.exists()
        and train_22b_path.stat().st_size >= target_22b * 4
        and (target_4b <= 0 or train_4b_path.exists())
    ):
        print("SKIP train_4b.bin & train_22b.bin (already complete)", flush=True)
        return

    train_shards = [(s, 0) for s in shards[:-1]]
    written = 0
    snap_4b_done = target_4b <= 0 or (train_4b_path.exists() and train_4b_path.stat().st_size >= target_4b * 4)
    tmp_22b = out_dir / "train_22b.bin.tmp"
    tmp_4b = out_dir / "train_4b.bin.tmp"

    f22 = open(tmp_22b, "wb")
    f4 = None if snap_4b_done else open(tmp_4b, "wb")

    with mp.Pool(
        processes=max(1, int(args.workers)),
        initializer=_init_worker,
        initargs=(args.tokenizer, args.eos_token_id),
    ) as pool:
        for idx, arr in enumerate(pool.imap(_tokenize_shard, train_shards, chunksize=1), 1):
            if len(arr) == 0:
                continue
            if f4 is not None:
                need4 = target_4b - written
                if need4 > 0:
                    arr[:need4].tofile(f4)
                if written + len(arr) >= target_4b:
                    f4.flush()
                    f4.close()
                    f4 = None
                    tmp_4b.replace(train_4b_path)
                    print(
                        f"READY train_4b.bin ({target_4b:,} tokens, {train_4b_path.stat().st_size / 1e9:.2f} GB) "
                        f"at {time.time() - t0:.1f}s!",
                        flush=True,
                    )

            need22 = target_22b - written
            if need22 <= len(arr):
                arr[:need22].tofile(f22)
                written += need22
                break
            else:
                arr.tofile(f22)
                written += len(arr)

            if idx % 10 == 0:
                rate = written / max(time.time() - t0, 1e-3) / 1e6
                print(f"[shard {idx}] written={written / 1e9:.2f}B tokens ({rate:.1f}M tok/s)", flush=True)

    if f4 is not None:
        f4.flush()
        f4.close()
        tmp_4b.replace(train_4b_path)

    f22.flush()
    f22.close()
    tmp_22b.replace(train_22b_path)
    meta = dict(
        tokenizer=str(args.tokenizer),
        vocab_size=vocab_size,
        eos_token_id=int(args.eos_token_id),
        dtype="uint32",
        val_tokens=int(val_path.stat().st_size // 4),
        train_4b_tokens=int(train_4b_path.stat().st_size // 4) if train_4b_path.exists() else 0,
        train_22b_tokens=int(train_22b_path.stat().st_size // 4),
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"ALL_TOKENIZATION_COMPLETE: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
