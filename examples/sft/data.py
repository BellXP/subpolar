"""SFT data pipeline for SubPolar (Qwen3 / Llama-3 chat templates).

Dataset paths default to ``$SUBPOLAR_DATA_DIR`` (or ``data/datasets`` relative to the
working directory). Individual loader functions also accept an explicit ``data_dir``
argument.
"""
from __future__ import annotations

import json
import os
import random
import re

import torch


def _resolve_data_dir(data_dir: str | os.PathLike | None = None) -> str:
    if data_dir is not None:
        return os.fspath(data_dir)
    return os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets")


DEFAULT_DATA_DIR = _resolve_data_dir()
GSM8K_TEST = os.path.join(DEFAULT_DATA_DIR, "gsm8k", "test.jsonl")
GENERAL_NLL_JSONL = os.path.join(
    DEFAULT_DATA_DIR,
    "hf_jsonl",
    "dolma3_dolmino_mix-100B-1125",
    "dolmino_00000.jsonl",
)
CALC_RE = re.compile(r"<<[^>]*>>")

_STANDARDIZED_SFT_RELPATHS = {
    "tulu3": os.path.join("tulu-3-sft-mixture", "standardized_sft.jsonl"),
    "openthoughts": os.path.join("OpenThoughts-114k", "standardized_sft.jsonl"),
    "commonsense170k": os.path.join("commonsense_170k", "standardized_sft.jsonl"),
}
STANDARDIZED_SFT_PATHS = {
    k: os.path.join(DEFAULT_DATA_DIR, rel) for k, rel in _STANDARDIZED_SFT_RELPATHS.items()
}
NEMOTRON_MATH_GLOB = os.path.join(
    DEFAULT_DATA_DIR,
    "Nemotron-Post-Training-Dataset-v2",
    "data",
    "math-*.parquet",
)


def clean_gsm8k_answer(ans: str) -> str:
    """Strip calculator annotations ``<<...>>`` while preserving CoT and trailing ``#### N``."""
    ans = CALC_RE.sub("", ans)
    return ans.strip()


def load_gsm8k_train():
    import datasets

    ds = datasets.load_dataset("openai/gsm8k", "main", split="train")
    return [{"question": q, "answer": clean_gsm8k_answer(a)} for q, a in zip(ds["question"], ds["answer"])]


def load_gsm8k_test(data_dir: str | os.PathLike | None = None):
    path = os.path.join(_resolve_data_dir(data_dir), "gsm8k", "test.jsonl")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append({"question": d["question"], "answer": d["answer"]})
    return out


def load_general_nll(n=2048, seed=1337, max_chars=4000, data_dir: str | os.PathLike | None = None):
    """Load held-out general-domain text snippets (first ``n`` lines of dolmino shard 00000)."""
    path = os.path.join(
        _resolve_data_dir(data_dir),
        "hf_jsonl",
        "dolma3_dolmino_mix-100B-1125",
        "dolmino_00000.jsonl",
    )
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            d = json.loads(line)
            t = d.get("text") or d.get("content") or ""
            if t:
                out.append(t[:max_chars])
    rng = random.Random(seed)
    rng.shuffle(out)
    return out


LLAMA3_CHAT_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- for message in messages -%}"
    "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}"
    "{%- endif -%}"
)

GENERIC_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}{{ 'System: ' + message['content'] + '\n\n' }}"
    "{%- elif message['role'] == 'user' -%}{{ 'User: ' + message['content'] + '\n\n' }}"
    "{%- elif message['role'] == 'assistant' -%}{{ 'Assistant: ' + message['content'] + (eos_token or '\n\n') }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ 'Assistant: ' }}{%- endif -%}"
)


def ensure_chat_template_and_pad(tok):
    """Ensure base model tokenizers (e.g. Llama-3.1/3.2) have chat_template and pad_token_id."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if getattr(tok, "chat_template", None) is None:
        if "<|eot_id|>" in vocab:
            tok.chat_template = LLAMA3_CHAT_TEMPLATE
        else:
            tok.chat_template = GENERIC_CHAT_TEMPLATE
    if getattr(tok, "pad_token_id", None) is None:
        if "<|finetune_right_pad_id|>" in vocab:
            tok.pad_token = "<|finetune_right_pad_id|>"
            tok.pad_token_id = vocab["<|finetune_right_pad_id|>"]
        elif getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
    return tok


def gsm8k_to_messages(item):
    return [{"role": "user", "content": item["question"]}, {"role": "assistant", "content": item["answer"]}]


ASSISTANT_HEADER = "<|im_start|>assistant\n"


def _ids(tok, msgs, add_generation_prompt):
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_generation_prompt, return_dict=False)
    return [int(x) for x in out]


def _mask_assistant_spans(tok, full_ids, start_seq, end_id):
    labels = [-100] * len(full_ids)
    n = len(full_ids)
    k = len(start_seq)
    if k == 0 or end_id is None or end_id < 0:
        return None
    i = 0
    matched = False
    while i <= n - k:
        if full_ids[i : i + k] == start_seq:
            j = i + k
            while j < n and full_ids[j] != end_id:
                labels[j] = full_ids[j]
                j += 1
            if j < n and full_ids[j] == end_id:
                labels[j] = full_ids[j]
                j += 1
            matched = True
            i = j
        else:
            i += 1
    return labels if matched else None


def build_sft_batch(tok, items, max_len=768, add_think=True):
    """Build an SFT batch (list of 1-D LongTensors); compute loss only on assistant turns."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    qwen_seq = tok.encode("<|im_start|>assistant\n", add_special_tokens=False) if "<|im_start|>" in vocab else None
    qwen_end = vocab.get("<|im_end|>")
    llama_seq = (
        tok.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
        if "<|start_header_id|>" in vocab
        else None
    )
    llama_end = vocab.get("<|eot_id|>")

    ids_list, labels_list = [], []
    for it in items:
        msgs = it["messages"] if "messages" in it else gsm8k_to_messages(it)
        full_ids = _ids(tok, msgs, add_generation_prompt=False)
        asst_indices = [idx for idx, m in enumerate(msgs) if m.get("role") == "assistant"]
        if len(asst_indices) == 1 and asst_indices[0] == len(msgs) - 1:
            prompt_ids = _ids(tok, msgs[:-1], add_generation_prompt=True)
            labels = list(full_ids)
            for i in range(min(len(prompt_ids), len(full_ids))):
                labels[i] = -100
        else:
            labels = None
            if qwen_seq and qwen_end is not None:
                labels = _mask_assistant_spans(tok, full_ids, qwen_seq, qwen_end)
            if labels is None and llama_seq and llama_end is not None:
                labels = _mask_assistant_spans(tok, full_ids, llama_seq, llama_end)
            if labels is None:
                labels = [-100] * len(full_ids)
                for idx_m in asst_indices:
                    p_ids = _ids(tok, msgs[:idx_m], add_generation_prompt=True)
                    a_ids = _ids(tok, msgs[: idx_m + 1], add_generation_prompt=False)
                    for pos in range(len(p_ids), min(len(a_ids), len(full_ids))):
                        labels[pos] = full_ids[pos]
        ids_list.append(torch.tensor(full_ids[:max_len], dtype=torch.long))
        labels_list.append(torch.tensor(labels[:max_len], dtype=torch.long))
    return ids_list, labels_list


def pad_batch(ids_list, labels_list, pad_id):
    maxlen = max(len(x) for x in ids_list)
    n = len(ids_list)
    input_ids = torch.full((n, maxlen), pad_id, dtype=torch.long)
    labels = torch.full((n, maxlen), -100, dtype=torch.long)
    attn = torch.zeros((n, maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(ids_list, labels_list)):
        L = len(ids)
        input_ids[i, :L] = ids
        labels[i, :L] = lab
        attn[i, :L] = 1
    return input_ids, labels, attn


def collate_sft(tok, batch_items, max_len=768):
    ids_list, labels_list = build_sft_batch(tok, batch_items, max_len=max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return pad_batch(ids_list, labels_list, pad_id)


def build_general_batch(tok, texts, max_len=1024):
    """Tokenize raw text for teacher-forced general-domain NLL evaluation."""
    ids_list = [torch.tensor(tok(t, add_special_tokens=False)["input_ids"][:max_len], dtype=torch.long) for t in texts]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    input_ids, labels, attn = pad_batch(ids_list, ids_list, pad_id)
    return input_ids, labels, attn


def _norm_num(s: str) -> str:
    s = str(s).strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
        if not (f == f and abs(f) != float("inf")):
            return ""
        return str(int(f)) if f == int(f) else repr(f)
    except ValueError:
        return ""


def extract_pred(text: str):
    """Extract the numeric answer after '#### N', falling back to the last number."""
    m = re.findall(r"####\s*([\-0-9\.,]+)", text)
    if m:
        return _norm_num(m[-1])
    nums = re.findall(r"[\-]?\d[\d,]*\.?\d*", text)
    return _norm_num(nums[-1]) if nums else ""


def extract_gold(ans: str):
    m = re.findall(r"####\s*([\-0-9\.,]+)", ans)
    return _norm_num(m[-1]) if m else ""


def em(pred: str, gold: str) -> int:
    p, g = _norm_num(pred), _norm_num(gold)
    return int(p != "" and p == g)


def load_nemotron_math(
    n=8000,
    max_tokens=1024,
    tok=None,
    seed=1337,
    data_dir: str | os.PathLike | None = None,
):
    """Read Nemotron math Parquet shards, filtering by chat-template token length <= max_tokens."""
    import glob
    import pyarrow.parquet as pq

    pattern = os.path.join(
        _resolve_data_dir(data_dir),
        "Nemotron-Post-Training-Dataset-v2",
        "data",
        "math-*.parquet",
    )
    items = []
    files = sorted(glob.glob(pattern))
    for f in files:
        t = pq.read_table(f, columns=["messages"])
        for r in t.column("messages").to_pylist():
            msgs = [m for m in r if m["role"] in ("user", "assistant")]
            if len(msgs) != 2:
                continue
            items.append({"question": msgs[0]["content"], "answer": msgs[1]["content"]})
            if len(items) >= n * 3:
                break
        if len(items) >= n * 3:
            break
    out = []
    for it in items:
        if tok is not None and len(_ids(tok, gsm8k_to_messages(it), False)) > max_tokens:
            continue
        out.append(it)
        if len(out) >= n:
            break
    return out


def boxed_pred(text: str) -> str:
    """Extract the last ``\\boxed{...}`` expression (supporting nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        m = re.findall(r"([\-0-9\.,]+)\s*$", text.strip())
        return _norm_num(m[-1]) if m else ""
    i = idx + len("\\boxed{")
    depth, j = 1, i
    while j < len(text) and depth > 0:
        depth += (text[j] == "{") - (text[j] == "}")
        j += 1
    return text[i : j - 1].strip() if depth == 0 else text[i:].strip()


def boxed_em(pred: str, gold: str) -> int:
    p, g = pred.replace(" ", ""), gold.replace(" ", "")
    if p == g:
        return 1
    try:
        return int(abs(float(p) - float(g)) < 1e-6)
    except ValueError:
        return 0


def load_standardized_sft(
    name: str,
    n: int = 8000,
    max_tokens: int = 1024,
    tok=None,
    data_dir: str | os.PathLike | None = None,
):
    """Load standardized SFT JSONL (tulu3 / openthoughts / commonsense170k) keeping multi-turn messages."""
    key = str(name).lower()
    if key not in _STANDARDIZED_SFT_RELPATHS:
        raise ValueError(f"Unknown standardized SFT dataset: {name!r}")
    path = os.path.join(_resolve_data_dir(data_dir), _STANDARDIZED_SFT_RELPATHS[key])
    out = []
    cap = (int(n) * 3) if (n is not None and n > 0) else None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = [m for m in row.get("messages", []) if m.get("role") in ("system", "user", "assistant")]
            if not any(m.get("role") == "assistant" for m in msgs):
                continue
            if tok is not None and len(_ids(tok, msgs, False)) > max_tokens:
                continue
            out.append({"id": row.get("id"), "messages": msgs})
            if n is not None and n > 0 and len(out) >= n:
                break
            if cap is not None and len(out) >= cap:
                break
    return out
