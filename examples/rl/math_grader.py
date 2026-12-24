# -*- coding: utf-8 -*-
"""Exact Hendrycks MATH answer extraction, normalization, and SymPy equivalence grader.

Designed for offline GRPO / Dr.GRPO verifiable rewards on Qwen3 models:
  - Brace-balanced extraction of the final ``\\boxed{...}`` expression (nested braces safe).
  - Standard Hendrycks / Qwen-Math LaTeX normalization.
  - Multi-tier equivalence: exact normalized string -> numeric float/fraction ->
    elementwise tuple/list -> bounded SymPy symbolic simplification (hang-proof).
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import threading
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MATH_DIR = os.environ.get("SUBPOLAR_MATH_DIR", os.path.join(os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"), "hendrycks_math"))
SYSTEM_PROMPT = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{}."
)


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last brace-balanced ``\\boxed{...}`` (or ``\\fbox{...}``) in text."""
    if not text:
        return None
    idx = -1
    cmd_len = 0
    for cmd in ("\\boxed", "\\fbox"):
        pos = text.rfind(cmd)
        if pos > idx:
            idx = pos
            cmd_len = len(cmd)
    if idx < 0:
        return None

    i = idx + cmd_len
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return None

    if text[i] != "{":
        # Single-token fallback: e.g. \boxed 42
        m = re.match(r"([^\s$,.;!?]+)", text[i:])
        return m.group(1).strip() if m else None

    depth = 0
    start = i + 1
    for j in range(i, n):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return None


def _strip_outer_command(s: str, cmd: str) -> str:
    """Replace ``\\cmd{content}`` with ``content`` (brace-balanced)."""
    out = []
    i = 0
    n = len(s)
    needle = "\\" + cmd
    while i < n:
        if s.startswith(needle, i):
            j = i + len(needle)
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                depth = 0
                k = j
                while k < n:
                    if s[k] == "{":
                        depth += 1
                    elif s[k] == "}":
                        depth -= 1
                        if depth == 0:
                            out.append(s[j + 1 : k])
                            i = k + 1
                            break
                    k += 1
                else:
                    out.append(s[i:])
                    break
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _fix_fracs_and_sqrts(s: str) -> str:
    """Canonicalize shorthand ``\\frac12`` -> ``\\frac{1}{2}`` and ``\\sqrt2`` -> ``\\sqrt{2}``."""
    s = re.sub(r"\\(d|t|c)?frac", r"\\frac", s)
    # \frac followed by 2 single-char/signed args without braces
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![a-zA-Z])", r"\\sqrt{\1}", s)
    return s


def normalize_math_str(s: Optional[str]) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("\n", " ").replace("\r", " ")
    # Strip enclosing $...$ or \(...\)
    s = s.strip("$").strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\displaystyle", "").replace("\\textstyle", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "%").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    for cmd in ("text", "textrm", "mathrm", "mathbf", "textbf", "mbox", "operatorname"):
        s = _strip_outer_command(s, cmd)
    s = _fix_fracs_and_sqrts(s)
    # Remove thousands commas inside numbers (e.g. 1,000 -> 1000) without breaking coordinate tuples like (1, 2)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = s.rstrip(".").strip()
    # Collapse whitespace
    s = re.sub(r"\s+", "", s)
    # Remove redundant outer parentheses if balanced and not a tuple
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")" and "," not in s:
        depth = 0
        wraps = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            s = s[1:-1]
        else:
            break
    # Canonicalize 0.5 == .5
    s = re.sub(r"(^|[^\d])\.(\d)", r"\g<1>0.\2", s)
    return s


def _latex_to_sympy_str(s: str) -> str:
    """Convert simple LaTeX algebra into a SymPy-parseable expression string."""
    # Iteratively replace innermost \frac{A}{B} -> ((A)/(B))
    for _ in range(8):
        idx = s.find("\\frac{")
        if idx < 0:
            break
        # parse first {...}
        i = idx + 5
        depth = 0
        end1 = -1
        for k in range(i, len(s)):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    end1 = k
                    break
        if end1 < 0 or end1 + 1 >= len(s) or s[end1 + 1] != "{":
            break
        depth = 0
        end2 = -1
        for k in range(end1 + 1, len(s)):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    end2 = k
                    break
        if end2 < 0:
            break
        num = s[i + 1 : end1]
        den = s[end1 + 2 : end2]
        s = s[:idx] + f"(({num})/({den}))" + s[end2 + 1 :]

    # Iteratively replace \sqrt{A} -> sqrt(A) and \sqrt[n]{A} -> ((A)**(1/(n)))
    s = re.sub(r"\\sqrt\[([^\[\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    for _ in range(8):
        idx = s.find("\\sqrt{")
        if idx < 0:
            break
        i = idx + 5
        depth = 0
        end = -1
        for k in range(i, len(s)):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end < 0:
            break
        arg = s[i + 1 : end]
        s = s[:idx] + f"sqrt({arg})" + s[end + 1 :]

    s = s.replace("\\pi", "pi").replace("\\infty", "oo").replace("\\inf", "oo")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    if s.endswith("%"):
        s = f"(({s[:-1]})/100)"
    return s


def _try_float(s: str) -> Optional[float]:
    if not s or len(s) > 80:
        return None
    if s.endswith("%"):
        v = _try_float(s[:-1])
        return (v / 100.0) if v is not None else None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        pass
    # Simple a/b numeric fraction
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)/([+-]?\d+(?:\.\d+)?)", s)
    if m:
        den = float(m.group(2))
        if den != 0.0:
            return float(m.group(1)) / den
    return None


def _try_sympy_equal(a: str, b: str, timeout_s: int = 2) -> bool:
    if len(a) > 160 or len(b) > 160:
        return False
    # Reject obviously non-algebraic strings (long English words, inequalities, intervals)
    for x in (a, b):
        if any(tok in x for tok in ("<", ">", "\\le", "\\ge", "\\in", "\\cup", "\\cap", ";", ":")):
            return False
    use_alarm = (
        timeout_s > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    old_handler = None
    if use_alarm:
        def _alarm_handler(signum, frame):
            raise TimeoutError("SymPy equivalence check timed out")
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(int(timeout_s))
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        trans = standard_transformations + (implicit_multiplication_application, convert_xor)
        local_dict = {"pi": sp.pi, "e": sp.E, "i": sp.I, "sqrt": sp.sqrt, "oo": sp.oo}
        sa = _latex_to_sympy_str(a)
        sb = _latex_to_sympy_str(b)
        ea = parse_expr(sa, local_dict=local_dict, transformations=trans, evaluate=True)
        eb = parse_expr(sb, local_dict=local_dict, transformations=trans, evaluate=True)
        if ea == eb:
            return True
        diff = sp.simplify(ea - eb)
        if diff == 0:
            return True
        # Numerical check for constant radical/trig expressions
        if not (ea.free_symbols or eb.free_symbols):
            va = complex(ea.evalf(15))
            vb = complex(eb.evalf(15))
            if abs(va - vb) <= 1e-6 * max(1.0, abs(vb)):
                return True
    except Exception:
        return False
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    return False


def _split_top_level_commas(s: str) -> List[str]:
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def math_equal(pred: Optional[str], gold: Optional[str], tol: float = 1e-6) -> bool:
    """Return True iff predicted and gold math answers are mathematically equivalent."""
    if pred is None or gold is None:
        return False
    a = normalize_math_str(pred)
    b = normalize_math_str(gold)
    if not a or not b:
        return False
    if a == b:
        return True
    # Case-insensitive match for text answers (e.g. "Yes" vs "yes")
    if a.lower() == b.lower():
        return True

    # Strip leading "x=" from pred if gold does not contain "="
    if "=" in a and "=" not in b:
        a = a.split("=")[-1]
        if a == b:
            return True
    if "=" in b and "=" not in a:
        b = b.split("=")[-1]
        if a == b:
            return True
    if not a or not b:
        return False

    # Numeric comparison
    fa, fb = _try_float(a), _try_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= tol * max(1.0, abs(fb))

    # Tuple / interval / coordinate list matching: e.g. "(1,2)" vs "(1, 2)" or "1, 2"
    if (a[0], a[-1]) == (b[0], b[-1]) and a[0] in "([{" and a[-1] in ")]}":
        pa = _split_top_level_commas(a[1:-1])
        pb = _split_top_level_commas(b[1:-1])
        if len(pa) == len(pb) and len(pa) > 1:
            return all(math_equal(x, y, tol=tol) for x, y in zip(pa, pb))
    pa = _split_top_level_commas(a)
    pb = _split_top_level_commas(b)
    if len(pa) == len(pb) and len(pa) > 1:
        return all(math_equal(x, y, tol=tol) for x, y in zip(pa, pb))

    return _try_sympy_equal(a, b)


def extract_answer_line(text: str) -> Optional[str]:
    """Fallback extractor for DAPO-Math-17k explicit ``Answer: $Answer`` final-line format."""
    if not text:
        return None
    matches = re.findall(r"(?im)^\s*(?:final\s+)?answer\s*[:\uff1a]\s*(.+?)\s*$", text)
    for raw in reversed(matches):
        cand = raw.strip()
        for _ in range(4):
            prev = cand
            cand = cand.strip()
            if cand.startswith("**") and cand.endswith("**") and len(cand) > 4:
                cand = cand[2:-2].strip()
            if cand.startswith("__") and cand.endswith("__") and len(cand) > 4:
                cand = cand[2:-2].strip()
            if len(cand) >= 2 and cand[0] == cand[-1] and cand[0] in ("'", '"', "`"):
                cand = cand[1:-1].strip()
            if cand.startswith("$") and cand.endswith("$") and len(cand) >= 2:
                cand = cand[1:-1].strip()
            cand = cand.rstrip(".").strip()
            if cand == prev:
                break
        cand = cand.strip("$").strip()
        if not cand or len(cand) > 120:
            continue
        low = cand.lower()
        if low.startswith(("let's think", "let us think", "let us ", "let's ")):
            continue
        return cand
    return None


def grade_response(response_text: str, gold_answer: str) -> Tuple[float, Optional[str]]:
    """Extract final ``\\boxed{}`` (or fallback ``Answer:`` line) from response and return (1.0 or 0.0, extracted_pred)."""
    pred = extract_boxed(response_text)
    if pred is None:
        pred = extract_answer_line(response_text)
    if pred is None:
        return 0.0, None
    return (1.0 if math_equal(pred, gold_answer) else 0.0), pred


def load_hendrycks_math(
    split: str = "train",
    min_level: int = 1,
    max_level: int = 5,
    data_dir: str = DEFAULT_MATH_DIR,
) -> List[Dict[str, Any]]:
    """Load Hendrycks MATH from persistent JSONL and attach extracted gold ``answer`` and integer ``level_num``."""
    path = os.path.join(data_dir, f"{split}.jsonl")
    items: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lv_str = str(row.get("level", ""))
            m = re.search(r"(\d+)", lv_str)
            lv = int(m.group(1)) if m else 0
            if lv != 0 and not (min_level <= lv <= max_level):
                continue
            if lv == 0 and min_level > 1:
                continue
            ans = extract_boxed(row.get("solution", ""))
            if not ans:
                continue
            items.append(
                dict(
                    problem=row["problem"],
                    solution=row["solution"],
                    answer=ans,
                    subject=row.get("subject", "unknown"),
                    level=lv_str,
                    level_num=lv,
                )
            )
    return items


def load_math500_stratified(
    n: int = 500,
    seed: int = 42,
    data_dir: str = DEFAULT_MATH_DIR,
) -> List[Dict[str, Any]]:
    """Deterministic stratified n-problem subset of Hendrycks MATH test (proportional across subject x level)."""
    import random

    all_test = load_hendrycks_math(split="test", min_level=1, max_level=5, data_dir=data_dir)
    if n >= len(all_test):
        return all_test
    buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for item in all_test:
        buckets.setdefault((item["subject"], item["level_num"]), []).append(item)

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    remainders: List[Tuple[float, Tuple[str, int], List[Dict[str, Any]]]] = []
    total = float(len(all_test))
    for key in sorted(buckets):
        grp = list(buckets[key])
        rng.shuffle(grp)
        exact = (len(grp) / total) * n
        take = int(exact)
        selected.extend(grp[:take])
        remainders.append((exact - take, key, grp[take:]))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    need = n - len(selected)
    for _, _, rem in remainders:
        if need <= 0:
            break
        if rem:
            selected.append(rem[0])
            need -= 1
    rng.shuffle(selected)
    return selected[:n]
