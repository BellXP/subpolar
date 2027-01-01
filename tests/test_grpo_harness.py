# -*- coding: utf-8 -*-
"""CPU & optional GPU tests for the SubPolar Stage C GRPO / Dr.GRPO harness.

Covers:
  1. math_grader.py: nested \\boxed{} extraction, LaTeX/SymPy algebraic equivalence, non-match rejection,
     and 100% self-match over real Hendrycks MATH ground-truth solutions (if local dataset is present).
  2. train_grpo.py: Dr.GRPO & std group advantages, response EOS+pad masking, chunked logprob/entropy
     exactness vs full FP32 log_softmax, clipped surrogate (Clip-Higher) + k3 KL >= 0, exact
     micro-batch gradient equivalence across dr_grpo/token/seq norms, and CLI optimizer parity.
  3. run_grpo.sh: bash syntax and portable GPU guardrails (explicit GPUS, SUBPOLAR_EXCLUDED_GPUS).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
RL_DIR = os.path.join(REPO_ROOT, "examples", "rl")
SFT_DIR = os.path.join(REPO_ROOT, "examples", "sft")
for _p in (REPO_ROOT, RL_DIR, SFT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math_grader as MG  # noqa: E402
import train_grpo as TG  # noqa: E402


def test_math_grader_extraction_and_equivalence():
    """Verify nested \\boxed{} extraction, normalization, SymPy equivalence, and false-positive rejection."""
    assert MG.extract_boxed("Step 1: \\boxed{1}. Final: \\boxed{\\frac{\\sqrt{3}}{2}}.") == "\\frac{\\sqrt{3}}{2}"
    assert MG.extract_boxed("No box here") is None
    assert MG.extract_boxed("Answer: \\boxed 42") == "42"
    assert MG.extract_boxed("Answer: \\fbox{(3, -5)}") == "(3, -5)"

    eq_pairs = [
        ("1/2", "\\frac{1}{2}"),
        ("0.5", "\\dfrac12"),
        ("\\frac{\\sqrt{8}}{2}", "\\sqrt{2}"),
        ("2\\sqrt{3}", "\\sqrt{12}"),
        ("x = 42", "42"),
        ("1,000", "1000"),
        ("45^\\circ", "45"),
        ("(1/2, \\frac{3}{4})", "(0.5, 0.75)"),
        ("\\left( -3, 2 \\right)", "(-3,2)"),
        ("25\\%", "0.25"),
        ("\\text{Yes}", "yes"),
        ("x^2 + 2x + 1", "(x+1)^2"),
        ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}"),
    ]
    for a, b in eq_pairs:
        assert MG.math_equal(a, b), f"Expected equal: {a!r} vs {b!r}"
        assert MG.math_equal(b, a), f"Expected symmetric equal: {b!r} vs {a!r}"

    neq_pairs = [
        ("1/2", "1/3"),
        ("42", "43"),
        ("(1, 2)", "(2, 1)"),
        ("x+1", "x-1"),
        ("x=", "5"),
        ("=", "5"),
        ("", "0"),
        (None, "0"),
    ]
    for a, b in neq_pairs:
        assert not MG.math_equal(a, b), f"Expected NOT equal: {a!r} vs {b!r}"

    rew_ok, pred_ok = MG.grade_response("Therefore the answer is \\boxed{\\frac{2}{4}}.", "0.5")
    assert rew_ok == 1.0 and pred_ok == "\\frac{2}{4}"
    rew_no, pred_no = MG.grade_response("Therefore 0.5", "0.5")
    assert rew_no == 0.0 and pred_no is None


def test_hendrycks_math_dataset_self_match():
    """If persistent Hendrycks MATH JSONL exists, verify 100% extraction and self-match + stratified MATH-500."""
    if not os.path.exists(os.path.join(MG.DEFAULT_MATH_DIR, "test.jsonl")):
        pytest.skip("Persistent Hendrycks MATH dataset not present on this host")
    test_500 = MG.load_math500_stratified(n=500, seed=42)
    assert len(test_500) == 500
    # Determinism check
    test_500_b = MG.load_math500_stratified(n=500, seed=42)
    assert [x["problem"] for x in test_500] == [x["problem"] for x in test_500_b]
    # 100% self-match on all 500 ground-truth solutions
    for item in test_500:
        r, pred = MG.grade_response(item["solution"], item["answer"])
        assert r == 1.0 and pred == item["answer"], f"Self-match failed on {item['answer']!r}"
    # Level filtering check
    train_l35 = MG.load_hendrycks_math(split="train", min_level=3, max_level=5)
    assert len(train_l35) > 5000 and all(3 <= x["level_num"] <= 5 for x in train_l35)


def test_grpo_advantages_masks_and_chunked_logprobs():
    """Verify Dr.GRPO/std advantages, EOS+pad masking, and chunked logprob/entropy exactness."""
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    adv_dr = TG.compute_group_advantages(rewards, "dr_grpo")
    assert torch.allclose(adv_dr[0], torch.tensor([0.5, -0.5, 0.5, -0.5]))
    assert torch.allclose(adv_dr[1], torch.zeros(4))
    assert torch.allclose(adv_dr[2], torch.zeros(4))

    adv_std = TG.compute_group_advantages(rewards, "std")
    assert torch.allclose(adv_std[0], torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-6)
    assert torch.allclose(adv_std[1], torch.zeros(4))
    assert bool(torch.isfinite(adv_std).all())

    # Mask keeps first EOS (99) as 1.0, masks strictly after EOS as 0.0, and masks distinct pad (0) as 0.0
    resp_ids = torch.tensor([[5, 6, 99, 0, 0], [7, 8, 9, 10, 0], [99, 99, 0, 0, 0]])
    mask = TG.build_response_mask(resp_ids, eos_token_ids=(99,), pad_token_id=0)
    expected_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    assert torch.equal(mask, expected_mask)

    # Chunked logprob + entropy vs exact unchunked FP32 log_softmax
    torch.manual_seed(17)
    logits = torch.randn(3, 19, 128, dtype=torch.bfloat16)
    targets = torch.randint(0, 128, (3, 19))
    lp_c, ent_c = TG.gather_token_logprobs_and_entropy(logits, targets, chunk_size=7)
    lsm = F.log_softmax(logits.float(), dim=-1)
    lp_ref = lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ent_ref = -(lsm.exp() * lsm).sum(dim=-1)
    assert (lp_c - lp_ref).abs().max().item() < 1e-6
    assert (ent_c - ent_ref).abs().max().item() < 1e-5


def test_grpo_loss_clip_kl_and_microbatch_exactness():
    """Verify Clip-Higher asymmetric bounds, k3 KL >= 0, and exact micro-batch equivalence across all 3 norms."""
    torch.manual_seed(29)
    B, T = 7, 15  # intentionally odd B=7 not divisible by micro_bs=3!
    old_lp = -torch.rand(B, T) - 0.5
    ref_lp = old_lp + 0.1 * torch.randn(B, T)
    mask = (torch.arange(T).unsqueeze(0) < torch.tensor([15, 10, 8, 12, 5, 14, 9]).unsqueeze(1)).float()
    adv = torch.tensor([0.5, -0.5, 0.25, -0.75, 0.5, 0.0, -0.25])

    # Check clip-higher triggers above 1.28 (not 1.25) for adv > 0
    lp_hi = old_lp.clone()
    lp_hi[0] = old_lp[0] + math.log(1.25)  # within 1.28 clip_high -> NOT clipped
    _, st_in = TG.grpo_policy_loss(lp_hi, old_lp, mask, adv, clip_low=0.20, clip_high=0.28)
    assert st_in["clip_frac"] == 0.0
    lp_hi[0] = old_lp[0] + math.log(1.35)  # above 1.28 -> clipped on row 0
    _, st_out = TG.grpo_policy_loss(lp_hi, old_lp, mask, adv, clip_low=0.20, clip_high=0.28)
    assert st_out["clip_frac"] > 0.0

    # Check exact full-batch vs uneven micro-batch gradient parity for dr_grpo / token / seq + KL
    for norm in ("dr_grpo", "token", "seq"):
        lp_full = (old_lp + 0.15 * torch.randn(B, T)).detach().requires_grad_(True)
        loss_full, st_full = TG.grpo_policy_loss(
            lp_full, old_lp, mask, adv, loss_norm=norm, max_new_tokens=32, ref_logp=ref_lp, kl_coef=0.05
        )
        assert st_full["kl_ref"] >= 0.0
        loss_full.backward()

        lp_mb = lp_full.detach().clone().requires_grad_(True)
        tot_toks = float(mask.sum().item())
        acc_loss = 0.0
        for s0 in range(0, B, 3):
            e0 = min(s0 + 3, B)
            ml, _ = TG.grpo_policy_loss(
                lp_mb[s0:e0], old_lp[s0:e0], mask[s0:e0], adv[s0:e0],
                loss_norm=norm, max_new_tokens=32, ref_logp=ref_lp[s0:e0], kl_coef=0.05,
            )
            w = (float(mask[s0:e0].sum().item()) / tot_toks) if norm == "token" else ((e0 - s0) / float(B))
            (ml * w).backward()
            acc_loss += float(ml.detach().item()) * w

        assert abs(acc_loss - float(loss_full.detach().item())) < 1e-6, f"{norm}: loss mismatch"
        assert (lp_mb.grad - lp_full.grad).abs().max().item() < 1e-6, f"{norm}: grad mismatch"


def test_grpo_cli_parse_and_runner_gpu_guardrails():
    """Verify train_grpo.py CLI parsing, Curv/Null rejection, and run_grpo.sh cluster GPU guardrails."""
    for bad in ("--curv_beta2", "--null_rank"):
        with pytest.raises(SystemExit):
            TG.parse_args(["--lr", "2e-5", bad, "1"])

    args = TG.parse_args([
        "--optimizer", "subpolar", "--lr", "2e-5", "--rank", "64",
        "--soft_spec_alpha", "0.15",
        "--embed_opt", "adafactor", "--embed_rank", "16", "--embed_lr", "1e-5",
        "--layerwise_step", "2", "--log_drift", "1", "--stop_at_step", "30",
    ])
    assert args.optimizer == "subpolar" and args.lr == 2e-5 and args.aux_adamw_lr == 2e-5
    assert args.embed_opt == "adafactor" and args.vocab_rank == 16 and args.vocab_lr == 1e-5
    assert args.layerwise_step == 2 and args.log_drift == 1 and args.stop_at_step == 30

    script = os.path.join(RL_DIR, "run_grpo.sh")
    assert subprocess.run(["bash", "-n", script], check=False).returncode == 0

    env_unset = os.environ.copy()
    env_unset.pop("GPUS", None)
    r1 = subprocess.run(["bash", script, "/dev/null"], env=env_unset, capture_output=True, text=True)
    assert r1.returncode == 2 and "GPUS" in r1.stderr

    env_bad = os.environ.copy()
    env_bad["GPUS"] = "0 5"
    env_bad["SUBPOLAR_EXCLUDED_GPUS"] = "4,5,6,7"
    r2 = subprocess.run(["bash", script, "/dev/null"], env=env_bad, capture_output=True, text=True)
    assert r2.returncode == 2 and "SUBPOLAR_EXCLUDED_GPUS" in r2.stderr



def test_grpo_skipped_zero_entropy_null_and_drift_summary(tmp_path):
    """Verify skipped_zero=1 produces entropy=None (JSON null) and DriftTracker skipped=True produces None updates."""
    import json
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from drift_tracker import DriftTracker

    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    m = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16)
    dt = DriftTracker(m)

    # Step 1: skipped_zero == 1 -> entropy None, upd_* None
    ent_acc = None
    ent_hist = []
    sum_skips = 1
    d1 = dt.step_end(1, skipped=True)
    rec1 = dict(step=1, skipped_zero=1, entropy=(round(ent_acc, 4) if ent_acc is not None else None), **d1)
    assert rec1["entropy"] is None
    assert rec1["upd_spec_mean"] is None and rec1["upd_frob_mean"] is None

    # Step 2: real update -> float entropy & float upd_*
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt.zero_grad(set_to_none=True)
    x = torch.randint(0, 64, (2, 8))
    m(input_ids=x, labels=x).loss.backward()
    opt.step()
    ep_ent = 0.4215
    ent_acc = ep_ent
    ent_hist.append(ep_ent)
    d2 = dt.step_end(2, skipped=False)
    rec2 = dict(step=2, skipped_zero=0, entropy=(round(ent_acc, 4) if ent_acc is not None else None), **d2)
    assert isinstance(rec2["entropy"], float) and rec2["entropy"] == 0.4215
    assert isinstance(rec2["upd_spec_mean"], float) and rec2["upd_spec_mean"] > 0.0

    jf = tmp_path / "metrics.jsonl"
    jf.write_text(json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n", encoding="utf-8")
    loaded1, loaded2 = [json.loads(line) for line in jf.read_text(encoding="utf-8").splitlines()]
    assert loaded1["entropy"] is None and loaded2["entropy"] == 0.4215

    summary = dict(
        mean_entropy=(round(sum(ent_hist) / len(ent_hist), 4) if ent_hist else None),
        skips=int(sum_skips),
        final_drift_per_probe=dt.final_summary(),
    )
    assert summary["mean_entropy"] == 0.4215 and summary["skips"] == 1
    assert len(summary["final_drift_per_probe"]) == 6
    for pinfo in summary["final_drift_per_probe"].values():
        assert len(pinfo["top64_sv"]) <= 64
def test_math_grader_answer_line_fallback_and_sympy_timeout(monkeypatch):
    """Verify Answer:-line fallback, non-answer skipping, and _try_sympy_equal SIGALRM timeout guard."""
    assert MG.grade_response("Reasoning...\nAnswer: 34", "34") == (1.0, "34")
    assert MG.grade_response("Reasoning...\nAnswer: $34$", "34") == (1.0, "34")
    assert MG.grade_response("Final Answer: **42**.", "42") == (1.0, "42")
    assert MG.grade_response("Answer: Let's think step by step.\nWork...\nAnswer: $34$", "34") == (1.0, "34")
    assert MG.grade_response("Therefore 0.5", "0.5") == (0.0, None)
    assert MG.grade_response("Answer: Let's think step by step.", "0") == (0.0, None)

    import signal
    import time
    import sympy as sp

    if hasattr(signal, "SIGALRM"):
        def _slow_simplify(*args, **kwargs):
            time.sleep(3.0)
            return 0

        monkeypatch.setattr(sp, "simplify", _slow_simplify)
        t0 = time.monotonic()
        res = MG._try_sympy_equal("x^2 + 2x + 1", "(x+1)^2", timeout_s=1)
        elapsed = time.monotonic() - t0
        assert res is False
        assert elapsed < 2.2


def test_format_grpo_prompt_native_vs_base():
    """Verify format_grpo_prompt uses chat template only when native, and uses Question/Answer completion for Base."""
    class _DummyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return f"<chat>{msgs[0]['content']}|{msgs[1]['content']}</chat>"

    tok = _DummyTok()
    out_chat = TG.format_grpo_prompt(tok, "What is 2+2?", has_native_chat_template=True)
    assert out_chat == f"<chat>{MG.SYSTEM_PROMPT}|What is 2+2?</chat>"

    out_base = TG.format_grpo_prompt(tok, "What is 2+2?", has_native_chat_template=False)
    assert out_base == (
        "Question: What is 2+2?\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        "Answer: Let's think step by step.\n"
    )

    out_base_with_box = TG.format_grpo_prompt(tok, "Compute 2+2 in \\boxed{}.", has_native_chat_template=False)
    assert out_base_with_box == "Question: Compute 2+2 in \\boxed{}.\nAnswer: Let's think step by step.\n"
