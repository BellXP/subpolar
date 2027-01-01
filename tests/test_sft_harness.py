# -*- coding: utf-8 -*-
"""Tests for the SubPolar SFT harness: optimizer construction, cross-object determinism,
hidden-2D vs auxiliary (vocab embed/lm_head + 1D) state byte accounting, and cluster GPU guardrails."""

from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
SFT_DIR = os.path.join(REPO_ROOT, "examples", "sft")
for _p in (REPO_ROOT, SFT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_sft as ts


class _TinySFTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 32)
        self.layer0_q = nn.Linear(32, 32, bias=False)
        self.layer0_up = nn.Linear(32, 64, bias=False)
        self.norm = nn.LayerNorm(32)
        self.lm_head = nn.Linear(32, 32, bias=False)


class _TinyTiedSFTModel(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 32):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layer0_q = nn.Linear(d_model, d_model, bias=False)
        self.layer0_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie weights exactly as in Qwen3-4B
        self.lm_head.weight = self.embed_tokens.weight


def _make_args(optimizer: str, **kw):
    base = dict(
        optimizer=optimizer,
        lr=3e-4,
        aux_adamw_lr=1e-4,
        weight_decay=0.0,
        beta1=0.9,
        soft_spec_alpha=0.0,
        embed_opt="adamw",
        vocab_lr=None,
        vocab_rank=8,
        vocab_soft_spec_alpha=0.15,
        muon_momentum=0.95,
        rank=8,
        rank_rule="fixed",
        sft_rms_match=0,
        update_proj_gap=200,
        opt_scale=1.0,
        seed=1337,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_sft_build_optimizer_and_separate_2d_state_bytes():
    """All SFT optimizers construct cleanly, step deterministically, and separate hidden-2D vs total state."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opts = ["adamw", "muon", "galore", "apollo"]
    if dev.type == "cuda":
        opts.append("subpolar")

    for name in opts:
        torch.manual_seed(11)
        m1 = _TinySFTModel().to(device=dev, dtype=torch.bfloat16)
        m2 = _TinySFTModel().to(device=dev, dtype=torch.bfloat16)
        m2.load_state_dict(m1.state_dict())

        h1 = ts.hidden_2d_modules(m1)
        h2 = ts.hidden_2d_modules(m2)
        assert len(h1) == 2  # hidden 2D Linear weights only (excludes vocab embed & lm_head)

        o1 = ts.build_optimizer(_make_args(name), m1, h1)
        o2 = ts.build_optimizer(_make_args(name), m2, h2)

        for _ in range(3):
            g_seed = torch.Generator(device=dev).manual_seed(99)
            for p1, p2 in zip(m1.parameters(), m2.parameters()):
                g = torch.randn(p1.shape, generator=g_seed, device=dev, dtype=torch.bfloat16) * 0.05
                p1.grad = g.clone()
                p2.grad = g.clone()
            o1.step()
            o2.step()

        # Exact determinism across distinct Python objects (no ASLR id(p) RNG leak)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1.detach(), p2.detach()), f"{name} non-deterministic across distinct param ids"

        s2d, tot = ts.compute_sft_state_bytes(o1, [m.weight for _, m in h1])
        assert 0 < s2d < tot, f"{name}: expected 0 < state_2d ({s2d}) < total ({tot})"

    # Opt-in soft_spec_alpha=0.15 on CUDA
    if dev.type == "cuda":
        torch.manual_seed(17)
        m1 = _TinySFTModel().to(device=dev, dtype=torch.bfloat16)
        m2 = _TinySFTModel().to(device=dev, dtype=torch.bfloat16)
        m2.load_state_dict(m1.state_dict())
        h1, h2 = ts.hidden_2d_modules(m1), ts.hidden_2d_modules(m2)
        o1 = ts.build_optimizer(_make_args("subpolar", soft_spec_alpha=0.15), m1, h1)
        o2 = ts.build_optimizer(_make_args("subpolar", soft_spec_alpha=0.15), m2, h2)
        for _ in range(4):
            g_seed = torch.Generator(device=dev).manual_seed(101)
            for p1, p2 in zip(m1.parameters(), m2.parameters()):
                g = torch.randn(p1.shape, generator=g_seed, device=dev, dtype=torch.bfloat16) * 0.05
                p1.grad = g.clone()
                p2.grad = g.clone()
            o1.step()
            o2.step()
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1.detach(), p2.detach()), "subpolar soft_spec_alpha=0.15 non-deterministic"
        s2d, tot = ts.compute_sft_state_bytes(o1, [m.weight for _, m in h1])
        assert 0 < s2d < tot


def test_sft_embed_opt_and_curv_null_cli_rejection():
    """Verify all --embed_opt modes (incl. adafactor alias) and CLI rejection of pruned Curv/Null flags."""
    sft_py = os.path.join(SFT_DIR, "train_sft.py")
    for bad_flag in ("--curv_beta2", "--null_rank"):
        r = subprocess.run(
            [sys.executable, sft_py, "--lr", "5e-5", bad_flag, "1"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0, f"train_sft.py unexpectedly accepted pruned flag {bad_flag}"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        pytest.skip("CUDA required for SubPolar SFT harness tests")

    vocab_bytes = {}
    snapshots = {}
    for mode, vlr in (
        ("adamw", None),
        ("freeze", None),
        ("subpolar", 5e-5),
        ("adafactor", 1e-4),
        ("adafactor_nolr", 1e-4),
    ):
        torch.manual_seed(29)
        m1 = _TinyTiedSFTModel(vocab_size=256, d_model=32).to(device=dev, dtype=torch.bfloat16)
        m2 = _TinyTiedSFTModel(vocab_size=256, d_model=32).to(device=dev, dtype=torch.bfloat16)
        m2.load_state_dict(m1.state_dict())
        v0 = m1.embed_tokens.weight.detach().clone()
        h1, h2 = ts.hidden_2d_modules(m1), ts.hidden_2d_modules(m2)
        v1 = ts.vocab_2d_params(m1, h1, include_frozen=True)
        assert len(v1) == 1

        o1 = ts.build_optimizer(_make_args("subpolar", embed_opt=mode, vocab_lr=vlr, vocab_rank=8), m1, h1)
        o2 = ts.build_optimizer(_make_args("subpolar", embed_opt=mode, vocab_lr=vlr, vocab_rank=8), m2, h2)
        sc1 = torch.optim.lr_scheduler.LambdaLR(o1, lambda s: ts.lr_lambda_cosine(s, 10, 2, 0.1))
        sc2 = torch.optim.lr_scheduler.LambdaLR(o2, lambda s: ts.lr_lambda_cosine(s, 10, 2, 0.1))

        if mode == "freeze":
            assert not m1.embed_tokens.weight.requires_grad

        for step in range(4):
            g_seed = torch.Generator(device=dev).manual_seed(300 + step)
            for p1, p2 in zip(m1.parameters(), m2.parameters()):
                if not p1.requires_grad:
                    continue
                g = torch.randn(p1.shape, generator=g_seed, device=dev, dtype=torch.bfloat16) * 0.05
                p1.grad = g.clone()
                p2.grad = g.clone()
            o1.step()
            o2.step()
            sc1.step()
            sc2.step()

        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1.detach(), p2.detach()), f"embed_opt={mode} non-deterministic"
        if mode == "freeze":
            assert torch.equal(m1.embed_tokens.weight.detach(), v0)
        else:
            assert not torch.equal(m1.embed_tokens.weight.detach(), v0)

        s2d, tot = ts.compute_sft_state_bytes(o1, [m.weight for _, m in h1])
        vb = ts.compute_vocab_state_bytes(o1, v1)
        assert s2d > 0 and tot >= s2d + vb
        vocab_bytes[mode] = vb
        snapshots[mode] = [p.detach().clone() for p in m1.parameters()]

    assert vocab_bytes["adafactor"] == vocab_bytes["adafactor_nolr"]
    assert all(torch.equal(a, b) for a, b in zip(snapshots["adafactor"], snapshots["adafactor_nolr"]))
    assert vocab_bytes["freeze"] == 0
    assert vocab_bytes["freeze"] < vocab_bytes["adafactor_nolr"] < vocab_bytes["subpolar"] < vocab_bytes["adamw"]


def test_untied_and_tied_vocab_qwen3_all_embed_opts(tmp_path):
    """Test real Qwen3ForCausalLM for tied/untied vocab x all 5 embed_opt strings + save/load round-trip."""
    import transformers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        pytest.skip("CUDA required for SubPolar untied/tied Qwen3 test")

    results = {}
    for tied in (True, False):
        results[tied] = {}
        for mode in ("adamw", "subpolar", "adafactor", "adafactor_nolr", "freeze"):
            torch.manual_seed(43)
            cfg = Qwen3Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                tie_word_embeddings=tied,
            )
            model = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
            hidden = ts.hidden_2d_modules(model)
            vocab_all = ts.vocab_2d_params(model, hidden, include_frozen=True)
            n1d = ts.norm_1d_params(model, hidden, vocab_all)

            assert len(hidden) == 14
            assert len(n1d) == 9
            assert len(vocab_all) == (1 if tied else 2)
            if tied:
                assert model.model.embed_tokens.weight is model.lm_head.weight
            else:
                assert model.model.embed_tokens.weight is not model.lm_head.weight
            assert len(hidden) + len(vocab_all) + len(n1d) == len(list(model.parameters()))

            vlr = 1e-4 if mode in ("subpolar", "adafactor", "adafactor_nolr") else None
            opt = ts.build_optimizer(
                _make_args("subpolar", embed_opt=mode, vocab_lr=vlr, vocab_rank=8, soft_spec_alpha=0.15),
                model,
                hidden,
            )
            for st_idx in range(3):
                opt.zero_grad(set_to_none=True)
                x = torch.randint(0, 256, (2, 16), device=dev)
                out = model(input_ids=x, labels=x)
                out.loss.backward()
                opt.step()

            s2d, tot = ts.compute_sft_state_bytes(opt, [m.weight for _, m in hidden])
            voc = ts.compute_vocab_state_bytes(opt, vocab_all)
            n1d_bytes = 8 * sum(p.numel() for p in n1d)
            assert tot == s2d + voc + n1d_bytes, f"tied={tied} mode={mode}: {tot} != {s2d} + {voc} + {n1d_bytes}"

            mult = 1 if tied else 2
            expected_voc = {
                "freeze": 0,
                "adafactor": mult * 4 * (256 + 64),
                "adafactor_nolr": mult * 4 * (256 + 64),
                "subpolar": mult * (2 * 64 * 8 + 2 * 8 * 256 + 4 * 8),
                "adamw": mult * 8 * 256 * 64,
            }[mode]
            assert voc == expected_voc, f"tied={tied} mode={mode}: voc {voc} != {expected_voc}"
            results[tied][mode] = voc

            # Verify save_pretrained -> from_pretrained bit-identical round-trip
            save_dir = tmp_path / f"qwen3_tied{int(tied)}_{mode}"
            model.save_pretrained(save_dir, safe_serialization=True)
            reloaded = Qwen3ForCausalLM.from_pretrained(save_dir, dtype=torch.bfloat16).to(device=dev)
            assert torch.equal(reloaded.model.embed_tokens.weight.detach(), model.model.embed_tokens.weight.detach())
            assert torch.equal(reloaded.lm_head.weight.detach(), model.lm_head.weight.detach())
            if not tied:
                assert not torch.equal(reloaded.model.embed_tokens.weight.detach(), reloaded.lm_head.weight.detach())
            del opt, model, reloaded

    for mode in ("adamw", "subpolar", "adafactor", "adafactor_nolr", "freeze"):
        assert results[False][mode] == 2 * results[True][mode]


def test_layerwise_step_qwen3_bit_identity_and_scheduler():
    """Verify layerwise_step=1/2 bit-identity, LambdaLR scheduler sync, and grad_clip=0 safety on Qwen3."""
    import warnings
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from subpolar.optim import BF16SRAdamW, FactoredBF16SRAdafactor, LayerwiseStepController

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        pytest.skip("CUDA required for Qwen3 layerwise_step bit-identity tests")

    for tied in (True, False):
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=tied,
        )
        torch.manual_seed(77)
        init_model = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
        init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
        del init_model

        # Fixed microbatches (K=2) across 3 steps
        torch.manual_seed(88)
        batches = [torch.randint(0, 256, (2, 16), device=dev) for _ in range(6)]

        def _run_mode(mode_kind: str):
            model = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
            model.load_state_dict(init_sd, strict=True)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
            model.train()
            hidden = ts.hidden_2d_modules(model)
            opt = ts.build_optimizer(
                _make_args("subpolar", soft_spec_alpha=0.15, embed_opt="subpolar", vocab_lr=1e-4, vocab_rank=8),
                model,
                hidden,
            )
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: ts.lr_lambda_cosine(s, 10, 2, 0.1))
            ctrl = None
            if mode_kind in ("lw1", "lw2"):
                ctrl = LayerwiseStepController(opt, max_grad_norm=0.0, offload_grad_accum=(mode_kind == "lw2"))

            lrs = []
            gnorms = []
            with warnings.catch_warnings(record=True) as rec_warn:
                warnings.simplefilter("always")
                for step in range(3):
                    opt.zero_grad(set_to_none=True)
                    if ctrl is not None:
                        ctrl.reset_accum()
                    for mb in range(2):
                        x = batches[step * 2 + mb]
                        loss = model(input_ids=x, labels=x).loss / 2.0
                        if ctrl is not None:
                            with ctrl.step_on_backward(mb == 1):
                                loss.backward()
                        else:
                            loss.backward()
                    if ctrl is not None:
                        gn = ctrl.pop_grad_norm()
                        opt.step()
                    else:
                        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
                        for p in model.parameters():
                            if p.requires_grad and p.grad is not None:
                                opt.step_param(p)
                                p.grad = None
                        opt.step()
                    sched.step()
                    lrs.append(sched.get_last_lr()[0])
                    gnorms.append(gn)

            if ctrl is not None:
                ctrl.remove()
            sched_warns = [w for w in rec_warn if "lr_scheduler.step()" in str(w.message)]
            assert not sched_warns, f"Unexpected scheduler warning: {sched_warns}"
            weights = [p.detach().clone() for p in model.parameters()]
            states = []
            for p in model.parameters():
                for sub in opt.opts:
                    if p in sub.state:
                        st = sub.state[p]
                        states.append({k: v.detach().clone() if torch.is_tensor(v) else v for k, v in st.items()})
            return weights, states, lrs, gnorms

        w1, s1, lr1, gn1 = _run_mode("lw1")
        w2, s2, lr2, gn2 = _run_mode("lw2")
        wr, sr, lrr, gnr = _run_mode("ref")

        assert lr1 == lr2 == lrr
        assert all(abs(a - b) < 1e-7 for a, b in zip(gn1, gn2))
        assert all(abs(a - b) < 1e-2 for a, b in zip(gn1, gnr))
        for a, b, c in zip(w1, w2, wr):
            assert torch.equal(a, c) and torch.equal(b, c), f"tied={tied}: layerwise weight mismatch"
        for sa, sb, sc in zip(s1, s2, sr):
            assert sa.keys() == sc.keys() and sb.keys() == sc.keys()
            for k in sc:
                if torch.is_tensor(sc[k]):
                    assert torch.equal(sa[k], sc[k]) and torch.equal(sb[k], sc[k])
                else:
                    assert sa[k] == sc[k] and sb[k] == sc[k]

    # Exact bit-identity between layerwise_step={1,2} and mode=0 (opt.step()) for BF16SRAdamW & FactoredBF16SRAdafactor
    for opt_cls in (BF16SRAdamW, FactoredBF16SRAdafactor):
        torch.manual_seed(91)
        m0 = _TinyTiedSFTModel(vocab_size=128, d_model=32).to(device=dev, dtype=torch.bfloat16)
        sd0 = {k: v.detach().clone() for k, v in m0.state_dict().items()}
        del m0
        xs = [torch.randint(0, 128, (2, 8), device=dev) for _ in range(4)]

        outs = {}
        for mode in (0, 1, 2):
            m = _TinyTiedSFTModel(vocab_size=128, d_model=32).to(device=dev, dtype=torch.bfloat16)
            m.load_state_dict(sd0, strict=True)
            o = opt_cls(m.parameters(), lr=1e-3)
            ctrl = LayerwiseStepController(o, max_grad_norm=0.0, offload_grad_accum=(mode == 2)) if mode > 0 else None
            for step in range(2):
                o.zero_grad(set_to_none=True)
                if ctrl is not None:
                    ctrl.reset_accum()
                for mb in range(2):
                    inp = xs[step * 2 + mb]
                    h = m.layer0_up(m.layer0_q(m.norm(m.embed_tokens(inp))))
                    loss = (m.lm_head(h[..., :32]).float().square().mean()) / 2.0
                    if ctrl is not None:
                        with ctrl.step_on_backward(mb == 1):
                            loss.backward()
                    else:
                        loss.backward()
                o.step()
            if ctrl is not None:
                ctrl.remove()
            outs[mode] = [p.detach().clone() for p in m.parameters()]
        for m_cmp in (1, 2):
            for p0, pm in zip(outs[0], outs[m_cmp]):
                assert torch.equal(p0, pm), f"{opt_cls.__name__} mode={m_cmp} drifted from mode=0"


def test_drift_tracker_lora_vs_full_rank():
    """Verify DriftTracker reports erank <= 4.01 on LoRA r=4 vs > 4.0 on full-rank updates with 0 persistent GPU RAM."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from drift_tracker import DriftTracker

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )

    # 1. Real PEFT LoRA r=4 (isolated subprocess if cudnn was already loaded by earlier CUDA tests)
    lora_script = """
import sys
sys.path.insert(0, %r)
sys.path.insert(0, %r)
from peft import LoraConfig, get_peft_model
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from drift_tracker import DriftTracker

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
torch.manual_seed(11)
base_lora = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
lora_m = get_peft_model(base_lora, LoraConfig(r=4, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
if dev.type == "cuda":
    _ = torch.linalg.svdvals(torch.eye(4, device=dev) @ torch.eye(4, device=dev))
    del _
    torch.cuda.empty_cache()
    mem_before = torch.cuda.memory_allocated()
dt_lora = DriftTracker(lora_m)
if dev.type == "cuda":
    assert torch.cuda.memory_allocated() == mem_before
assert len(dt_lora.probes) == 6
opt_l = torch.optim.AdamW([p for p in lora_m.parameters() if p.requires_grad], lr=5e-3)
for step in range(1, 5):
    opt_l.zero_grad(set_to_none=True)
    x = torch.randint(0, 128, (2, 12), device=dev)
    lora_m(input_ids=x, labels=x).loss.backward()
    opt_l.step()
    rec_l = dt_lora.step_end(step, skipped=False)
assert 1.0 <= rec_l["drift_erank_mean"] <= 4.01, f"LoRA erank {rec_l['drift_erank_mean']} > 4.01"
assert rec_l["upd_spec_mean"] > 0.0 and rec_l["drift_frob_mean"] > 0.0
""" % (REPO_ROOT, SFT_DIR)
    proc = subprocess.run([sys.executable, "-c", lora_script], capture_output=True, text=True)
    assert proc.returncode == 0, f"PEFT LoRA DriftTracker subprocess failed:\n{proc.stderr}\n{proc.stdout}"

    # 2. Full-rank model updates -> drift_erank_mean > 4.0 and 0 persistent GPU RAM
    torch.manual_seed(11)
    full_m = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
    if dev.type == "cuda":
        _ = torch.linalg.svdvals(torch.eye(4, device=dev) @ torch.eye(4, device=dev))
        del _
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated()
    dt_full = DriftTracker(full_m)
    if dev.type == "cuda":
        assert torch.cuda.memory_allocated() == mem_before
    opt_f = torch.optim.AdamW(full_m.parameters(), lr=5e-3)
    for step in range(1, 5):
        opt_f.zero_grad(set_to_none=True)
        x = torch.randint(0, 128, (2, 12), device=dev)
        full_m(input_ids=x, labels=x).loss.backward()
        opt_f.step()
        rec_f = dt_full.step_end(step, skipped=False)
    assert rec_f["drift_erank_mean"] > 4.0


def test_gpu_guardrails_sft_and_benchmarks(tmp_path):
    """Verify run_sft.sh, bench_track1_sys.py, and run_throughput_bench.sh enforce cluster GPU guardrails."""
    script = os.path.join(SFT_DIR, "run_sft.sh")
    assert subprocess.run(["bash", "-n", script], check=False).returncode == 0

    env_unset = os.environ.copy()
    env_unset.pop("GPUS", None)
    r1 = subprocess.run(["bash", script, "/dev/null"], env=env_unset, capture_output=True, text=True)
    assert r1.returncode == 2
    assert "GPUS" in r1.stderr

    env_bad = os.environ.copy()
    env_bad["GPUS"] = "0 4"
    env_bad["SUBPOLAR_EXCLUDED_GPUS"] = "4,5,6,7"
    r2 = subprocess.run(["bash", script, "/dev/null"], env=env_bad, capture_output=True, text=True)
    assert r2.returncode == 2
    assert "SUBPOLAR_EXCLUDED_GPUS" in r2.stderr

    bench_py = os.path.join(REPO_ROOT, "benchmarks", "bench_track1_sys.py")
    r3 = subprocess.run(
        [sys.executable, bench_py, "--gpu", "4", "--out", str(tmp_path / "unused_bench.json")],
        env=env_bad,
        capture_output=True,
        text=True,
    )
    assert r3.returncode != 0 and "SUBPOLAR_EXCLUDED_GPUS" in (r3.stderr + r3.stdout)

    tp_sh = os.path.join(REPO_ROOT, "benchmarks", "run_throughput_bench.sh")
    env_tp = env_bad.copy()
    env_tp["GPU"] = "4"
    r4 = subprocess.run(["bash", tp_sh, str(tmp_path / "unused_tp")], env=env_tp, capture_output=True, text=True)
    assert r4.returncode == 2 and "SUBPOLAR_EXCLUDED_GPUS" in r4.stderr

    probe_py = os.path.join(REPO_ROOT, "benchmarks", "probe_grad_spectrum.py")
    r5 = subprocess.run(
        [sys.executable, probe_py, "--gpu", "4", "--out", str(tmp_path / "unused_probe.json")],
        env=env_bad,
        capture_output=True,
        text=True,
    )
    assert r5.returncode != 0 and "SUBPOLAR_EXCLUDED_GPUS" in (r5.stderr + r5.stdout)


def test_factory_build_subpolar_optimizer_state_dict_and_layerwise():
    """Verify build_subpolar_optimizer, partition_model_params, summarize_state_bytes, MultiOpt state_dict, and Layerwise."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from subpolar import (
        LayerwiseStepController,
        MultiOpt,
        build_subpolar_optimizer,
        partition_model_params,
        summarize_state_bytes,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        pytest.skip("CUDA required for build_subpolar_optimizer Triton/BF16 tests")

    for tied in (True, False):
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=tied,
        )

        # 1. Partition completeness + bit-identity against train_sft.build_optimizer
        torch.manual_seed(42)
        m_fac = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
        m_sft = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
        m_sft.load_state_dict(m_fac.state_dict())

        hid_p, voc_p, aux_p = partition_model_params(m_fac)
        all_ids = [id(p) for p in m_fac.parameters() if p.requires_grad]
        part_ids = [id(p) for p in hid_p] + [id(p) for p in voc_p] + [id(p) for p in aux_p]
        assert len(part_ids) == len(set(part_ids)) == len(set(all_ids))
        assert set(part_ids) == set(all_ids)

        o_fac = build_subpolar_optimizer(
            m_fac,
            rank=8,
            vocab_rank=8,
            lr=3e-4,
            vocab_lr=1e-4,
            aux_lr=1e-4,
            soft_spec_alpha=0.15,
            embed_opt="subpolar",
            seed=1337,
        )
        assert isinstance(o_fac, MultiOpt)
        h_sft = ts.hidden_2d_modules(m_sft)
        o_sft = ts.build_optimizer(
            _make_args(
                "subpolar",
                rank=8,
                vocab_rank=8,
                lr=3e-4,
                vocab_lr=1e-4,
                aux_adamw_lr=1e-4,
                soft_spec_alpha=0.15,
                vocab_soft_spec_alpha=0.15,
                embed_opt="subpolar",
                seed=1337,
            ),
            m_sft,
            h_sft,
        )

        batches = [torch.randint(0, 256, (2, 16), device=dev) for _ in range(4)]
        for bx in batches[:2]:
            for mod, opt in ((m_fac, o_fac), (m_sft, o_sft)):
                opt.zero_grad(set_to_none=True)
                mod(input_ids=bx, labels=bx).loss.backward()
                opt.step()

        for pf, ps in zip(m_fac.parameters(), m_sft.parameters()):
            assert torch.equal(pf.detach(), ps.detach())

        sb = summarize_state_bytes(o_fac, m_fac)
        s2d_ref, tot_ref = ts.compute_sft_state_bytes(o_sft, [m.weight for _, m in h_sft])
        voc_ref = ts.compute_vocab_state_bytes(o_sft, ts.vocab_2d_params(m_sft, h_sft, include_frozen=True))
        assert sb["state_2d_bytes"] == s2d_ref
        assert sb["vocab_state_bytes"] == voc_ref
        assert sb["total_state_bytes"] == tot_ref
        assert sb["state_2d_bytes"] + sb["vocab_state_bytes"] + sb["aux_1d_bytes"] == sb["total_state_bytes"]

        # 2. MultiOpt.state_dict() / load_state_dict() exact dtype & continuation bit-identity
        ckpt_model = {k: v.detach().clone() for k, v in m_fac.state_dict().items()}
        ckpt_opt = o_fac.state_dict()
        m_rel = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
        m_rel.load_state_dict(ckpt_model)
        o_rel = build_subpolar_optimizer(
            m_rel,
            rank=8,
            vocab_rank=8,
            lr=3e-4,
            vocab_lr=1e-4,
            aux_lr=1e-4,
            soft_spec_alpha=0.15,
            embed_opt="subpolar",
            seed=1337,
        )
        o_rel.load_state_dict(ckpt_opt)
        for st in o_rel.main.state.values():
            if isinstance(st, dict) and "M_scale" in st:
                assert st["M_scale"].dtype == torch.float32
                assert st["P"].dtype == torch.bfloat16
                assert st["M"].dtype == torch.bfloat16
        for st in o_rel.aux.state.values():
            if isinstance(st, dict) and "exp_avg" in st:
                assert st["exp_avg"].dtype == torch.float32
                assert st["exp_avg_sq"].dtype == torch.float32

        for bx in batches[2:]:
            for mod, opt in ((m_fac, o_fac), (m_rel, o_rel)):
                opt.zero_grad(set_to_none=True)
                mod(input_ids=bx, labels=bx).loss.backward()
                opt.step()

        for pf, pr in zip(m_fac.parameters(), m_rel.parameters()):
            assert torch.equal(pf.detach(), pr.detach()), f"tied={tied}: MultiOpt reload drifted"

        # 3. Compatibility with LayerwiseStepController Mode 1 & Mode 2 (grad_accum=2)
        outs = {}
        init_w = {k: v.detach().clone() for k, v in m_fac.state_dict().items()}
        for lw_mode in (0, 1, 2):
            ml = Qwen3ForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
            ml.load_state_dict(init_w)
            ol = build_subpolar_optimizer(
                ml,
                rank=8,
                vocab_rank=8,
                lr=3e-4,
                vocab_lr=1e-4,
                aux_lr=1e-4,
                soft_spec_alpha=0.15,
                embed_opt="subpolar",
                seed=1337,
            )
            ctrl = LayerwiseStepController(ol, max_grad_norm=0.0, offload_grad_accum=(lw_mode == 2)) if lw_mode > 0 else None
            try:
                ol.zero_grad(set_to_none=True)
                for mb_i, bx in enumerate(batches[:2]):
                    armed = mb_i == 1
                    if ctrl is not None:
                        with ctrl.step_on_backward(armed=armed):
                            (ml(input_ids=bx, labels=bx).loss / 2.0).backward()
                    else:
                        (ml(input_ids=bx, labels=bx).loss / 2.0).backward()
                ol.step()
                outs[lw_mode] = [p.detach().clone() for p in ml.parameters()]
            finally:
                if ctrl is not None:
                    ctrl.remove()
        for p1, p2 in zip(outs[1], outs[2]):
            assert torch.equal(p1, p2), f"tied={tied}: lw_mode=2 drifted from lw_mode=1"
        for p0, p1 in zip(outs[0], outs[1]):
            assert (p0.float() - p1.float()).abs().max().item() < 2e-3, f"tied={tied}: lw_mode=1 diverged from lw_mode=0"


def test_probe_pretrain_flags_and_bench_layerwise_script(tmp_path):
    """Verify probe_grad_spectrum.py exposes steady pretrain CLI flags and bench_layerwise_vram.sh enforces guardrails."""
    probe_py = os.path.join(REPO_ROOT, "benchmarks", "probe_grad_spectrum.py")
    r_help = subprocess.run([sys.executable, probe_py, "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0
    assert "--pretrain_steps" in r_help.stdout
    assert "--pretrain_warmup" in r_help.stdout

    lw_sh = os.path.join(REPO_ROOT, "benchmarks", "bench_layerwise_vram.sh")
    assert subprocess.run(["bash", "-n", lw_sh], check=False).returncode == 0

    env_unset = os.environ.copy()
    env_unset.pop("GPU", None)
    r1 = subprocess.run(["bash", lw_sh, str(tmp_path / "unused_lw")], env=env_unset, capture_output=True, text=True)
    assert r1.returncode == 2 and "GPU" in r1.stderr

    env_bad = os.environ.copy()
    env_bad["GPU"] = "4"
    env_bad["SUBPOLAR_EXCLUDED_GPUS"] = "4,5,6,7"
    r2 = subprocess.run(["bash", lw_sh, str(tmp_path / "unused_lw")], env=env_bad, capture_output=True, text=True)
    assert r2.returncode == 2 and "SUBPOLAR_EXCLUDED_GPUS" in r2.stderr


def test_probe_pretrain_step_count_and_subset_invariance(monkeypatch):
    """Verify probe_pretrain_llama60m executes exact opt steps and produces subset-invariant spectra."""
    import numpy as np
    from transformers import AutoConfig, LlamaConfig

    bench_dir = os.path.join(REPO_ROOT, "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import probe_grad_spectrum as pgs

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _FakeMemmap:
        def __init__(self, *args, **kwargs):
            self.data = (np.arange(4096, dtype=np.uint16) % 256)

        def __getitem__(self, slc):
            return self.data

    tiny_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
    )
    monkeypatch.setattr(np, "memmap", lambda *a, **kw: _FakeMemmap())
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: tiny_cfg)

    events = []
    orig_step = torch.optim.AdamW.step
    orig_analyze = pgs.analyze_probe_gradients

    def _wrapped_step(self, *a, **kw):
        events.append("step")
        return orig_step(self, *a, **kw)

    def _wrapped_analyze(probes):
        events.append(("analyze", events.count("step")))
        return orig_analyze(probes)

    monkeypatch.setattr(torch.optim.AdamW, "step", _wrapped_step)
    monkeypatch.setattr(pgs, "analyze_probe_gradients", _wrapped_analyze)

    res_all = pgs.probe_pretrain_llama60m(dev, seed=1337, pretrain_steps="0,2,5", pretrain_warmup=100)
    assert events.count("step") == 5
    analyze_at = [c for ev in events if isinstance(ev, tuple) for c in [ev[1]]]
    assert analyze_at == [0, 0, 0, 2, 2, 2, 5, 5, 5]
    assert set(k for k in res_all if k.startswith("step_")) == {"step_0", "step_2", "step_5"}

    events.clear()
    res_single = pgs.probe_pretrain_llama60m(dev, seed=1337, pretrain_steps="5", pretrain_warmup=100)
    assert events.count("step") == 5
    assert [c for ev in events if isinstance(ev, tuple) for c in [ev[1]]] == [5, 5, 5]
    assert res_all["step_5"] == res_single["step_5"]
