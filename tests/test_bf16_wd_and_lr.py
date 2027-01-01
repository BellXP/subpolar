# -*- coding: utf-8 -*-
"""Tests for BF16 FP32-tile weight decay + stochastic rounding, Muon default bit-identity,
auxiliary AdamW LR decoupling (--aux_adamw_lr), and lazy third_party/poet import isolation."""

from __future__ import annotations

import io
import math
import os
import subprocess
import sys

import torch
import torch.nn as nn

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
PRETRAIN_DIR = os.path.join(REPO_ROOT, "examples", "pretrain")
for _p in (REPO_ROOT, PRETRAIN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from peft_pretraining import training_utils
from subpolar.baselines import ApolloAdamW, GaLoreAdamW, MuonOptimized
from subpolar.baselines.muon import zeropower_via_newtonschulz5
from subpolar.optim import BF16SRAdamW, FactoredBF16SRAdafactor, SubPolar
import torchrun_main as tm


def test_muon_default_bit_identity():
    """Default kwargs on MuonOptimized remain bit-identical to standard single-group Muon."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    m_ref = nn.Parameter(torch.randn(32, 32, device=dev, dtype=torch.bfloat16))
    a_ref = nn.Parameter(torch.randn(32, device=dev, dtype=torch.bfloat16))
    m_tst = nn.Parameter(m_ref.detach().clone())
    a_tst = nn.Parameter(a_ref.detach().clone())
    opt_m = MuonOptimized(lr=3e-3, wd=0.1, muon_params=[m_tst], adamw_params=[a_tst])
    assert len(opt_m.param_groups) == 1

    mbuf = torch.zeros_like(m_ref)
    ab1 = torch.zeros_like(a_ref)
    ab2 = torch.zeros_like(a_ref)
    for step in range(1, 4):
        gm = torch.randn_like(m_ref) * 0.05
        ga = torch.randn_like(a_ref) * 0.05
        m_tst.grad, a_tst.grad = gm.clone(), ga.clone()
        opt_m.step()

        with torch.no_grad():
            mbuf.mul_(0.95).add_(gm)
            g_nes = gm.add(mbuf, alpha=0.95)
            u = zeropower_via_newtonschulz5(g_nes, steps=5)
            adj_lr = 3e-3 * 0.2 * math.sqrt(32)
            m_ref.data.mul_(1.0 - 3e-3 * 0.1)
            m_ref.data.add_(u, alpha=-adj_lr)

            ab1.lerp_(ga, 0.1)
            ab2.lerp_(ga.square(), 0.001)
            g_a = ab1 / (1e-6 + ab2.sqrt())
            sc = (1.0 - 0.9**step) / ((1.0 - 0.999**step) ** 0.5)
            a_ref.data.mul_(1.0 - 3e-3 * 0.1)
            a_ref.data.add_(g_a, alpha=-3e-3 / sc)

    assert torch.equal(m_tst.detach(), m_ref.detach())
    assert torch.equal(a_tst.detach(), a_ref.detach())


def test_bf16_wd_underflow_fixed_all_optimizers():
    """Legacy BF16 WD moves 0.0% at lr=6e-3, wd=0.1; wd_in_fp32+SR decays unbiasedly across all optimizers."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = 6e-3
    wd = 0.1
    steps = 25
    expected = (1.0 - lr * wd) ** steps
    w0 = torch.ones((256, 256), device=dev, dtype=torch.bfloat16)

    cases = [
        (
            "MuonOptimized",
            lambda p: MuonOptimized(lr=lr, wd=wd, muon_params=[p], adamw_params=[], wd_in_fp32=False, stochastic_rounding=False),
            lambda p: MuonOptimized(lr=lr, wd=wd, muon_params=[p], adamw_params=[], wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337),
        ),
        (
            "GaLoreAdamW",
            lambda p: GaLoreAdamW([{"params": [p], "rank": 16}], lr=lr, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False),
            lambda p: GaLoreAdamW([{"params": [p], "rank": 16}], lr=lr, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337),
        ),
        (
            "ApolloAdamW",
            lambda p: ApolloAdamW([{"params": [p], "rank": 16}], lr=lr, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False),
            lambda p: ApolloAdamW([{"params": [p], "rank": 16}], lr=lr, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337),
        ),
        (
            "BF16SRAdamW",
            lambda p: BF16SRAdamW([p], lr=lr, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False),
            lambda p: BF16SRAdamW([p], lr=lr, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337),
        ),
        (
            "FactoredBF16SRAdafactor",
            lambda p: FactoredBF16SRAdafactor([p], lr=lr, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False),
            lambda p: FactoredBF16SRAdafactor([p], lr=lr, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337),
        ),
    ]
    if dev.type == "cuda":
        cases.append(
            (
                "SubPolar",
                lambda p: SubPolar([p], lr=lr, rank=16, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False),
                lambda p: SubPolar([p], lr=lr, rank=16, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True),
            )
        )

    for name, mk_off, mk_on in cases:
        p_off = nn.Parameter(w0.clone())
        opt_off = mk_off(p_off)
        for _ in range(steps):
            p_off.grad = torch.zeros_like(p_off)
            opt_off.step()
        changed_off = (p_off.detach() != w0).float().mean().item()
        assert changed_off == 0.0, f"{name} legacy WD unexpectedly changed {changed_off:.4f} of elements"

        p_on = nn.Parameter(w0.clone())
        opt_on = mk_on(p_on)
        for _ in range(steps):
            p_on.grad = torch.zeros_like(p_on)
            opt_on.step()
        mean_on = p_on.detach().float().mean().item()
        assert abs(mean_on - expected) < 5e-4, f"{name} FP32-WD+SR mean={mean_on:.6f} vs expected={expected:.6f}"

        buf = io.BytesIO()
        torch.save(opt_on.state_dict(), buf)
        assert buf.tell() > 0


def test_aux_adamw_lr_decoupling_and_cosine_schedule():
    """Verify --aux_adamw_lr 1e-3 --lr 3e-2 preserves exact 1/30 ratio across warmup & cosine steps."""

    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(32, 32, bias=False)
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(32, 64, bias=False)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 32)
            self.layers = nn.ModuleList([MiniBlock()])
            self.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 16, bias=False)

    base_cli = [
        "--model_config", os.path.join(PRETRAIN_DIR, "configs", "llama_60m.json"),
        "--batch_size", "2", "--total_batch_size", "2",
        "--lr", "3e-2", "--aux_adamw_lr", "1e-3", "--weight_decay", "0.1",
        "--bf16_wd32_sr",
    ]
    expected_ratio = 1e-3 / 3e-2

    for opt_name, extra in [
        ("muon", []),
        ("subpolar", ["--subpolar_rank", "8"]),
        ("galore", ["--galore_rank", "8"]),
        ("apollo", ["--apollo_rank", "8"]),
        ("adamw", []),
    ]:
        model = TinyLM()
        hidden_2d = [m.weight for _, m in tm._get_hidden_2d_linear_modules(model)]
        trainable = [p for p in model.parameters() if p.requires_grad]
        args = tm.parse_args(base_cli + ["--optimizer", opt_name] + extra)
        opt = tm.build_optimizer(model, None, hidden_2d, trainable, args)
        sched = training_utils.get_scheduler(
            optimizer=opt,
            scheduler_type="cosine",
            num_training_steps=20,
            warmup_steps=4,
            min_lr_ratio=0.1,
        )

        id_2d = {id(p) for p in hidden_2d}
        g_2d = [g for g in opt.param_groups if any(id(p) in id_2d for p in g["params"])]
        g_aux = [g for g in opt.param_groups if all(id(p) not in id_2d for p in g["params"])]
        assert len(g_2d) == 1 and len(g_aux) >= 1, f"{opt_name}: unexpected group split"

        for step in range(1, 21):
            sched.step()
            lr_2d = g_2d[0]["lr"]
            for ga in g_aux:
                assert math.isclose(ga["lr"] / lr_2d, expected_ratio, rel_tol=1e-6), (
                    f"{opt_name} step {step}: ratio {ga['lr'] / lr_2d:.8f} != {expected_ratio:.8f}"
                )


def test_lazy_third_party_poet_isolation():
    """Core `import subpolar` has zero POET dependency, while third_party/poet loads cleanly on demand."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {REPO_ROOT!r}); "
        "import subpolar; "
        "from subpolar import SubPolar, soft_spectral_whiten; "
        "from subpolar.baselines import GaLoreAdamW, ApolloAdamW, MuonOptimized; "
        "assert 'poet_torch' not in sys.modules, 'subpolar must not eagerly import poet_torch'; "
        f"sys.path.insert(0, {PRETRAIN_DIR!r}); "
        "import torchrun_main as tm; "
        "assert 'poet_torch' not in sys.modules, 'torchrun_main must import poet_torch lazily'; "
        "poet_objs = tm._import_poet(); "
        "assert len(poet_objs) == 8 and 'poet_torch' in sys.modules; "
        "print('POET_ISOLATION_OK')"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"POET isolation check failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "POET_ISOLATION_OK" in res.stdout


def test_factored_adafactor_vocab_memory_and_sparse_grads():
    """Verify FactoredBF16SRAdafactor exact 4*(m+n) state, tiled peak memory << O(mn), sparse/zero grad safety, and determinism."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V, D = (151936, 2560) if dev.type == "cuda" else (2048, 256)
    torch.manual_seed(123)
    w_init = (torch.randn(V, D, device=dev, dtype=torch.float32) * 0.02).bfloat16()
    p1 = nn.Parameter(w_init.clone())
    p2 = nn.Parameter(w_init.clone())

    opt1 = FactoredBF16SRAdafactor([p1], lr=1e-4, weight_decay=0.0, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1368)
    opt2 = FactoredBF16SRAdafactor([p2], lr=1e-4, weight_decay=0.0, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1368)

    active = torch.arange(0, V, 20, device=dev)
    inactive_idx = torch.tensor([1, 2, 3, V - 1], device=dev)
    max_step_overhead_mib = 0.0
    for step in range(3):
        p1.grad = None
        p2.grad = None
        g = torch.zeros(V, D, device=dev, dtype=torch.bfloat16)
        if step > 0:  # step 0 tests exact all-zero gradient finiteness; steps 1-2 test 5% sparse token gradients
            gen = torch.Generator(device=dev).manual_seed(900 + step)
            g[active] = (torch.randn(len(active), D, generator=gen, device=dev) * 0.01).bfloat16()
        p1.grad = g
        if dev.type == "cuda":
            torch.cuda.synchronize()
            base_step = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        opt1.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            step_mib = (torch.cuda.max_memory_allocated() - base_step) / (1024 ** 2)
            max_step_overhead_mib = max(max_step_overhead_mib, step_mib)
        p1.grad = None
        p2.grad = g
        opt2.step()
        p2.grad = None
        del g

    assert torch.equal(p1.detach(), p2.detach()), "FactoredBF16SRAdafactor non-deterministic across param ids"
    assert bool(torch.isfinite(p1).all())
    # With wd=0, inactive rows with zero gradient must remain bit-identical to initial weights
    assert torch.equal(p1.detach()[inactive_idx], w_init[inactive_idx])
    # Active rows must have moved
    assert (p1.detach()[active] - w_init[active]).abs().max().item() > 0.0

    st = opt1.state[p1]
    state_b = sum(v.numel() * v.element_size() for v in st.values() if torch.is_tensor(v))
    expected_b = 4 * (V + D)
    assert state_b == expected_b, f"FactoredBF16SRAdafactor state {state_b} != {expected_b}"

    if dev.type == "cuda":
        # Strictly tiled (tile_rows=2048): optimizer step overhead << 200 MiB (vs ~3,000 MiB for FP32 AdamW)
        assert max_step_overhead_mib < 200.0, f"Tiled Adafactor overhead too large: {max_step_overhead_mib:.1f} MiB"

    buf = io.BytesIO()
    torch.save(opt1.state_dict(), buf)
    assert buf.tell() > 0
