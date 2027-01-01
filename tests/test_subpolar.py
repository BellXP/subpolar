# -*- coding: utf-8 -*-
"""SubPolar core invariants: bit-identity against the reference implementation, Polar Express
conditioning, O(r(m+n)) 7B peak memory & orthonormality, soft spectral whitening exactness,
unbiased Triton BF16 stochastic rounding + FP32 weight decay, and subspace tracking.

Run:
  CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. pytest -v tests/test_subpolar.py
  CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. python -B tests/test_subpolar.py
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _p in (REPO_ROOT, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _subpolar_ref as ref  # pure reference sharing subpolar.optim.ops Polar Express constants
from subpolar.optim import (
    LayerwiseStepController,
    SubPolar,
    polar_wide_batched,
    soft_spectral_whiten,
    triton_lowrank_wd_sr_writeback_,
)

MiB = 1024 ** 2

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SubPolar Triton ops")


def _dev() -> torch.device:
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda")


def make_batch(shapes, seed=0, dtype=torch.bfloat16):
    dev = _dev()
    g = torch.Generator(device=dev).manual_seed(seed)
    ps = []
    for (m, n) in shapes:
        p = (torch.randn(m, n, generator=g, device=dev, dtype=torch.float32) * 0.02).to(dtype)
        p.grad = (torch.randn(m, n, generator=g, device=dev, dtype=torch.float32) * 0.01).to(dtype)
        ps.append(p)
    return ps


def opt_kwargs(
    r,
    rule="fixed",
    seed=1337,
    track_stats=False,
    soft_spec_alpha=0.0,
):
    return dict(
        lr=6e-3,
        rank=r,
        beta1=0.9,
        scale_mode="spectral",
        weight_decay=0.1,
        track_stats=track_stats,
        rank_rule=rule,
        wd_in_fp32=True,
        stochastic_rounding=True,
        seed=seed,
        soft_spec_alpha=soft_spec_alpha,
    )


def orth_err(P):
    dev = P.device
    Pf = P.float()
    return (Pf.T @ Pf - torch.eye(Pf.shape[1], device=dev)).abs().max().item()


def test_invalid_config_refusals_cpu():
    """Constructor validation runs cleanly on CPU without CUDA."""
    p = torch.nn.Parameter(torch.randn(32, 32))
    with pytest.raises(ValueError):
        SubPolar([p], lr=-1e-3)
    with pytest.raises(ValueError):
        SubPolar([p], rank=0)
    with pytest.raises(ValueError):
        SubPolar([p], beta1=1.0)
    with pytest.raises(ValueError):
        SubPolar([p], scale_mode="bogus")
    with pytest.raises(ValueError):
        SubPolar([p], rank_rule="bogus")
    with pytest.raises(ValueError):
        SubPolar([p], soft_spec_alpha=-0.1)
    with pytest.raises(ValueError):
        SubPolar([p], soft_spec_alpha=1.5)
    with pytest.raises(TypeError):
        SubPolar([p], curv_beta2=0.95)
    with pytest.raises(TypeError):
        SubPolar([p], null_rank=16)


def test_soft_spectral_whiten_exact_and_edge_cases():
    """Exact SVD identity for soft_spectral_whiten across alpha in [0, 1], r<=32 & r>=64, + rank-deficient & zero."""
    dev = _dev() if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(42)
    for r, d in ((32, 128), (64, 256)):
        U, _, Vt = torch.linalg.svd(torch.randn(4, r, d, device=dev), full_matrices=False)
        sig = torch.exp(torch.linspace(0.0, math.log(1e-2), r, device=dev)).view(1, r, 1).expand(4, r, 1)
        M = torch.bmm(U * sig, Vt)
        for alpha in (0.0, 0.15, 0.30, 0.50, 1.0):
            out = soft_spectral_whiten(M, alpha)
            sig_rel = sig / sig[:, :1, :]
            exact = torch.bmm(U * (sig_rel ** alpha), Vt)
            err = (out - exact).abs().max().item()
            print(f"[soft_spec r={r} alpha={alpha:.2f}] max abs error vs exact (sigma/sigma_max)^alpha: {err:.2e}")
            assert err < 5e-4

    # Rank-deficient and all-zero inputs must produce finite zeros on null modes
    U, _, Vt = torch.linalg.svd(torch.randn(4, 32, 128, device=dev), full_matrices=False)
    sig = torch.exp(torch.linspace(0.0, math.log(1e-2), 32, device=dev)).view(1, 32, 1).expand(4, 32, 1)
    M = torch.bmm(U * sig, Vt)
    sig_def = sig.clone()
    sig_def[:, 16:, :] = 0.0
    M_def = torch.bmm(U * sig_def, Vt)
    out_def = soft_spectral_whiten(M_def, 0.15)
    assert bool(torch.isfinite(out_def).all())
    sv_def = torch.linalg.svdvals(out_def)
    assert sv_def[:, 16:].abs().max().item() < 1e-4

    M_zero = torch.zeros_like(M)
    out_zero = soft_spectral_whiten(M_zero, 0.15)
    assert bool(torch.isfinite(out_zero).all()) and out_zero.abs().max().item() == 0.0

    with pytest.raises(ValueError):
        soft_spectral_whiten(M, -0.01)
    with pytest.raises(ValueError):
        soft_spectral_whiten(M, 1.01)


@requires_cuda
def test_default_path_bit_identical_to_ref():
    """Default SubPolar (soft_spec_alpha=0.0) matches _subpolar_ref.SubPolarRef bit-identically."""
    shapes = [(512, 512)] * 4 + [(1280, 512)] * 4
    for r, rule in [(128, "fixed"), (256, "fixed"), (1000, "parity")]:
        a = make_batch(shapes, seed=11)
        b = make_batch(shapes, seed=11)
        ref_kw = {
        k: v
        for k, v in opt_kwargs(r, rule).items()
        if k != "soft_spec_alpha"
    }
        o1 = ref.SubPolarRef([{"params": a, "lr": 6e-3}], **ref_kw)
        o2 = SubPolar([{"params": b, "lr": 6e-3}], **opt_kwargs(r, rule))
        for _ in range(30):
            o1.step()
            o2.step()
        torch.cuda.synchronize()
        w_eq = all(torch.equal(x, y) for x, y in zip(a, b))
        s_eq = all(
            torch.equal(o1.state[x]["P"], o2.state[y]["P"])
            and torch.equal(o1.state[x]["M"], o2.state[y]["M"])
            and torch.equal(o1.state[x]["M_scale"], o2.state[y]["M_scale"])
            for x, y in zip(a, b)
        )
        print(f"[identity] r={r:4d} rule={rule:6s}: weights bit-identical={w_eq}  state bit-identical={s_eq}")
        assert w_eq and s_eq, "default SubPolar path drifted from reference"
        del o1, o2, a, b

    # Identity with track_stats=True (matching training)
    a, b = make_batch(shapes, seed=19), make_batch(shapes, seed=19)
    ref_kw = {
        k: v
        for k, v in opt_kwargs(128, "fixed", track_stats=True).items()
        if k != "soft_spec_alpha"
    }
    o1 = ref.SubPolarRef([{"params": a, "lr": 6e-3}], **ref_kw)
    o2 = SubPolar([{"params": b, "lr": 6e-3}], **opt_kwargs(128, "fixed", track_stats=True))
    for _ in range(10):
        o1.step()
        o2.step()
    torch.cuda.synchronize()
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert set(o2.last_stats) == {"mean_grassmann_overlap", "mean_update_rms"}
    assert {k: o1.last_stats[k] for k in o2.last_stats} == o2.last_stats
    print("[identity+track_stats] bit-identical=True  last_stats match=True")
    del o1, o2, a, b


@requires_cuda
def test_polar_express_singular_value_spread():
    dev = _dev()
    Up, _, Vtp = torch.linalg.svd(torch.randn(2, 128, 512, device=dev), full_matrices=False)
    svp = torch.exp(torch.linspace(0.0, math.log(1e-2), 128, device=dev)).view(1, 128, 1)
    Mp = torch.bmm(Up * svp, Vtp)
    pol_p = polar_wide_batched(Mp, n_polish=0)
    sv_out = torch.linalg.svdvals(pol_p)
    print(f"[polar PE5_102/1.10] cond=100 sv range=[{sv_out.min():.4f}, {sv_out.max():.4f}]")
    assert 0.80 <= sv_out.min().item() and sv_out.max().item() <= 1.20


@requires_cuda
def test_peak_memory_and_orthonormality():
    """Single 7B matrix (4096 x 11008), r=128 stays strictly O(r(m+n)) (< 118 MiB peak) and orthonormal."""
    dev = _dev()
    big = (4096, 11008)
    print("\n[peak memory] single 4096x11008 matrix, rank 128 (state + transient, MiB) after 12 steps")
    base_state_bytes = None
    for label, alpha in [("default", 0.0), ("soft_spec_0.15", 0.15), ("soft_spec_0.30", 0.30)]:
        W = (torch.randn(*big, device=dev, dtype=torch.float32) * 0.02).bfloat16()
        W.grad = (torch.randn(*big, device=dev, dtype=torch.float32) * 0.01).bfloat16()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        opt = SubPolar([{"params": [W], "lr": 6e-3}], **opt_kwargs(128, soft_spec_alpha=alpha))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(12):
            opt.step()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / MiB
        st = opt.state[W]
        oerr = orth_err(st["P"])
        state_bytes = opt.get_2d_state_bytes()
        if base_state_bytes is None:
            base_state_bytes = state_bytes
        else:
            assert state_bytes == base_state_bytes, f"{label} changed 2D state bytes ({state_bytes} != {base_state_bytes})"
        print(
            f"  {label:18s}: peak={peak:6.2f} MiB  state={state_bytes / MiB:6.2f} MiB  "
            f"orth_err={oerr:.2e}  finite={bool(torch.isfinite(W).all())}"
        )
        assert oerr < 1e-2 and bool(torch.isfinite(W).all()) and peak < 118.0
        del opt, W


@requires_cuda
def test_triton_writeback_unbiased_sr_and_fp32_wd():
    dev = _dev()
    for transposed, shp in [(False, (512, 1280)), (True, (1280, 512))]:
        W0 = (torch.randn(*shp, device=dev) * 0.02).bfloat16()
        P0 = torch.randn(512, 366, device=dev) * 0.05
        M0 = torch.randn(366, 1280, device=dev) * 0.05
        beta, sc = 1.0 - 6e-4, 0.01
        exact_W = (W0.T.float() if transposed else W0.float()) * beta - sc * (P0 @ M0)
        acc = torch.zeros_like(exact_W)
        for trial in range(200):
            Wt = W0.clone()
            triton_lowrank_wd_sr_writeback_(Wt, P0, M0, sc, transposed, beta, True, 12345 + trial * 997)
            acc += Wt.T.float() if transposed else Wt.float()
        err = (acc / 200.0 - exact_W).abs().mean().item()
        rms1 = ((Wt.T.float() if transposed else Wt.float()) - exact_W).pow(2).mean().sqrt().item()
        print(f"[triton SR] transposed={transposed}: |mean of 200 trials - exact FP32| = {err:.2e}  (single-trial rms {rms1:.2e})")
        assert err < 1e-5


@requires_cuda
def test_subspace_tracking_rotating_signal():
    dev = _dev()
    torch.manual_seed(5)
    U0 = torch.linalg.qr(torch.randn(512, 512, device=dev), mode="reduced")[0]
    V0 = torch.linalg.qr(torch.randn(1280, 512, device=dev), mode="reduced")[0]
    W = (torch.randn(512, 1280, device=dev, dtype=torch.float32) * 0.02).bfloat16()
    opt = SubPolar([{"params": [W], "lr": 6e-3}], **opt_kwargs(128))
    fr = []
    for t in range(300):
        ang = 0.004 * t
        Ut = math.cos(ang) * U0[:, :32] + math.sin(ang) * U0[:, 32:64]
        sv = torch.exp(torch.linspace(0.0, -3.0, 32, device=dev)).view(1, 32)
        G = (Ut * sv) @ V0[:, :32].T + 0.05 * torch.randn(512, 1280, device=dev)
        W.grad = G.bfloat16()
        opt.step()
        if t >= 100 and t % 20 == 0:
            P = opt.state[W]["P"].float()
            fr.append((torch.linalg.vector_norm(P.T @ G) ** 2 / torch.linalg.vector_norm(G) ** 2).item())
    frac_in = sum(fr) / len(fr)
    print(f"[tracking] rotating rank-32 signal + isotropic noise, r=128: frac_in = {frac_in:.4f}")
    assert frac_in > 0.20


@requires_cuda
def test_layerwise_step_full_subspace_and_memory_drop():
    """Verify SubPolar step_param full-subspace accuracy, empty-grad guard, and layerwise_step peak VRAM drop."""
    dev = _dev()
    # 1. Full-subspace SubPolar (rank == d_min): step_param matches batched step() closely
    #    - soft_spec_alpha=0.15 uses FP64 eigh -> < 1e-5 in FP32
    #    - soft_spec_alpha=0.0 uses BF16 Polar Express -> < 5e-4 in FP32 and <= 2e-3 in BF16
    for dtype, ssa, tol in (
        (torch.float32, 0.15, 1e-5),
        (torch.float32, 0.0, 5e-4),
        (torch.bfloat16, 0.0, 2e-3),
    ):
        torch.manual_seed(41)
        ps_a = [
            torch.nn.Parameter((torch.randn(64, 128, device=dev) * 0.02).to(dtype)),
            torch.nn.Parameter((torch.randn(64, 128, device=dev) * 0.02).to(dtype)),
        ]
        ps_b = [torch.nn.Parameter(p.detach().clone()) for p in ps_a]
        o_a = SubPolar(
            [{"params": ps_a, "lr": 2e-3}],
            rank=64,
            soft_spec_alpha=ssa,
            bf16_state=(dtype == torch.bfloat16),
            stochastic_rounding=False,
            seed=1337,
        )
        o_b = SubPolar(
            [{"params": ps_b, "lr": 2e-3}],
            rank=64,
            soft_spec_alpha=ssa,
            bf16_state=(dtype == torch.bfloat16),
            stochastic_rounding=False,
            seed=1337,
        )
        for st in range(4):
            torch.manual_seed(700 + st)
            for pa, pb in zip(ps_a, ps_b):
                g = (torch.randn_like(pa.float()) * 0.01).to(dtype)
                pa.grad = g.clone()
                pb.grad = g.clone()
            o_a.step()
            for pb in ps_b:
                o_b.step_param(pb)
                pb.grad = None
            cnt_before = o_b._step_counter
            o_b.step()  # empty-grad guard: must be a 0-op
            assert o_b._step_counter == cnt_before
        for pa, pb in zip(ps_a, ps_b):
            diff = (pa.detach().float() - pb.detach().float()).abs().max().item()
            assert diff <= tol, f"dtype={dtype} ssa={ssa} full-subspace diff {diff} > {tol}"

    # 2. Multi-layer CUDA model peak gradient VRAM drop: mode=0 vs mode=1 (K=1) and mode=2 (K=4)
    def _measure_peak(mode: int, k_accum: int):
        torch.manual_seed(9)
        layers = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias=False) for _ in range(12)]).to(
            device=dev, dtype=torch.bfloat16
        )
        total_grad_bytes = sum(p.numel() * p.element_size() for p in layers.parameters())
        opt = SubPolar(
            [{"params": list(layers.parameters()), "lr": 1e-4}],
            rank=16,
            bf16_state=True,
            stochastic_rounding=True,
            track_stats=False,
        )
        ctrl = LayerwiseStepController(opt, max_grad_norm=0.0, offload_grad_accum=(mode == 2)) if mode > 0 else None
        # Warmup 1 step so state tensors exist before peak measurement
        opt.zero_grad(set_to_none=True)
        x0 = torch.randn(4, 1024, device=dev, dtype=torch.bfloat16)
        loss0 = layers(x0).square().mean()
        if ctrl is not None:
            with ctrl.step_on_backward(True):
                loss0.backward()
        else:
            loss0.backward()
        opt.step()

        opt.zero_grad(set_to_none=True)
        if ctrl is not None:
            ctrl.reset_accum()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for mb in range(k_accum):
            x = torch.randn(4, 1024, device=dev, dtype=torch.bfloat16)
            loss = layers(x).square().mean() / k_accum
            if ctrl is not None:
                with ctrl.step_on_backward(mb == k_accum - 1):
                    loss.backward()
            else:
                loss.backward()
        if ctrl is not None:
            for p in layers.parameters():
                assert p.grad is None, "p.grad must be freed immediately in layerwise_step"
            ctrl.remove()
            for p in layers.parameters():
                assert len(getattr(p, "_post_accumulate_grad_hooks", {})) == 0
        opt.step()
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_mem
        del opt, layers
        torch.cuda.empty_cache()
        return peak_delta, total_grad_bytes

    p0_k1, grad_b = _measure_peak(0, 1)
    p1_k1, _ = _measure_peak(1, 1)
    p0_k4, _ = _measure_peak(0, 4)
    p2_k4, _ = _measure_peak(2, 4)
    print(
        f"[layerwise peak] grad_buf={grad_b / MiB:.2f} MiB | "
        f"K=1: mode0={p0_k1 / MiB:.2f} -> mode1={p1_k1 / MiB:.2f} MiB | "
        f"K=4: mode0={p0_k4 / MiB:.2f} -> mode2={p2_k4 / MiB:.2f} MiB"
    )
    assert p1_k1 < p0_k1 - 0.50 * grad_b
    assert p2_k4 < p0_k4 - 0.50 * grad_b


@requires_cuda
def test_subpolar_large_vocab_matrix_smoke():
    """Verify SubPolar r=64 + soft_spec_alpha=0.15 on Qwen3-4B tied vocab shape (151936, 2560) with sparse grads."""
    dev = _dev()
    V, D, r = 151936, 2560, 64
    torch.manual_seed(77)
    W = (torch.randn(V, D, device=dev, dtype=torch.float32) * 0.02).bfloat16()
    G = torch.zeros(V, D, device=dev, dtype=torch.bfloat16)
    active_rows = torch.arange(0, V, 20, device=dev)  # 5% active tokens per step
    G[active_rows] = (torch.randn(len(active_rows), D, device=dev) * 0.01).bfloat16()
    W.grad = G

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    opt = SubPolar(
        [{"params": [W], "lr": 5e-5}],
        rank=r,
        beta1=0.9,
        scale_mode="spectral",
        weight_decay=0.0,
        bf16_state=True,
        wd_in_fp32=True,
        stochastic_rounding=True,
        soft_spec_alpha=0.15,
        seed=1368,
        track_stats=False,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        opt.step()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base_mem) / MiB
    state_b = opt.get_2d_state_bytes()
    expected_b = 2 * D * r + 2 * r * V + 4 * r  # P(bf16) + M(bf16) + M_scale(fp32)
    oerr = orth_err(opt.state[W]["P"])
    print(f"[vocab (151936x2560) r=64] state={state_b / MiB:.2f} MiB  peak={peak:.2f} MiB  orth_err={oerr:.2e}")
    assert state_b == expected_b, f"vocab state {state_b} != {expected_b}"
    assert peak < 300.0 and oerr < 1e-2 and bool(torch.isfinite(W).all())
    del opt, W, G


if __name__ == "__main__":
    test_invalid_config_refusals_cpu()
    test_soft_spectral_whiten_exact_and_edge_cases()
    if torch.cuda.is_available():
        test_default_path_bit_identical_to_ref()
        test_polar_express_singular_value_spread()
        test_peak_memory_and_orthonormality()
        test_triton_writeback_unbiased_sr_and_fp32_wd()
        test_subspace_tracking_rotating_signal()
        test_subpolar_large_vocab_matrix_smoke()
        test_layerwise_step_full_subspace_and_memory_drop()
    print("\nALL CHECKS PASSED")
