"""Arm-4 proofs (protocol §7 (a), (b) and (c') of amendment 1); run in .venv-v2."""
import numpy as np
import pytest
import torch

from v2 import data as D
from v2.models import recipe
from v2.models.v1_front import V1FinalArm, to_inputs

from paper.supp_baselines import ablation as AB


@pytest.fixture(scope="module")
def fd():
    return D.load_fold(D.load(), D.fold("2021-Q3"), history=28)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_ablated_forward_equals_k1_fusion_eval(fd, seed):
    x = torch.as_tensor(AB.ablated_inputs(fd.eval, 14)[:400])
    torch.manual_seed(seed); arm = V1FinalArm("final"); arm.eval()
    with torch.no_grad():
        out = arm(x)
        ctx, pred = AB.k1_forward(arm, x)
    assert torch.equal(out["context"], ctx) and torch.equal(out["prediction"], pred)


def test_b_wrapper_off_is_to_inputs_and_ablation_exact(fd):
    x = to_inputs(fd.eval, 14)
    xa = AB.ablate(x)
    keep = [c for c in range(27) if c not in AB.TRAIN_ZERO + (AB.TRAIN_GAP,)]
    assert np.array_equal(xa[..., keep], x[..., keep]) and (xa[..., list(AB.TRAIN_ZERO)] == 0).all() and (xa[..., 24] == 1).all()
    assert recipe.to_inputs is to_inputs
    with AB.wellness_only():
        assert recipe.to_inputs is AB.ablated_inputs
    assert recipe.to_inputs is to_inputs


TOL = 1e-6                                              # amendment 2


def _training_params(arm):
    return {n: p for n, p in arm.named_parameters() if "modality_training" in n}


def test_c_prime_full_run_zero_grads_clip_norm_and_randomisation():
    """(c') amendment 1: one full V2-INC run (selection + refit) on ablated SoccerMon 2020-Q4 inputs, seed 0.
    (i) training-encoder gradients present and exactly zero at every optimiser step; (iii) (amendment 2) the clipping
    norm with and without those parameters differs only by summation order: relative difference <= 1e-6 at every step,
    and the clip factor's relative difference <= 1e-6 wherever clipping is active; (ii) the context
    and L4 of both encoders on all training-side and evaluation inputs are bit-identical after the training-encoder
    weights are replaced by random values (3 draws). Forecasts are discarded, never scored."""
    fd = D.load_fold(D.load(), D.fold("2020-Q4"), history=28)
    recipe.set_determinism()
    arms, log = [], {"enc_steps": [], "readout_clips": 0, "fail_i": 0, "fail_iii": 0, "fail_ret": 0,
                     "max_rel_norm": 0.0, "max_rel_factor_clipped": 0.0, "clipped_steps": 0, "norm_not_bit_identical": 0}
    real_arm, real_clip = recipe.V1FinalArm, torch.nn.utils.clip_grad_norm_
    total_norm = torch.nn.utils.get_total_norm

    def factory(*a, **k):
        arm = real_arm(*a, **k)
        arms.append(arm)
        log["enc_steps"].append(0)
        return arm

    def clip(parameters, max_norm, *a, **k):
        params = list(parameters)
        enc = arms[-1] if arms else None
        own = {id(p) for p in enc.parameters()} if enc is not None else set()
        if not params or not all(id(p) in own for p in params):
            log["readout_clips"] += 1                       # the MLP readout's clipping: passed through unchanged
            return real_clip(params, max_norm, *a, **k)
        tr = {id(p) for p in _training_params(enc).values()}
        tp = [p for p in params if id(p) in tr]
        if len(tp) != 7 or not all(p.grad is not None and bool((p.grad == 0).all()) for p in tp):
            log["fail_i"] += 1
        n_all = total_norm([p.grad for p in params if p.grad is not None], 2.0)
        n_oth = total_norm([p.grad for p in params if p.grad is not None and id(p) not in tr], 2.0)
        a64, o64 = float(n_all), float(n_oth)
        rel = abs(a64 - o64) / o64
        log["norm_not_bit_identical"] += int(not torch.equal(n_all, n_oth))
        log["max_rel_norm"] = max(log["max_rel_norm"], rel)
        bad = rel > TOL
        if a64 > max_norm or o64 > max_norm:                # clipping active
            fa = float(torch.clamp(max_norm / (n_all + 1e-6), max=1.0))
            fo = float(torch.clamp(max_norm / (n_oth + 1e-6), max=1.0))
            rf = abs(fa - fo) / fo
            log["clipped_steps"] += 1
            log["max_rel_factor_clipped"] = max(log["max_rel_factor_clipped"], rf)
            bad |= rf > TOL
        if bad:
            log["fail_iii"] += 1
        out = real_clip(params, max_norm, *a, **k)
        if not torch.equal(out, n_all):
            log["fail_ret"] += 1
        log["enc_steps"][-1] += 1
        return out

    def inspect(arm_fin, x_eval):
        x_tr = AB.ablated_inputs(fd.train, 14)
        res = {"draws": 0, "identical": True}
        for arm in arms:
            ref = [recipe.representations(arm, x) for x in (x_tr, x_eval)]
            params = _training_params(arm)
            keep = {n: p.detach().clone() for n, p in params.items()}
            for draw in range(3):
                g = torch.Generator().manual_seed(100 + draw)
                with torch.no_grad():
                    for p in params.values():
                        p.copy_(torch.randn(p.shape, generator=g) * 3.0)
                got = [recipe.representations(arm, x) for x in (x_tr, x_eval)]
                res["identical"] &= all(np.array_equal(r[k], q[k]) for r, q in zip(ref, got) for k in ("L4", "L3"))
                res["draws"] += 1
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(keep[n])
        return res

    recipe.V1FinalArm, torch.nn.utils.clip_grad_norm_ = factory, clip
    try:
        with AB.wellness_only():
            _, meta = recipe.fit_v1_final(fd, 14, 0, log=lambda *a, **k: None, inspect=inspect)
    finally:
        recipe.V1FinalArm, torch.nn.utils.clip_grad_norm_ = real_arm, real_clip
    assert recipe.V1FinalArm is V1FinalArm and recipe.to_inputs is to_inputs
    n_tr, n_fit = len(fd.train), int(fd.inner_fit.sum())
    per_epoch = [-(-n_fit // recipe.BATCH), -(-n_tr // recipe.BATCH)]
    assert len(arms) == 2
    assert log["enc_steps"][0] == per_epoch[0] * meta["encoder_epochs_run"]
    assert log["enc_steps"][1] == per_epoch[1] * meta["encoder_best_epoch"]
    print("(c') summary:", {k: v for k, v in log.items()}, meta["inspect"])
    assert log["fail_i"] == 0, log                      # (i) exact
    assert meta["inspect"] == {"draws": 6, "identical": True}, meta["inspect"]   # (ii) exact
    assert log["fail_iii"] == 0 and log["fail_ret"] == 0, log   # (iii) numerically equivalent (amendment 2)
