import pytest

torch = pytest.importorskip("torch")


def _batch(B=8, T=7):
    g = torch.Generator().manual_seed(0)
    xt, xw = torch.randn(B, T, 5, generator=g), torch.randn(B, T, 15, generator=g)
    mt = torch.rand(B, T, generator=g) > 0.3
    mw = torch.rand(B, T, generator=g) > 0.3
    mt[0], mw[0] = False, False                                     # a fully empty window
    mt[1, 3], mw[1, 3] = False, False                               # a single empty day
    return xt, mt, xw, mw, torch.randn(B, 15, generator=g)


@pytest.mark.parametrize("fusion", ["cross_attention", "concat"])
def test_jepa_forward_backward(fusion):
    from synth_v0.config import ModelConfig
    from synth_v0.models import JEPA, jepa_loss
    m = JEPA(ModelConfig(fusion=fusion))
    xt, mt, xw, mw, tgt = _batch()
    out = m(xt, mt, xw, mw, xw_target=tgt)
    assert out["pred"].shape == (8, 64) and out["target"].shape == (8, 64)
    loss = jepa_loss(out["pred"], out["target"])
    loss.backward()
    assert torch.isfinite(loss)
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert all(p.grad is None for p in m.target_encoder.parameters())
    assert m.backbone.train_enc.net[0].weight.grad.abs().sum() > 0
    assert m.backbone.well_enc.net[0].weight.grad.abs().sum() > 0


def test_masked_modality_gets_zero_attention_and_empty_state():
    from synth_v0.config import ModelConfig
    from synth_v0.models import CrossAttentionFusion
    f = CrossAttentionFusion(ModelConfig()).eval()
    tok = torch.randn(3, 2, 64)
    present = torch.tensor([[True, False], [False, True], [False, False]])
    s, w = f(tok, present)
    assert torch.allclose(w[0], torch.tensor([1.0, 0.0])) and torch.allclose(w[1], torch.tensor([0.0, 1.0]))
    assert torch.allclose(s[2], f.empty_state)


def test_ema_update_moves_target_toward_online():
    from synth_v0.config import ModelConfig
    from synth_v0.models import JEPA
    m = JEPA(ModelConfig())
    with torch.no_grad():
        for p in m.backbone.well_enc.parameters():
            p.add_(1.0)
    before = [p.clone() for p in m.target_encoder.parameters()]
    m.ema_update(0.9)
    for b, t, o in zip(before, m.target_encoder.parameters(), m.backbone.well_enc.parameters()):
        assert torch.allclose(t, 0.9 * b + 0.1 * o, atol=1e-6)
    m.train()
    assert not m.target_encoder.training
