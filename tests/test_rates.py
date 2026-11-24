import copy

import numpy as np
import pytest


def test_torch_tensor_rate_tracks_the_float_scheduler():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    weights = [torch.nn.Parameter(torch.ones(1, 2, 2)) for _ in range(2)]
    opts = [
        ExpertMuonCompass([p], lr=lr, family_scaling=False)
        for p, lr in zip(weights, (0.02, torch.tensor(0.02)))
    ]
    schedulers = [torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.25) for opt in opts]
    for diagonal in ([1.0, 1.0], [-0.1, 1.0], [1.0, -0.2]):
        for p, opt, scheduler in zip(weights, opts, schedulers):
            p.grad = torch.diag(torch.tensor(diagonal)).unsqueeze(0)
            opt.step()
            scheduler.step()
        torch.testing.assert_close(*weights, rtol=1e-6, atol=1e-7)
        assert float(opts[1].param_groups[0]["peak_lr"]) == pytest.approx(0.02)


def test_torch_fullgraph_step_reads_the_current_tensor_rate():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile is unavailable")
    rate = torch.tensor(0.02)
    p = torch.nn.Parameter(torch.ones(1, 2, 2))
    opt = ExpertMuonCompass([p], lr=rate)
    p.grad = torch.ones_like(p)
    opt.step()
    before = p.detach().clone()
    step = torch.compile(opt.step, backend="eager", fullgraph=True)
    rate.zero_()
    step()
    torch.testing.assert_close(p, before, atol=0, rtol=0)
    rate.fill_(0.01)
    step()
    assert not torch.equal(p, before)
    before = p.detach().clone()
    used = torch.tensor([False])
    step(active={p: used})
    torch.testing.assert_close(p, before, atol=0, rtol=0)
    used.fill_(True)
    step(active={p: used})
    assert not torch.equal(p, before)


def test_torch_tensor_rate_ratio_uses_its_original_precision():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.ones(1, 2, 2, dtype=torch.float32))
    opt = ExpertMuonCompass([p], lr=torch.tensor(1e-50, dtype=torch.float64))
    p.grad = torch.ones_like(p)
    opt.step()
    torch.testing.assert_close(p, torch.ones_like(p), atol=0, rtol=0)


def test_torch_restores_peak_from_aliased_scheduler_checkpoint():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.ones(1, 2, 2))
    opt = ExpertMuonCompass([p])
    saved = copy.deepcopy(opt.state_dict())
    group = saved["param_groups"][0]
    group["lr"] = group["peak_lr"] = torch.tensor(0.005)
    group["initial_lr"] = torch.tensor(0.02)
    opt.load_state_dict(saved)
    opt.param_groups[0]["lr"].fill_(0.001)
    assert float(opt.param_groups[0]["peak_lr"]) == pytest.approx(0.02)


def test_torch_zero_start_and_warmup():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.ones(1, 2, 2))
    with pytest.raises(ValueError, match="peak_lr"):
        ExpertMuonCompass([p], lr=0.0)
    for options in ({"peak_lr": 0.02}, {"row_radius": "off"}, {"row_radius": "always"}):
        opt = ExpertMuonCompass([p], lr=0.0, **options)
        before = p.detach().clone()
        p.grad = torch.ones_like(p)
        opt.step()
        torch.testing.assert_close(p, before, atol=0, rtol=0)
        opt.param_groups[0]["lr"] = 0.01
        opt.step()
        assert not torch.equal(p, before)


@pytest.mark.parametrize("base", ["muon", "normuon"])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_mps_weight_decay_with_float64_default(base, tensor_lr):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")
    from expertmuon_compass.torch import ExpertMuonCompass

    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        initial = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        outputs = []
        for device in ("cpu", "mps"):
            p = torch.nn.Parameter(initial.to(device=device, copy=True))
            lr = torch.tensor(0.02) if tensor_lr else 0.02
            opt = ExpertMuonCompass([p], lr=lr, base=base, weight_decay=0.1)
            p.grad = torch.ones_like(p)
            opt.step(active={p: torch.tensor([True, False], device=device)})
            outputs.append(p.detach().cpu())
        torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(outputs[1][1], initial[1], atol=0, rtol=0)
    finally:
        torch.set_default_dtype(original_dtype)


@pytest.mark.parametrize("mode", ["constant", "explicit_peak", "schedule"])
def test_jax_traced_rates_match_eager_updates(mode):
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    p = jnp.zeros((1, 2, 2))
    first = jnp.eye(2)[None]
    second = jnp.diag(jnp.array([-0.1, 1.0]))[None]

    def update(lr, peak):
        rate = (lambda step: lr / (step + 1)) if mode == "schedule" else lr
        tx = expert_muon_compass(rate, peak_lr=None if mode == "constant" else peak)
        delta, state = tx.update(first, tx.init(p), p)
        return tx.update(second, state, p + delta)[0]

    rates, peaks = [0.0, 0.01, 0.02], [0.02, 0.02, 0.03]
    expected = jnp.stack([update(lr, peak) for lr, peak in zip(rates, peaks)])
    actual = jax.jit(jax.vmap(update))(jnp.array(rates), jnp.array(peaks))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-8)
    if mode == "explicit_peak":
        fixed_lr, fixed_peak = jnp.asarray(0.01), jnp.asarray(0.02)
        for run, arg in (
            (lambda p: update(fixed_lr, p), fixed_peak),
            (lambda r: update(r, fixed_peak), fixed_lr),
        ):
            np.testing.assert_allclose(jax.jit(run)(arg), expected[1], rtol=2e-6, atol=1e-8)


def test_jax_validates_concrete_rates_and_traced_shapes():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    for lr in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="learning rate"):
            expert_muon_compass(jnp.asarray(lr))
    with pytest.raises(ValueError, match="peak_lr"):
        expert_muon_compass(0.01, peak_lr=jnp.asarray(0.0))
    with pytest.raises(ValueError, match="scalar"):
        jax.jit(lambda lr: expert_muon_compass(lr).init(jnp.ones((2, 2))).count)(jnp.ones(2))
