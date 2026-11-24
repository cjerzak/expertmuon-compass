import copy
import json
from pathlib import Path

import numpy as np
import pytest


def training_data():
    rng = np.random.RandomState(42)
    weights = rng.uniform(-0.2, 0.2, (3, 3, 2)).astype("float32")
    gradients = rng.standard_normal((5, *weights.shape)).astype("float32")
    gradients[1, 0] = -0.15 * gradients[0, 0]
    gradients[3, 2] = 0
    active = np.array([[1, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 1], [1, 1, 1]], dtype=bool)
    rates = [0.03, 0.018, 0.012, 0.006, 0.0]
    return weights, gradients, active, rates


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_analytic_factors(backend):
    if backend == "torch":
        array = pytest.importorskip("torch").as_tensor
        from expertmuon_compass.torch import compass_factors
    else:
        pytest.importorskip("optax")
        array = pytest.importorskip("jax.numpy").asarray
        from expertmuon_compass.jax import compass_factors

    o = np.tile(np.diag([1.0, 2.0]), (4, 1, 1)).astype("float32")
    g = o.copy()
    g[1, 0] *= -1
    g[2] *= -1
    g[3] = np.nan  # A masked expert cannot contaminate either family mean.
    active = array([True, True, True, False])
    small = 1e-6 / ((1.0 + 0.6) / 3 + 1e-6)
    expected_c = np.array([1.0, 1.0, small]) * (3 / (2 + small))
    for strength in (0.0, 0.4, 1.0):
        c, radius = compass_factors(array(o), array(g), active=active, row_strength=strength)
        h = (1 - strength) + strength * 1e-6 / (0.5 + 1e-6)
        np.testing.assert_allclose(c, [*expected_c, 1.0], rtol=2e-6)
        np.testing.assert_allclose(radius, [1, np.sqrt((h * h + 4) / 5), 1, 1], rtol=2e-6)
    for kwargs in ({"active": array([False] * 4)}, {"family_scaling": False, "row_radius": False}):
        c, radius = compass_factors(array(o), array(g), **kwargs)
        np.testing.assert_array_equal(c, np.ones(4))
        np.testing.assert_array_equal(radius, np.ones(4))
    for strength in (float("nan"), array(np.float64("nan"))):
        c, radius = compass_factors(array(o), array(g), active=active, row_strength=strength)
        np.testing.assert_allclose(c, [*expected_c, 1.0], rtol=2e-6)
        np.testing.assert_array_equal(radius, [np.nan, np.nan, np.nan, 1.0])
        assert np.asarray(radius).dtype == np.float32
    c, radius = compass_factors(array(o[:1] * 0), array(g[:1]))
    np.testing.assert_array_equal([np.asarray(c), np.asarray(radius)], [[1], [1]])


@pytest.mark.parametrize("backend", ["torch", "torch_gpu", "jax"])
@pytest.mark.parametrize("base", ["muon", "normuon"])
@pytest.mark.parametrize("row_radius", ["scheduled", "always"])
@pytest.mark.parametrize("output_axis", [-2, -1])
def test_paper_trajectory(backend, base, row_radius, output_axis):
    # Frozen outputs from the authors' per-matrix FP32 reference implementation.
    expected = json.loads(Path(__file__).with_name("reference.json").read_text())[base]
    initial, gradients, masks, rates = training_data()
    if output_axis == -1:
        initial = initial.swapaxes(-2, -1)
        gradients = gradients.swapaxes(-2, -1)
    options = {
        "base": base,
        "row_radius": row_radius,
        "peak_lr": rates[0],
        "weight_decay": 0.07,
        "output_axis": output_axis,
    }
    if backend.startswith("torch"):
        torch = pytest.importorskip("torch")
        from expertmuon_compass.torch import ExpertMuonCompass

        device = "cpu"
        if backend == "torch_gpu":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                pytest.skip("requires CUDA or MPS")
        p = torch.nn.Parameter(torch.tensor(initial, device=device))
        opt = ExpertMuonCompass([p], lr=rates[0], **options)
        for lr, gradient, mask in zip(rates, gradients, masks):
            previous = p.detach().clone()
            opt.param_groups[0]["lr"] = lr
            p.grad = torch.tensor(gradient, device=device)
            mask = torch.tensor(mask, device=device)
            opt.step(active={p: mask})
            if base == "muon":
                torch.testing.assert_close(p[~mask], previous[~mask], rtol=0, atol=0)
        weights = p.detach().cpu()
        momentum = opt.state[p]["momentum_buffer"].cpu()
        variance = opt.state[p].get("row_variance")
        if variance is not None:
            variance = variance.cpu()
    else:
        optax = pytest.importorskip("optax")
        import jax
        import jax.numpy as jnp

        from expertmuon_compass.jax import expert_muon_compass

        p = jnp.asarray(initial)
        opt = expert_muon_compass(lambda i: jnp.array(rates)[i], **options)
        state = opt.init(p)
        update = jax.jit(opt.update)
        for gradient, mask in zip(gradients, masks):
            delta, state = update(jnp.asarray(gradient), state, p, active=jnp.asarray(mask))
            p = optax.apply_updates(p, delta)
        weights = p
        momentum = state.momentum
        variance = state.row_variance
        assert int(state.count) == len(rates)

    if output_axis == -1:
        weights = weights.swapaxes(-2, -1)
        momentum = momentum.swapaxes(-2, -1)
    np.testing.assert_allclose(weights, expected["weights"][row_radius], atol=4e-7, rtol=3e-6)
    np.testing.assert_allclose(momentum, expected["momentum"], atol=3e-7, rtol=2e-6)
    if base == "normuon":
        np.testing.assert_allclose(variance, expected["variance"], atol=2e-7, rtol=3e-6)
    else:
        assert variance is None


@pytest.mark.parametrize("base", ["muon", "normuon"])
def test_torch_separate_experts_and_checkpoint(base):
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    weights, grads, masks, rates = training_data()
    packed = torch.nn.Parameter(torch.tensor(weights))
    split = [torch.nn.Parameter(x.clone()) for x in packed.detach()]
    batch_opt = ExpertMuonCompass([packed], lr=rates[0], base=base)
    opt = ExpertMuonCompass([{"params": split, "expert_family": True}], lr=rates[0], base=base)
    for i, (lr, g, mask) in enumerate(zip(rates, grads, masks)):
        packed.grad = torch.tensor(g)
        for p, grad, used in zip(split, g, mask):
            p.grad = torch.tensor(grad) if used else None
        for optimizer in (batch_opt, opt):
            optimizer.param_groups[0]["lr"] = lr
        batch_opt.step(active={packed: torch.tensor(mask)})
        opt.step()
        torch.testing.assert_close(torch.stack(split), packed)
        if i == 1:
            saved = copy.deepcopy(opt.state_dict())
            split = [torch.nn.Parameter(p.detach().clone()) for p in split]
            opt = ExpertMuonCompass([{"params": split, "expert_family": True}])
            opt.load_state_dict(saved)


def test_shared_momentum_and_scheduled_radius():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.zeros(2, 4))
    opt = ExpertMuonCompass([p], lr=0.02, shared_nesterov=False, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5)
    buf = torch.zeros_like(p)
    expected = p.detach().clone()
    for g in (torch.arange(8).reshape(2, 4).float(), torch.eye(2, 4)):
        lr = opt.param_groups[0]["lr"]
        p.grad = g
        buf = 0.95 * buf + g
        x = buf / (buf.norm() + 1e-7)
        for _ in range(5):
            a = x @ x.T
            x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
        expected -= lr * 0.4 * x
        opt.step()
        scheduler.step()
        torch.testing.assert_close(p, expected)
        assert opt.param_groups[0]["peak_lr"] == 0.02


def test_torch_bfloat_checkpoint_and_closure():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.arange(8, dtype=torch.bfloat16).reshape(2, 4))
    opt = ExpertMuonCompass([p], base="normuon")

    def closure():
        opt.zero_grad()
        loss = p.float().square().mean()
        loss.backward()
        return loss

    assert opt.step(closure).item() > 0
    saved = copy.deepcopy(opt.state_dict())
    restored = ExpertMuonCompass([p])
    restored.load_state_dict(saved)
    for key, buffer in opt.state[p].items():
        assert restored.state[p][key].dtype == torch.float32
        torch.testing.assert_close(restored.state[p][key], buffer, rtol=0, atol=0)


def test_jitted_partition_matches_native_adamw():
    optax = pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    p = {"expert": jnp.ones((3, 4, 2)), "shared": jnp.ones((4, 2)), "bias": jnp.ones(2)}
    aux = optax.adamw(0.001, b2=0.95)
    matrix = expert_muon_compass(0.01, shared_nesterov=False)
    tx = optax.partition(
        {"m": matrix, "a": aux},
        {"expert": "m", "shared": "m", "bias": "a"},
        mask_compatible_extra_args=True,
    )
    active = {"expert": jnp.array([True, False, True]), "shared": True, "bias": True}
    u, state = jax.jit(tx.update)(p, tx.init(p), p, active=active)
    ref, _ = aux.update(p["bias"], aux.init(p["bias"]), p["bias"])
    np.testing.assert_allclose(u["bias"], ref, rtol=1e-6)
    np.testing.assert_array_equal(u["expert"][1], 0)
    assert np.any(np.asarray(u["shared"]) != 0)
    assert jax.tree.structure(state) == jax.tree.structure(tx.init(p))


@pytest.mark.parametrize("expert_family", [False, True])
def test_jax_update_dtype_follows_each_parameter_or_gradient(expert_family):
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    dtypes = [jnp.bfloat16, jnp.float16, jnp.float32]
    if jax.config.x64_enabled:
        dtypes.append(jnp.float64)
    params = tuple(jnp.eye(2, 3, dtype=dtype) for dtype in dtypes)
    grads = params[1:] + params[:1]
    coefficient = jnp.asarray(np.float64(0.95))
    tx = expert_muon_compass(
        jnp.asarray(np.float64(0.02)),
        expert_family=expert_family,
        base="normuon",
        momentum=coefficient,
        beta2=coefficient,
        weight_decay=0,
    )
    state = tx.init(params)
    update = jax.jit(tx.update)
    for supplied, targets in ((params, params), (None, grads)):
        deltas, next_state = update(grads, state, supplied)
        for delta, target in zip(deltas, targets):
            assert delta.dtype == target.dtype
            assert float(delta[0, 0]) < 0
        assert all(m.dtype == jnp.float32 for m in next_state.momentum + next_state.row_variance)


@pytest.mark.parametrize("composition", ["raw_add", "ema", "multisteps"])
def test_jax_bfloat16_scan(composition):
    optax = pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    params = jnp.zeros((2, 3, 4), dtype=jnp.bfloat16)
    tx = expert_muon_compass(0.02)
    apply = optax.apply_updates
    if composition == "raw_add":
        apply = jnp.add
    elif composition == "ema":
        tx = optax.chain(tx, optax.ema(0.9))
    else:
        tx = optax.MultiSteps(tx, every_k_schedule=2)

    def step(carry, _):
        p, state = carry
        delta, state = tx.update(jnp.ones_like(p), state, p)
        return (apply(p, delta), state), None

    (weights, _), _ = jax.lax.scan(step, (params, tx.init(params)), None, length=3)
    assert weights.dtype == params.dtype
    assert float(weights[0, 0, 0]) < 0


def test_multisteps_routing_union_matches_two_full_batches():
    optax = pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    params = {"experts": jnp.ones((3, 2, 2)), "head": jnp.ones(2)}
    tx = optax.partition(
        {"matrix": expert_muon_compass(0.02), "aux": optax.adamw(0.003)},
        {"experts": "matrix", "head": "aux"},
        mask_compatible_extra_args=True,
    )
    accum_tx = optax.MultiSteps(tx, every_k_schedule=2)
    accum_state = accum_tx.init(params)
    routed = jnp.zeros(3, dtype=bool)
    expected, full_state = params, tx.init(params)

    @jax.jit
    def microstep(p, state, routed, grads, used):
        routed = routed | used
        delta, state = accum_tx.update(grads, state, p, active={"experts": routed, "head": True})
        routed = jnp.where(accum_tx.has_updated(state), False, routed)
        return optax.apply_updates(p, delta), state, routed

    for first, second in ((0, 1), (2, 2)):
        full_mask = (jnp.arange(3) == first) | (jnp.arange(3) == second)
        micrograds = []
        for expert in (first, second):
            used = jnp.arange(3) == expert
            g = {"experts": used[:, None, None] * jnp.eye(2), "head": jnp.ones(2)}
            micrograds.append(g)
            params, accum_state, routed = microstep(params, accum_state, routed, g, used)
        mean = jax.tree.map(lambda x, y: (x + y) / 2, *micrograds)
        delta, full_state = tx.update(
            mean, full_state, expected, active={"experts": full_mask, "head": True}
        )
        expected = optax.apply_updates(expected, delta)
        for key in expected:
            np.testing.assert_allclose(params[key], expected[key], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(routed, jnp.zeros_like(routed))


def test_packed_muon_orthogonalizes_only_routed_matrices(monkeypatch):
    torch = pytest.importorskip("torch")
    from expertmuon_compass import torch as compass

    batch_sizes = []
    orthogonalize = compass._orthogonalize

    def record(matrix, steps):
        batch_sizes.append(matrix.size(0))
        return orthogonalize(matrix, steps)

    monkeypatch.setattr(compass, "_orthogonalize", record)
    p = torch.nn.Parameter(torch.zeros(16, 3, 2))
    opt = compass.ExpertMuonCompass([p])
    p.grad = torch.ones_like(p)
    for count in (16, 1, 0):
        opt.step(active={p: torch.arange(16) < count})
    assert batch_sizes == [16, 1]


@pytest.mark.parametrize("base", ["muon", "normuon"])
def test_jax_separate_leaf_families(base):
    optax = pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    initial, gradients, masks, _ = training_data()
    packed = jnp.asarray(initial)
    split = {"proj": tuple(packed), "bias": jnp.zeros(2)}
    batch_opt = expert_muon_compass(0.01, base=base)
    family = expert_muon_compass(0.01, base=base, expert_family=True)
    tx = optax.partition(
        {"p": family, "bias": optax.sgd(0.1)},
        {"proj": "p", "bias": "bias"},
        mask_compatible_extra_args=True,
    )
    batch_state, state = batch_opt.init(packed), tx.init(split)
    step, batch_step = jax.jit(tx.update), jax.jit(batch_opt.update)
    for g, used in zip(gradients, masks):
        g, used = jnp.asarray(g), jnp.asarray(used)
        delta, batch_state = batch_step(g, batch_state, packed, active=used)
        updates, state = step(
            {"proj": tuple(g), "bias": jnp.ones(2)},
            state,
            split,
            active={"proj": tuple(used), "bias": True},
        )
        packed = optax.apply_updates(packed, delta)
        split = optax.apply_updates(split, updates)
        np.testing.assert_allclose(jnp.stack(split["proj"]), packed, rtol=2e-6, atol=1e-7)


def test_invalid_groups_and_masks():
    torch = pytest.importorskip("torch")
    from expertmuon_compass.torch import ExpertMuonCompass

    p = torch.nn.Parameter(torch.ones(2, 3, 4))
    with pytest.raises(ValueError, match="2-D"):
        ExpertMuonCompass([{"params": [p], "expert_family": True}])
    opt = ExpertMuonCompass([p])
    p.grad = torch.ones_like(p)
    for invalid in ([], [p], torch.tensor([True, False])):
        with pytest.raises(TypeError, match="mapping"):
            opt.step(active=invalid)
    with pytest.raises(ValueError, match="boolean mask"):
        opt.step(active={p: torch.ones(2)})
    assert not opt.state
    torch.testing.assert_close(p, torch.ones_like(p))


def test_optax_schedule_requires_peak_and_decay_requires_params():
    pytest.importorskip("optax")
    import jax.numpy as jnp

    from expertmuon_compass.jax import expert_muon_compass

    with pytest.raises(ValueError, match="peak_lr"):
        expert_muon_compass(lambda t: 0.01 / (t + 1))
    tx = expert_muon_compass(0.01)
    p = jnp.ones((2, 4))
    with pytest.raises(ValueError, match="pass params"):
        tx.update(p, tx.init(p))
    tx = expert_muon_compass(lambda _: 0.01, row_radius="always", weight_decay=0)
    delta, _ = tx.update(p, tx.init(p))
    assert delta.shape == p.shape
