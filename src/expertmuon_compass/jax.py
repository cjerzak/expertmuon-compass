"""Optax transformation and Compass factors for an individual expert family."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import _core

__all__ = ["compass_factors", "expert_muon_compass"]


def _active_mask(active, shape):
    if active is None:
        return jnp.ones(shape, dtype=jnp.bool_)
    active = jnp.asarray(active)
    if active.dtype != jnp.bool_ or active.shape != shape:
        raise ValueError(f"active must be a boolean mask with shape {shape}")
    return active


def compass_factors(
    direction, gradient, *, active=None, row_strength=1.0, family_scaling=True, row_radius=True
):
    """Return FP32 vectors (family factor, scalar radius) for [experts, out, in].

    Supply the proposed descent direction before its minus sign and the current
    gradient. Inactive entries have two unit factors. row_strength is clipped
    to [0, 1]. A NaN strength gives NaN radii for active, nonzero directions.
    Setting either switch to False returns ones for that factor.
    """
    direction = jnp.asarray(direction, dtype=jnp.float32)
    gradient = jnp.asarray(gradient, dtype=jnp.float32)
    _core.check_family_shape(direction, gradient)
    mask = _active_mask(active, direction.shape[:1])
    family_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    family, radius = _core.factors(
        direction,
        gradient,
        mask,
        jnp.asarray(row_strength, dtype=jnp.float32) if row_radius else 0.0,
        family_scaling,
        row_radius,
        xp=jnp,
        family_cast=lambda x: x.astype(family_dtype),
    )
    return family.astype(jnp.float32), radius


def _orthogonalize(matrix, steps):
    x = matrix / (jnp.linalg.norm(matrix) + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    a, b, c = _core.NS_COEFFICIENTS

    def mm(left, right):
        return jnp.matmul(left, right, precision=jax.lax.Precision.HIGHEST)

    def iteration(_, x):
        gram = mm(x, x.T)
        return a * x + mm(b * gram + c * mm(gram, gram), x)

    x = jax.lax.fori_loop(0, steps, iteration, x)
    return x.T if tall else x


class _State(NamedTuple):
    count: jax.Array
    momentum: optax.Updates
    row_variance: optax.Updates | None


def expert_muon_compass(
    learning_rate,
    *,
    momentum=0.95,
    weight_decay=0.01,
    ns_steps=5,
    peak_lr=None,
    row_radius="scheduled",
    family_scaling=True,
    shared_nesterov=True,
    base="muon",
    beta2=0.95,
    output_axis=-2,
    expert_family=False,
):
    """Build an Optax transformation for matrix parameters.

    Each 3-D leaf is a family with a leading expert axis. Each 2-D leaf is a
    shared matrix. With expert_family=True the selected 2-D leaves together
    form one family. Set output_axis=-1 for [expert, input, output] kernels.
    Use optax.partition to select families and AdamW parameters.

    learning_rate accepts a scalar or a schedule of the zero-based step count.
    Supply peak_lr with a schedule, or choose row_radius="always" or "off".
    Scalar rates and explicit peaks may be traced by jit or vmap.
    shared_nesterov=False selects heavy-ball momentum on shared matrices.
    base="normuon" uses the NorMuon direction and its per-row second moment.

    update accepts active= as a pytree matching the matrix parameters, with a
    length-E boolean vector per packed family and a scalar per 2-D leaf.
    Omitting active treats every supplied gradient, including zeros, as routed.
    When accumulating gradients, pass the union of all routing masks for the
    optimizer step. Optax MultiSteps only forwards the current extra arguments.
    Each returned update has its parameter's dtype, or its gradient's dtype
    when params is omitted. Momentum and row variance use FP32.
    """
    _core.check_options(
        learning_rate,
        peak_lr,
        momentum,
        ns_steps,
        weight_decay,
        base,
        beta2,
        row_radius,
        output_axis,
        tracer_type=jax.core.Tracer,
    )
    normuon = base == "normuon"
    # Static coefficients supplied as FP64 arrays must also use FP32 matrix arithmetic.
    momentum = float(momentum)
    beta2 = float(beta2)
    weight_decay = float(weight_decay)

    def output_rows(x):
        return x.swapaxes(-2, -1) if output_axis == -1 else x

    def init_momentum(p):
        if p.ndim not in (2, 3) or min(p.shape) == 0 or not jnp.issubdtype(p.dtype, jnp.floating):
            raise ValueError("use real, nonempty 2-D matrices or 3-D expert families")
        return jnp.zeros_like(p, dtype=jnp.float32)

    def init_fn(params):
        buffers = jax.tree.map(init_momentum, params)
        if expert_family:
            shapes = [p.shape for p in jax.tree.leaves(params)]
            if any(len(shape) != 2 or shape != shapes[0] for shape in shapes):
                raise ValueError("expert_family=True requires equal-shaped 2-D leaves")
        rows = (
            jax.tree.map(lambda m: jnp.zeros_like(output_rows(m)[..., :1]), buffers)
            if normuon
            else None
        )
        return _State(jnp.zeros((), jnp.int32), buffers, rows)

    def update_matrix(gradient, previous, variance, p, active, lr, strength):
        expert = gradient.ndim == 3
        active = _active_mask(active, gradient.shape[:-2])
        mask = active[..., None, None]
        g = jnp.where(mask, gradient.astype(jnp.float32), 0.0)
        nesterov = expert or shared_nesterov
        if normuon:
            buffer = momentum * previous + (1 - momentum) * g
            source = (1 - momentum) * g + momentum * buffer if nesterov else buffer
        else:
            buffer = jnp.where(mask, momentum * previous + g, previous)
            source = g + momentum * buffer if nesterov else buffer

        source = output_rows(source)
        if expert:
            direction = jax.vmap(_orthogonalize, in_axes=(0, None))(source, ns_steps)
        else:
            direction = _orthogonalize(source, ns_steps)
        m, n = direction.shape[-2:]
        scale = 0.2 * math.sqrt(max(m, n))
        if normuon:
            variance = beta2 * variance + (1 - beta2) * jnp.mean(
                direction**2, axis=-1, keepdims=True
            )
            original_norm = jnp.linalg.norm(direction, axis=(-2, -1), keepdims=True)
            direction = direction / (jnp.sqrt(variance) + 1e-10)
            new_norm = jnp.linalg.norm(direction, axis=(-2, -1), keepdims=True)
            direction = direction * (original_norm / (new_norm + 1e-10)) * math.sqrt(max(1, m / n))
            scale = 1.0
        if expert:
            family, radius = compass_factors(
                direction,
                output_rows(g),
                active=active,
                row_strength=strength,
                family_scaling=family_scaling,
                row_radius=row_radius != "off",
            )
            direction = direction * radius[:, None, None] * family[:, None, None]
        update = output_rows(direction) * scale
        if not normuon:
            update = jnp.where(mask, update, 0.0)
        if weight_decay:
            update = update + jnp.where(mask, weight_decay * p.astype(jnp.float32), 0.0)
        return -lr * update, buffer, variance

    def update_fn(updates, state, params=None, *, active=None, **extra_args):
        del extra_args
        if weight_decay and params is None:
            raise ValueError("pass params to update when using weight decay")
        lr = learning_rate(state.count) if callable(learning_rate) else learning_rate
        strength = _core.row_strength(lr, peak_lr, row_radius)
        lr = jnp.asarray(lr, dtype=jnp.float32)
        grads, tree = jax.tree.flatten(updates)
        empty = [None] * len(grads)
        weights = tree.flatten_up_to(params) if params is not None else empty
        activity = tree.flatten_up_to(active) if active is not None else empty
        variances = tree.flatten_up_to(state.row_variance) if normuon else empty
        previous = tree.flatten_up_to(state.momentum)
        if expert_family and grads:
            # Optax selects the family. Stack its leaves for one batched update,
            # then return the original pytree layout for weights and state.
            variances = jnp.stack(variances) if normuon else None
            weights = jnp.stack(weights) if weight_decay else None
            activity = (
                jnp.stack([_active_mask(a, ()) for a in activity]) if active is not None else None
            )
            deltas, buffers, rows = update_matrix(
                jnp.stack(grads), jnp.stack(previous), variances, weights, activity, lr, strength
            )
        else:
            deltas, buffers, rows = [], [], []
            for args in zip(grads, previous, variances, weights, activity):
                delta, buffer, variance = update_matrix(*args, lr, strength)
                deltas.append(delta)
                buffers.append(buffer)
                rows.append(variance)
        next_state = _State(
            optax.safe_increment(state.count),
            tree.unflatten(buffers),
            tree.unflatten(rows) if normuon else None,
        )
        targets = updates if params is None else params
        return optax.tree.cast_like(tree.unflatten(deltas), targets), next_state

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)
