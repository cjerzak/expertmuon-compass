"""The paper's scalar reductions, shared by the two tensor backends."""

import math
from numbers import Integral, Real

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
SCORE_EPS = 1e-6
COS_EPS = 1e-12


def check_options(
    learning_rate,
    peak_lr,
    momentum,
    ns_steps,
    weight_decay,
    base,
    beta2,
    row_radius,
    output_axis,
    *,
    tracer_type=(),
):
    """Validate optimizer settings. Traced rates have a known shape and dtype."""
    if base not in ("muon", "normuon"):
        raise ValueError("base must be 'muon' or 'normuon'")
    if row_radius not in ("scheduled", "always", "off"):
        raise ValueError("row_radius must be 'scheduled', 'always' or 'off'")
    if output_axis not in (-2, -1):
        raise ValueError("output_axis must be -2 or -1")
    if not isinstance(ns_steps, Integral) or isinstance(ns_steps, bool) or ns_steps < 1:
        raise ValueError("ns_steps must be a positive integer")
    for name, value in (("momentum", momentum), ("beta2", beta2)):
        if not 0 <= value < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")

    def check_rate(value, name, *, positive):
        if not isinstance(value, Real) and getattr(value, "ndim", None) != 0:
            raise ValueError(f"{name} must be a real scalar")
        if isinstance(value, tracer_type):
            if value.dtype.kind == "c":
                raise ValueError(f"{name} must be a real scalar")
            return
        number = float(value)
        if not math.isfinite(number) or (number <= 0 if positive else number < 0):
            bound = "positive" if positive else "nonnegative"
            raise ValueError(f"{name} must be finite and {bound}")

    if not callable(learning_rate):
        check_rate(learning_rate, "learning rate", positive=False)
    elif peak_lr is None and row_radius == "scheduled":
        raise ValueError("supply peak_lr for a learning-rate schedule with a scheduled radius")
    if peak_lr is not None:
        check_rate(peak_lr, "peak_lr", positive=True)


def row_strength(lr, peak_lr, row_radius):
    if row_radius == "off":
        return 0.0
    # A constant Optax rate is its own peak, including during a sweep under vmap.
    if row_radius == "always" or peak_lr is None:
        return 1.0
    return lr / peak_lr


def check_family_shape(direction, gradient):
    if direction.ndim != 3 or direction.shape != gradient.shape or min(direction.shape) == 0:
        raise ValueError(
            "direction and gradient must have matching nonempty (experts, out, in) shapes"
        )


def factors(
    direction,
    gradient,
    active,
    strength,
    family_scaling,
    row_radius,
    *,
    xp,
    family_cast,
    sum_across_ranks=None,
):
    """Reduce within output rows, then across active experts of this one family."""
    ones = xp.ones_like(direction[:, 0, 0])
    family, radius = ones, ones
    if not (family_scaling or row_radius):
        return family, radius

    row_dot = (direction * gradient).sum(-1)
    row_energy = (direction * direction).sum(-1)
    grad_energy = (gradient * gradient).sum(-1)
    energy = row_energy.sum(-1)

    if family_scaling:
        dot = family_cast(row_dot.sum(-1))
        norm = family_cast(xp.sqrt(energy))
        grad_norm = family_cast(xp.sqrt(grad_energy.sum(-1)))
        scores = (dot / (norm * grad_norm + COS_EPS)).clip(0, None) + SCORE_EPS
        local_count = active.sum()

        def active_mean(values):
            total = xp.where(active, values, 0.0).sum()
            count = local_count
            if sum_across_ranks is not None:
                total, count = sum_across_ranks(xp.stack((total, family_cast(count))))
            return (total / count.clip(1, None)).clip(SCORE_EPS, None)

        capped = (scores / active_mean(scores)).clip(None, 1.0)
        family = xp.where(active, capped / active_mean(capped), 1.0)

    if row_radius:
        row_cos = row_dot / (xp.sqrt(row_energy) * xp.sqrt(grad_energy) + COS_EPS)
        scores = row_cos.clip(0, None) + SCORE_EPS
        capped = (scores / scores.mean(-1)[..., None]).clip(None, 1.0)
        # This interpolation is exact at either endpoint of the LR schedule.
        if isinstance(strength, Real):
            # Keep NaN as the first operand so it propagates as in tensor.clip.
            strength = min(max(strength, 0.0), 1.0)
        else:
            try:
                ndim = strength.ndim
            except AttributeError:
                ndim = None
            if ndim != 0:
                raise ValueError("row_strength must be a scalar")
            strength = strength.clip(0.0, 1.0)
        weights = (1.0 - strength) + strength * capped
        weighted_energy = (weights * weights * row_energy).sum(-1)
        radius = xp.where(
            active & (energy > 0), xp.sqrt(weighted_energy / energy.clip(1e-30, None)), 1.0
        )
    return family, radius
