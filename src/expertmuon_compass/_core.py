"""The paper's scalar reductions, shared by the two tensor backends."""

import math
from numbers import Integral, Real


NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
SCORE_EPS = 1e-6
COS_EPS = 1e-12


def check_options(
    learning_rate, peak_lr, momentum, ns_steps, weight_decay, base, beta2, row_radius, output_axis
):
    """Validate static optimizer settings and resolve the peak matrix rate."""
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
    if not callable(learning_rate):
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning rate must be finite and nonnegative")
    if peak_lr is not None:
        if not math.isfinite(peak_lr) or peak_lr <= 0:
            raise ValueError("peak_lr must be finite and positive")
        return peak_lr
    if callable(learning_rate):
        if row_radius == "scheduled":
            raise ValueError("supply peak_lr for a learning-rate schedule with a scheduled radius")
        return None
    return learning_rate


def row_strength(lr, peak_lr, row_radius):
    if row_radius == "always":
        return 1.0
    if row_radius == "off" or not peak_lr:
        return 0.0
    return lr / peak_lr


def check_family_shape(direction, gradient):
    if direction.ndim != 3 or direction.shape != gradient.shape or min(direction.shape) == 0:
        raise ValueError(
            "direction and gradient must have matching nonempty (experts, out, in) shapes"
        )


def factors(direction, gradient, active, strength, family_scaling, row_radius, *, xp, family_cast):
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
        count = active.sum().clip(1, None)

        def active_mean(values):
            return (xp.where(active, values, 0.0).sum() / count).clip(SCORE_EPS, None)

        capped = (scores / active_mean(scores)).clip(None, 1.0)
        family = xp.where(active, capped / active_mean(capped), 1.0)

    if row_radius:
        row_cos = row_dot / (xp.sqrt(row_energy) * xp.sqrt(grad_energy) + COS_EPS)
        scores = row_cos.clip(0, None) + SCORE_EPS
        capped = (scores / scores.mean(-1)[..., None]).clip(None, 1.0)
        # This interpolation is exact at either endpoint of the LR schedule.
        if isinstance(strength, Real):
            strength = max(0.0, min(1.0, strength))
        elif getattr(strength, "ndim", None) == 0:
            strength = strength.clip(0.0, 1.0)
        else:
            raise ValueError("row_strength must be a scalar")
        weights = (1.0 - strength) + strength * capped
        weighted_energy = (weights * weights * row_energy).sum(-1)
        radius = xp.where(
            active & (energy > 0), xp.sqrt(weighted_energy / energy.clip(1e-30, None)), 1.0
        )
    return family, radius
