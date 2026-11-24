"""PyTorch optimizer and Compass factors for an individual expert family."""

import math
from collections.abc import Mapping
from contextlib import nullcontext

import torch
from torch.optim import Optimizer

from . import _core

__all__ = ["ExpertMuonCompass", "compass_factors"]


def _active_mask(active, shape, device):
    if active is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    active = torch.as_tensor(active, device=device)
    if active.dtype != torch.bool or active.shape != shape:
        raise ValueError(f"active must be a boolean mask with shape {tuple(shape)}")
    return active


def compass_factors(
    direction,
    gradient,
    *,
    active=None,
    row_strength=1.0,
    family_scaling=True,
    row_radius=True,
    family_process_group=None,
):
    """Return FP32 vectors (family factor, scalar radius) for [experts, out, in].

    Supply the proposed descent direction before its minus sign and the current
    gradient. Inactive entries have two unit factors. row_strength is clipped
    to [0, 1]. A NaN strength gives NaN radii for active, nonzero directions.
    Setting either switch to False returns ones for that factor. When ranks
    own different experts, pass their process group on every rank to compute
    both family means over all active experts.
    """
    _core.check_family_shape(direction, gradient)
    mask = _active_mask(active, direction.shape[:1], direction.device)
    if isinstance(row_strength, torch.Tensor):
        row_strength = row_strength.to(device=direction.device, dtype=torch.float32)
    # MPS has no float64 kernels. Only these per-expert scalars use float64.
    cast = torch.Tensor.float if direction.device.type == "mps" else torch.Tensor.double

    def sum_across_ranks(totals):
        torch.distributed.all_reduce(totals, group=family_process_group)
        return totals

    family, radius = _core.factors(
        direction.float(),
        gradient.float(),
        mask,
        row_strength,
        family_scaling,
        row_radius,
        xp=torch,
        family_cast=cast,
        sum_across_ranks=sum_across_ranks if family_process_group is not None else None,
    )
    return family.float(), radius


def _orthogonalize(matrix, steps):
    x = matrix / (torch.linalg.vector_norm(matrix, dim=(-2, -1), keepdim=True) + 1e-7)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    a, b, c = _core.NS_COEFFICIENTS
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if tall else x


def _orthogonalize_routed(matrix, steps, active):
    # Boolean compaction has a data-dependent output shape. Keep the fixed
    # batch during compilation and CUDA graph capture.
    if torch.compiler.is_compiling():
        return _orthogonalize(matrix, steps)
    if matrix.is_cuda:
        with torch.cuda.device(matrix.device):
            if torch.cuda.is_current_stream_capturing():
                return _orthogonalize(matrix, steps)
    indices = active.nonzero().flatten()
    if indices.numel() == matrix.size(0):
        return _orthogonalize(matrix, steps)
    direction = matrix.new_zeros(matrix.shape)
    if indices.numel():
        direction[indices] = _orthogonalize(matrix.index_select(0, indices), steps)
    return direction


def _buffer(state, key, like):
    if key not in state:
        state[key] = torch.zeros_like(like, dtype=torch.float32)
    return state[key]


def _batch(matrices):
    if len(matrices) == 1:
        x = matrices[0]
        return x if x.ndim == 3 else x.unsqueeze(0)
    return torch.stack(matrices)


def _autocast_off(device):
    available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    # PyTorch 2.3 predates both MPS autocast and the availability query.
    supported = available(device) if available else device != "mps"
    return torch.autocast(device, enabled=False) if supported else nullcontext()


def _snapshot_peak_lr(group, *, from_checkpoint=False):
    peak = group["peak_lr"]
    if peak is None:
        peak = group["lr"]
    elif from_checkpoint and isinstance(peak, torch.Tensor) and peak is group["lr"]:
        # Older checkpoints could share a tensor that the scheduler overwrote.
        peak = group.get("initial_lr", peak)
    peak = float(peak.detach() if isinstance(peak, torch.Tensor) else peak)
    if group["row_radius"] == "scheduled" and not (math.isfinite(peak) and peak > 0):
        raise ValueError("supply a positive peak_lr when starting at lr=0 with a scheduled radius")
    return peak


class ExpertMuonCompass(Optimizer):
    """Muon with Compass scaling on expert matrices and decoupled weight decay.

    Each 3-D parameter holds one family. A parameter group with
    expert_family=True groups separate, same-shaped 2-D weights into one
    family. Other 2-D matrices use the base update. output_axis identifies
    the output features among the final two axes.

    The initial group lr is the default peak_lr for a scheduled row radius.
    Supply the intended peak_lr whenever warmup starts below the peak.
    row_radius="always" fixes its strength at one and "off" disables it.
    shared_nesterov=False selects heavy-ball momentum on shared matrices.
    base="normuon" uses the NorMuon direction and its per-row second moment.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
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
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
            "peak_lr": peak_lr,
            "row_radius": row_radius,
            "family_scaling": family_scaling,
            "shared_nesterov": shared_nesterov,
            "base": base,
            "beta2": beta2,
            "output_axis": output_axis,
            "expert_family": expert_family,
        }
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        try:
            if callable(group["lr"]):
                # Keep the existing ValueError contract for invalid group learning rates.
                raise ValueError(  # noqa: TRY004
                    "supply a scalar lr and use a PyTorch learning-rate scheduler"
                )
            _core.check_options(
                group["lr"],
                group["peak_lr"],
                group["momentum"],
                group["ns_steps"],
                group["weight_decay"],
                group["base"],
                group["beta2"],
                group["row_radius"],
                group["output_axis"],
            )
            group["peak_lr"] = _snapshot_peak_lr(group)
            params = group["params"]
            if len(set(params)) != len(params):
                raise ValueError("each parameter must appear only once in the optimizer")
            for p in params:
                if p.ndim not in (2, 3) or min(p.shape) == 0 or not p.is_floating_point():
                    raise ValueError("use real, nonempty 2-D matrices or 3-D expert families")
                if group["expert_family"] and (
                    p.ndim != 2 or p.shape != params[0].shape or p.device != params[0].device
                ):
                    raise ValueError(
                        "expert_family=True requires equal-shaped 2-D weights on one device"
                    )
        except (TypeError, ValueError):
            self.param_groups.pop()
            raise

    def load_state_dict(self, state_dict):
        state_dict = {
            **state_dict,
            "param_groups": [
                {**group, "peak_lr": _snapshot_peak_lr(group, from_checkpoint=True)}
                for group in state_dict["param_groups"]
            ],
        }
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict casts floating buffers to the parameter dtype.
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            for p, key in zip(group["params"], saved["params"]):
                if p.dtype != torch.float32:
                    for name, value in state_dict["state"].get(key, {}).items():
                        if name in ("momentum_buffer", "row_variance"):
                            self.state[p][name] = value.to(
                                device=p.device, dtype=torch.float32, copy=True
                            )

    @torch.no_grad()
    def step(self, closure=None, *, active=None, family_process_group=None):
        """Take one step. active optionally maps parameters to boolean routing masks.

        Use a length-E mask for packed families and a scalar for a 2-D weight.
        A missing gradient always marks the corresponding weight inactive.
        Pass family_process_group when the expert families are sharded across
        that group. Each rank must visit the same families in the same order.
        """
        if active is not None and not isinstance(active, Mapping):
            raise TypeError("active must be a mapping from parameters to boolean routing masks")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        masks = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.grad.layout != torch.strided:
                    raise ValueError("ExpertMuonCompass requires dense matrix gradients")
                if active is not None and p in active:
                    masks[p] = _active_mask(active[p], p.shape[:-2], p.device)
        if active is not None and len(masks) != len(active):
            raise ValueError("active contains a parameter outside this optimizer")

        for group in self.param_groups:
            params = group["params"]
            units = [params] if group["expert_family"] else ([p] for p in params)
            for unit in units:
                if not unit:
                    continue
                expert = group["expert_family"] or unit[0].ndim == 3
                process_group = family_process_group if expert and group["family_scaling"] else None
                # Ranks with no routed experts still contribute to the two family means.
                if group["base"] == "muon" and process_group is None:
                    unit = [p for p in unit if p.grad is not None]
                if unit:
                    with _autocast_off(unit[0].device.type):
                        self._step_matrices(unit, group, masks, process_group)
        return loss

    def _step_matrices(self, params, group, masks, process_group):
        packed = params[0].ndim == 3
        expert = packed or group["expert_family"]
        activity = []
        gradients = []
        for p in params:
            if p.grad is None:
                activity.append(torch.zeros(p.shape[:-2], device=p.device, dtype=torch.bool))
                gradients.append(torch.zeros_like(p, dtype=torch.float32))
            else:
                activity.append(_active_mask(masks.get(p), p.shape[:-2], p.device))
                gradients.append(p.grad.float())
        active = activity[0] if packed else torch.stack(activity)
        mask = active[:, None, None]
        g = _batch(gradients).masked_fill(~mask, 0.0)
        buffers = [_buffer(self.state[p], "momentum_buffer", p) for p in params]
        previous = _batch(buffers)
        beta = group["momentum"]
        normuon = group["base"] == "normuon"
        nesterov = expert or group["shared_nesterov"]
        if normuon:
            momentum = previous.lerp(g, 1 - beta)
            source = g.lerp(momentum, beta) if nesterov else momentum
        else:
            # Older MPS kernels write torch.where results incorrectly into transposed strides.
            momentum = torch.where(mask, previous * beta + g, previous, out=g.new_empty(g.shape))
            source = g.add(momentum, alpha=beta) if nesterov else momentum

        transpose = group["output_axis"] == -1
        source = source.mT if transpose else source
        if packed and not normuon and (params[0] in masks or params[0].grad is None):
            direction = _orthogonalize_routed(source, group["ns_steps"], active)
        else:
            direction = _orthogonalize(source, group["ns_steps"])
        m, n = direction.shape[-2:]
        scale = 0.2 * math.sqrt(max(m, n))
        if normuon:
            rows = [
                _buffer(self.state[p], "row_variance", (p.mT if transpose else p)[..., :1])
                for p in params
            ]
            variance = _batch(rows).lerp(
                direction.square().mean(-1, keepdim=True), 1 - group["beta2"]
            )
            original_norm = torch.linalg.vector_norm(direction, dim=(-2, -1), keepdim=True)
            direction = direction / (variance.sqrt() + 1e-10)
            new_norm = torch.linalg.vector_norm(direction, dim=(-2, -1), keepdim=True)
            direction = direction * (original_norm / (new_norm + 1e-10)) * math.sqrt(max(1, m / n))
            scale = 1.0
            for row, new in zip(rows, [variance] if packed else variance.unbind()):
                row.copy_(new)

        lr = group["lr"]
        if expert:
            strength = _core.row_strength(lr, group["peak_lr"], group["row_radius"])
            family, radius = compass_factors(
                direction,
                g.mT if transpose else g,
                active=active,
                row_strength=strength,
                family_scaling=group["family_scaling"],
                row_radius=group["row_radius"] != "off",
                family_process_group=process_group,
            )
            direction = direction * radius[:, None, None] * family[:, None, None]
        if not normuon:
            direction = direction.masked_fill(~mask, 0.0)
        if transpose:
            direction = direction.mT
        updates = [direction] if packed else direction.unbind()
        momenta = [momentum] if packed else momentum.unbind()
        if isinstance(lr, torch.Tensor):
            lr = lr.to(direction)
        step_size = -lr * scale
        if group["weight_decay"]:
            decay = torch.as_tensor(
                1.0 - lr * group["weight_decay"], device=direction.device, dtype=direction.dtype
            )
        for p, buffer, new, update, used in zip(params, buffers, momenta, updates, activity):
            buffer.copy_(new)
            if group["weight_decay"]:
                p.mul_(torch.where(used[..., None, None], decay, 1.0))
            if isinstance(step_size, torch.Tensor):
                p.addcmul_(update, step_size)
            else:
                p.add_(update, alpha=step_size)
