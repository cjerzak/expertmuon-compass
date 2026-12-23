# ExpertMuon-Compass

[![arXiv](https://img.shields.io/badge/arXiv-2610.04140-b31b1b.svg)](https://arxiv.org/abs/2610.04140) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

ExpertMuon-Compass adjusts the length of each expert's Muon update using its alignment with the current gradient. One factor compares experts that perform the same projection in one layer. A second factor measures agreement across the output rows of each matrix and turns it into a single radius. Both multiply the entire update, preserving its direction. [Vaidya et al., ICLR 2027](https://openreview.net/forum?id=TZhaKP3ihm)

This repository contains the optimizer. The training code and per-seed results behind the paper's experiments are in the paper's supplementary material. The [project page](https://neuristemic.ai/expertmuon-compass/) gives an illustrated overview of the method. For a short sample run on a laptop, see [`examples/sample_run.ipynb`](examples/sample_run.ipynb).

The [Lean 4 proofs](verification/README.md) cover the perturbation theorem, the Newton–Schulz bounds, and the real-arithmetic model of the packed JAX update.

## Install

Install the backend you use straight from GitHub.

```sh
python -m pip install 'expertmuon-compass[torch] @ git+https://github.com/cjerzak/expertmuon-compass.git'
# or
python -m pip install 'expertmuon-compass[jax] @ git+https://github.com/cjerzak/expertmuon-compass.git'
```

From a checkout, install the local code. To install both backends, use `'.[torch,jax]'`.

```sh
python -m pip install '.[torch]'
# or
python -m pip install '.[jax]'
```

## PyTorch

Each packed weight has shape `[experts, output, input]`. The router supplies the activity mask after gradient accumulation. This example trains four expert projections and a shared output head for one step.

```python
import torch
from expertmuon_compass.torch import ExpertMuonCompass

experts = torch.nn.Parameter(torch.randn(4, 8, 3) * 0.02)
head = torch.nn.Linear(8, 1)
optimizer = ExpertMuonCompass([experts], lr=0.00125)
aux = torch.optim.AdamW(head.parameters(), lr=0.003, betas=(0.9, 0.95))

x = torch.randn(5, 3)
route = torch.tensor([0, 0, 2, 1, 2])
optimizer.zero_grad(set_to_none=True)
aux.zero_grad(set_to_none=True)
hidden = torch.bmm(experts[route], x.unsqueeze(-1)).squeeze(-1)
loss = head(hidden).square().mean()
loss.backward()
torch.nn.utils.clip_grad_norm_([experts, *head.parameters()], max_norm=1.0)
optimizer.step(active={experts: route.bincount(minlength=len(experts)) > 0})
aux.step()
```

For a model with a separate module per expert, put the matching weights in one parameter group. Repeat for each layer and projection. PyTorch's `grad is None` marks an unused weight. A present gradient whose entries happen to be zero still participates. Ordinary 2-D weights in their own group use the base matrix update. Embeddings, the output head, biases, and normalization parameters can use native AdamW, following the Muon parameter grouping convention. [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) · [Original Muon](https://github.com/KellerJordan/Muon)

```python
optimizer = ExpertMuonCompass([
    {"params": [e.up.weight for e in layer.experts], "expert_family": True},
    {"params": [e.down.weight for e in layer.experts], "expert_family": True},
    {"params": [layer.router.weight, layer.attention.weight]},
], lr=0.00125)
```

Use PyTorch learning-rate schedulers and `state_dict()` as usual. A scheduled radius uses a fixed copy of each group's initial learning rate as its peak. Pass `peak_lr` whenever warmup starts below the intended maximum, including a positive starting rate such as `ExpertMuonCompass([experts], lr=1e-6, peak_lr=0.00125)`. Starting at zero requires an explicit positive peak.

When loading an older checkpoint whose learning rate and peak were the same tensor, Compass uses the scheduler's saved `initial_lr` if available. If a manual schedule overwrote the only copy of the original peak, set `checkpoint["param_groups"][i]["peak_lr"]` to the known peak before loading.

## JAX and Optax

Use one 3-D pytree leaf per expert family. A 2-D leaf assigned to Compass gets the shared matrix update. For a Flax-style kernel stored as `[experts, input, output]`, set `output_axis=-1`. This example uses an Optax schedule, global gradient clipping, and a separate AdamW transformation for the output head. [Optax Muon](https://optax.readthedocs.io/en/latest/api/generated/optax.contrib.muon.html)

```python
import jax
import jax.numpy as jnp
import optax
from expertmuon_compass.jax import expert_muon_compass

params = {"experts": 0.02 * jax.random.normal(jax.random.key(0), (4, 3, 8)),
          "head": jnp.ones((8, 1))}
peak = 0.00125
tx = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.partition(
        {"matrix": expert_muon_compass(optax.cosine_decay_schedule(peak, 1000),
                                       peak_lr=peak, output_axis=-1),
         "aux": optax.adamw(0.003, b2=0.95, weight_decay=0.01)},
        {"experts": "matrix", "head": "aux"},
        mask_compatible_extra_args=True,
    ),
)

@jax.jit
def step(params, state, x, route):
    def loss(p):
        hidden = jnp.einsum("bi,bio->bo", x, p["experts"][route])
        return jnp.square(hidden @ p["head"]).mean()

    grads = jax.grad(loss)(params)
    active = jax.tree.map(lambda _: True, params)
    active["experts"] = jnp.bincount(route, length=params["experts"].shape[0]) > 0
    updates, state = tx.update(grads, state, params, active=active)
    return optax.apply_updates(params, updates), state

params, state = step(params, tx.init(params), jnp.ones((5, 3)), jnp.array([0, 0, 2, 1, 2]))
```

If your model stores individual expert weights as separate 2-D leaves, give all matching leaves one partition label and use `expert_muon_compass(peak, expert_family=True)` for that label. Use a separate label for each layer and projection. The optimizer batches those leaves and returns updates in the model's original pytree layout.

With `mask_compatible_extra_args=True`, give `active` the full structure of `params`. Supply a boolean vector for each packed expert family, a boolean scalar for each separate matrix, and `True` for leaves assigned to AdamW. Omitting `active` makes every entry participate. For sweeps with `jit` or `vmap`, the learning rate and explicit peak can be finite scalar JAX arrays. Learning rates may be zero and explicit peaks must be positive.

### Accumulating microbatches in Optax

`optax.MultiSteps` accumulates gradients and forwards the current call's extra arguments. An expert routed only in the first microbatch still needs its update when the window closes. Carry the union of the routing masks alongside the optimizer state, and clear it after each applied step. The example uses the `tx` and `params` above.

```python
accum_tx = optax.MultiSteps(tx, every_k_schedule=2)
accum_state = accum_tx.init(params)
routed = jnp.zeros(params["experts"].shape[0], dtype=bool)

@jax.jit
def microstep(params, state, routed, grads, route):
    used = jnp.bincount(route, length=routed.size) > 0
    routed = routed | used
    delta, state = accum_tx.update(grads, state, params,
                                   active={"experts": routed, "head": True})
    routed = jnp.where(accum_tx.has_updated(state), False, routed)
    return optax.apply_updates(params, delta), state, routed
```

Call `microstep` with each microbatch's gradients and routes. Keep one mask per packed family when different layers have different routes.

## Distributed training

With PyTorch `DistributedDataParallel`, every replica needs the same activity mask for a packed expert weight. Sum the routing counts over the same microbatches and data-parallel ranks as the gradient. Here `microbatch_routes` contains this replica's expert indices for the current optimizer step.

```python
import torch.distributed as dist

counts = torch.zeros(len(experts), dtype=torch.long, device=experts.device)
for route in microbatch_routes:
    counts += route.reshape(-1).bincount(minlength=len(experts))
dist.all_reduce(counts, group=ddp_model.process_group)
optimizer.step(active={experts: counts > 0})
```

When expert-parallel ranks own different experts from a family, pass their process group to the PyTorch optimizer. Each rank supplies its local parameters and routing mask. Compass sums the active scores and counts across the group for each of the two family means. Matrices and momentum stay with their owners.

```python
optimizer.step(active={local_experts: local_counts > 0}, family_process_group=expert_group)
```

Every member of `expert_group` must own at least one expert from each participating family and visit those families in the same order, including on steps when its local experts received no tokens. Use a process group that supports the parameter device, such as Gloo on CPU or NCCL on CUDA. Pass `dist.group.WORLD` if the entire world shards those families. For replicated DDP weights, the routing-count example above is sufficient. Omitting `family_process_group` computes family means locally.

With a packed Muon family and an explicit routing mask, eager PyTorch runs Newton–Schulz only on the active matrices. Compacting the batch reads the active count and can synchronize an accelerator. Compiled steps and CUDA graph capture use a fixed batch shape. NorMuon also uses the full batch because an inactive expert can still take a momentum step.

In JAX, pass global arrays to `jax.jit`. For packed families, sharding the expert axis with `PartitionSpec("experts", None, None)` works with either automatic or explicit mesh axes. Use automatic sharding when splitting matrix rows or columns. Explicit sharding of those dimensions can raise `ShardingTypeError` in the Newton–Schulz products.

## Settings from the paper

| Parameters | Optimizer | Setting in the paper |
| --- | --- | --- |
| Expert matrices, one family per layer and projection | Compass | Peak rate tuned over three values for each model and budget. The selected rates were 0.00075 to 0.0025. Momentum 0.95, weight decay 0.01. |
| Attention and router matrices | Compass, base matrix update | The same rate, momentum and decay as the experts. |
| Embeddings, untied output head, biases, normalization | AdamW | Peak rate 0.003, betas (0.9, 0.95), weight decay 0.01. |

Every learning rate follows one cosine decay from its peak to zero, without warmup. Gradients are clipped to a global norm of one, and all arithmetic is FP32. The router balances expert load with auxiliary-loss-free bias updates, which are separate from the optimizer. With `base="normuon"`, the paper used NorMuon's own rate scale (0.00566 to 0.016).

## Update and options

For the default Muon base, let `G` be the current gradient. Compass computes `M ← βM + G`, then orthogonalizes `G + βM` with five quintic Newton–Schulz iterations. Each active expert takes the step

```text
W ← (1 − lr × weight_decay) W − lr × c × α × 0.2 √max(out, in) × O
```

Here `O` is the orthogonalized direction. For the family factor `c`, take the positive part of each matrix cosine with `G`, add the score offset, divide by the active family mean, cap at one, and renormalize to mean one. For the radius `α`, compute the analogous capped row scores within each expert and interpolate them toward one as the learning rate falls. The radius is the Frobenius norm of the row-weighted direction divided by the original norm. A zero direction has radius one.

| Option | Default | Effect |
| --- | --- | --- |
| `row_radius` | `"scheduled"` | Strength is `lr / peak_lr`, clipped to [0, 1]. `"always"` keeps strength at one throughout the LR schedule. `"off"` sets the radius to one. |
| `family_scaling` | `True` | Set to `False` for radius-only updates. A singleton expert family also has family factor one. |
| `shared_nesterov` | `True` | Nesterov on expert and shared matrices (N/N). Set to `False` for heavy-ball on shared matrices (N/H). |
| `base` | `"muon"` | `"normuon"` measures alignment on the row-normalized NorMuon update, including its original shape scaling. |
| `momentum`, `ns_steps`, `weight_decay` | `0.95`, `5`, `0.01` | Momentum coefficient, Newton–Schulz iteration count, and decoupled decay. `beta2=0.95` controls NorMuon's row second moment. |
| `output_axis` | `-2` | Axis for output rows in weight storage. Use `-1` for input-by-output kernels. |

NorMuon restores each row-preconditioned matrix's Frobenius norm and scales it by `√max(1, out / in)`. The ratio of Muon's shape factor to NorMuon's is `0.2 √in`. Tune the learning rate for the chosen base and matrix widths. The decoupled decay multiplier on active weights is `1 − lr × weight_decay`.

An inactive Muon expert keeps its weight and momentum. With the NorMuon base, it takes the original zero-gradient momentum step with both Compass factors set to one and decay disabled. Both bases exclude inactive experts from the family means. [NorMuon reference implementation](https://github.com/zichongli5/NorMuon)

Both backends also export `compass_factors(direction, gradient, active=..., row_strength=...)`. Pass one `[experts, output, input]` family and the proposed direction before the minus sign. The result is two vectors, `c` and `α`, which can be applied to another matrix optimizer as `(c * α)[:, None, None] * direction`.

The paper used FP32 weights, gradients, matrix products, and optimizer state. This implementation keeps momentum and matrix arithmetic in FP32. Its per-expert scalars for family normalization use FP64 where available, as in the paper. JAX follows the application's `jax_enable_x64` setting, and PyTorch uses FP32 on MPS. For paper-style CUDA precision in PyTorch, select `torch.set_float32_matmul_precision("highest")` in your training script.

The Optax transformation returns each update in its parameter's dtype. When you omit `params` with `weight_decay=0`, each update takes its gradient's dtype.

## Tests

Run `python -m pip install -e '.[torch,jax]' pytest` and `python -m pytest` from a checkout. The suite checks both backends against five-step trajectories from the authors' FP32 implementation, including missing experts, active zero gradients, and both row schedules.

## Citation

If you use ExpertMuon-Compass, please cite the [paper forthcoming at ICLR 2027](https://openreview.net/forum?id=TZhaKP3ihm). The preprint is available on [arXiv](https://arxiv.org/abs/2610.04140).

```bibtex
@inproceedings{vaidya2027expertmuoncompass,
  title     = {{ExpertMuon-Compass}: Alignment-Guided Step Sizes for Mixture-of-Experts Training},
  author    = {Omatharv Bharat Vaidya and Ashwin Vinod and Pedram Akbarian and
               Aditya Sai Ellendula and Connor T. Jerzak and Nhat Ho},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=TZhaKP3ihm}
}
```
