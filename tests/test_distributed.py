from datetime import timedelta

import pytest


def _compare_shards(rank, init_method):
    import torch
    import torch.distributed as dist

    from expertmuon_compass.torch import ExpertMuonCompass

    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        shard = slice(0, 1) if rank == 0 else slice(1, 3)
        rng = torch.Generator().manual_seed(133)
        initial = torch.randn(3, 4, 2, generator=rng)
        grads = torch.randn(5, 3, 4, 2, generator=rng)
        grads[1, 0] = -0.15 * grads[0, 0]
        masks = torch.tensor(
            [[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0], [1, 0, 1]], dtype=torch.bool
        )
        for base in ("muon", "normuon"):
            for separate in (False, True):
                full = torch.nn.Parameter(initial.clone())
                ref = ExpertMuonCompass([full], lr=0.03, base=base)
                if separate:
                    local = [torch.nn.Parameter(p.clone()) for p in initial[shard]]
                else:
                    local = [torch.nn.Parameter(initial[shard].clone())]
                opt = ExpertMuonCompass(local, lr=0.03, base=base, expert_family=separate)
                for g, used in zip(grads, masks):
                    full.grad = g
                    ref.step(active={full: used})
                    if separate:
                        for p, grad, active in zip(local, g[shard], used[shard]):
                            p.grad = grad if active else None
                        opt.step(family_process_group=dist.group.WORLD)
                        actual = torch.stack(local)
                    else:
                        p = local[0]
                        p.grad = g[shard] if used[shard].any() else None
                        opt.step(active={p: used[shard]}, family_process_group=dist.group.WORLD)
                        actual = p
                    torch.testing.assert_close(actual, full[shard], rtol=2e-6, atol=2e-7)
                    for key, value in ref.state[full].items():
                        buffers = [opt.state[p][key] for p in local]
                        actual_state = torch.stack(buffers) if separate else buffers[0]
                        torch.testing.assert_close(actual_state, value[shard], rtol=2e-6, atol=2e-7)
    finally:
        dist.destroy_process_group()


def test_expert_parallel_matches_full_family(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires Gloo")
    torch.multiprocessing.spawn(_compare_shards, args=((tmp_path / "group").as_uri(),), nprocs=2)
