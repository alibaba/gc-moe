"""ECO placement, metadata and four-rank routed-only CUDA regressions.

Run CPU checks with `python tests/sm100/test_gc_moe_eco.py` or add the CUDA
checks with `torchrun --standalone --nproc-per-node=4 tests/sm100/test_gc_moe_eco.py --gpu`.
"""

from __future__ import annotations

import argparse
import os
import sys
import weakref
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

_REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist

import gc_moe
from gc_moe.apis.gc_moe_eco import ValidatedCall, resolve_shared_block_m
from gc_moe.eco.meta import (
    ECO_META_COPY_WORDS,
    ECO_META_HEADER_WORDS,
    ECO_META_UNIT_OFFSET,
    build_eplb_metas,
    eco_rebalance_place,
    eco_section,
)
from gc_moe.gc_eco import _transpose_scales
from gc_moe.jit_kernels.heuristics.gc_moe_eco import can_fuse_eco_plan, get_role_config
from gc_moe.layout.gc_moe_eco import ECO_SIGNAL_OFFSETS, get_eco_plan_smem_offsets


def _check_placement(weights: np.ndarray, num_ranks: int, num_physical: int) -> np.ndarray:
    phy = eco_rebalance_place(weights, num_ranks, num_physical)
    E, R, P = len(weights), num_ranks, num_physical
    S = P // R
    assert len(phy) == P, (len(phy), P)
    assert eco_rebalance_place(weights, num_ranks, num_physical).tolist() == phy.tolist(), 'not deterministic'
    copies = np.bincount(phy, minlength=E)
    assert np.all(copies >= 1), 'every logical expert needs a copy'
    assert (copies <= R).all(), 'at most one copy per rank'
    for e in range(E):
        slots = np.nonzero(phy == e)[0]
        ranks = slots // S
        assert len(set(ranks.tolist())) == len(ranks), 'duplicate copy on one rank'
        if copies[e] > 1:
            assert all((slots % S) >= S - 4), 'replica slots must sit in the rank tail'
    return phy


def _check_section(phy: np.ndarray, num_ranks: int, num_logical: int) -> None:
    P, R, E = len(phy), num_ranks, num_logical
    S = P // R
    sec = eco_section(phy, R, E).view(np.uint32).astype(np.int64)
    # Recompute the reference tables from phy2log.
    ecnt = np.zeros(E, np.int64)
    act = {}
    for e in range(E):
        seen, slots = set(), []
        for s in np.nonzero(phy == e)[0]:
            if s // S not in seen:
                seen.add(s // S)
                slots.append(int(s))
        act[e] = slots
        ecnt[e] = len(slots)
    eoff = np.concatenate([[0], np.cumsum(ecnt)])[:-1]
    cslot = np.zeros(P, np.int64)
    clen_ref = np.zeros(P, np.int64)
    cst = np.zeros(P, np.int64)
    for e in range(E):
        for j, s in enumerate(act[e]):
            cslot[eoff[e] + j] = s
        for s in np.nonzero(phy == e)[0]:
            cst[s] = eoff[e]
            clen_ref[s] = ecnt[e] if s in act[e] else 0
    base = 4 + 2 * (P - E)
    assert np.array_equal(sec[base:base + P] & 0xff, clen_ref), 'slot canonical length mismatch'
    assert np.array_equal(sec[base:base + P] >> 8, cst), 'slot canonical start mismatch'
    assert np.array_equal(sec[base + P:base + P + E] & 0xff, ecnt), 'expert copy count mismatch'
    assert np.array_equal(sec[base + P:base + P + E] >> 8, eoff), 'expert canonical offset mismatch'
    assert np.array_equal(sec[base + P + E:base + 2 * P + E], cslot), 'canonical slot table mismatch'


def _check_eplb(phy: np.ndarray, num_logical: int) -> None:
    E, P = num_logical, len(phy)
    metas, rows = build_eplb_metas(phy[None, :], E, torch.device('cpu'))
    assert rows.shape == (1, P)
    words = metas[0].view(torch.int32).numpy().astype(np.uint32)
    heads = words[:E].astype(np.int64)
    slots = words[E:].view(np.uint16)
    for e in range(E):
        base, cnt = heads[e] & 0xffff, heads[e] >> 16
        expected = np.nonzero(phy == e)[0]
        assert cnt == len(expected), (e, cnt, len(expected))
        assert np.array_equal(slots[base:base + cnt].astype(np.int64), expected), 'heads/slots disagree with phy2log'


def _check_eco_meta(phy: np.ndarray, num_ranks: int, num_logical: int) -> None:
    meta = gc_moe.build_eco_meta(phy, num_ranks, num_logical)
    assert gc_moe.validate_eco_meta(meta, num_ranks, phy.size) == num_logical
    phy_start = ECO_META_HEADER_WORDS + num_logical * ECO_META_COPY_WORDS
    fixed_start = phy_start + phy.size
    invalid = (
        (0, 0),
        (2, phy.size + num_ranks),
        (ECO_META_UNIT_OFFSET, 0),
        (ECO_META_UNIT_OFFSET, int(meta[ECO_META_UNIT_OFFSET]) + 1),
        (ECO_META_UNIT_OFFSET, meta.numel()),
        (ECO_META_HEADER_WORDS, 0xffff),
        (phy_start, num_logical),
        (fixed_start, -1),
        (meta.numel() - 1, -1),
    )
    for index, value in invalid:
        malformed = meta.clone()
        malformed[index] = value
        try:
            gc_moe.validate_eco_meta(malformed, num_ranks, phy.size, num_logical)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted corrupt EcoMeta word {index}')


def _check_block_m_overrides() -> None:
    query = gc_moe.get_block_m_for_gc_moe_eco
    args = (4, 96, 64, 64, 8)
    with patch.dict(os.environ, {
        'GC_MOE_BLOCK_M': '96',
        'GC_MOE_BLOCK_M_TABLE': '50:64',
        'GC_MOE_SHARED_BLOCK_M': 'auto',
        'GC_MOE_SHARED_SINGLE_WAVE': '0',
    }):
        assert query(*args) == query(*args, shared=True) == 96
        assert query(*args, block_m=128) == query(*args, shared=True, block_m=128) == 128
        with patch.dict(os.environ, {'GC_MOE_BLOCK_M': '0'}):
            assert query(*args) == 64
        with patch.dict(os.environ, {'GC_MOE_SHARED_BLOCK_M': '32'}):
            assert query(*args, shared=True) == 32
            assert query(*args, shared=True, shared_block_m=128) == 128
            assert query(*args, shared=True, num_shared_experts=0) == 96
        invalid = (
            ({}, {'block_m': 17}, 'block_m'),
            ({'GC_MOE_BLOCK_M': '17'}, {}, 'block_m'),
            ({'GC_MOE_BLOCK_M': '0', 'GC_MOE_BLOCK_M_TABLE': '50:17'}, {}, 'block_m'),
            ({}, {'shared': True, 'shared_block_m': 17}, 'shared_block_m'),
            ({'GC_MOE_SHARED_BLOCK_M': '17'}, {'shared': True}, 'shared_block_m'),
        )
        for env, overrides, param in invalid:
            with patch.dict(os.environ, env):
                try:
                    query(*args, **overrides)
                except ValueError as exc:
                    assert str(exc).startswith(f'{param} must be one of')
                else:
                    raise AssertionError(f'accepted unsupported {param}')


def _check_ep16_plan_fusion() -> None:
    ranks, logical = 16, 256
    loads = np.arange(1, logical + 1) ** -0.8
    for physical in (800, 816, 864, 896):
        _check_eco_meta(eco_rebalance_place(loads, ranks, physical), ranks, logical)

    # At 96 KiB of staging, these placements straddle the 68 KiB planner limit.
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '24', 'GC_MOE_PULL_STAGES': '2'}):
        for physical, expected in ((864, True), (896, False)):
            dispatch = get_role_config.__wrapped__(
                1, 64, physical, 2048, local_experts=physical // ranks, self_route=True)
            assert can_fuse_eco_plan(
                physical, ranks, logical, 16, dispatch,
                local_rep=False, use_pull_pipeline=True) == expected

    # The placement fits 68 KiB, but the first concurrent pull starts at byte 59904.
    physical = 800
    scratch = get_eco_plan_smem_offsets(physical, ranks, logical)['size']
    assert 18 * 3328 < scratch <= 68 * 1024
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '30', 'GC_MOE_PULL_STAGES': '1'}):
        dispatch = get_role_config.__wrapped__(
            1, 64, physical, 3328, local_experts=physical // ranks, self_route=True)
        assert not can_fuse_eco_plan(
            physical, ranks, logical, 16, dispatch, local_rep=False, use_pull_pipeline=False)

    # With the same staging, only the scalar path shares the planner CTA with pulls.
    physical = 816
    with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '28', 'GC_MOE_PULL_STAGES': '2'}):
        dispatch = get_role_config.__wrapped__(
            1, 64, physical, 1792, local_experts=physical // ranks, self_route=True)
        scratch = get_eco_plan_smem_offsets(physical, ranks, logical)['size']
        assert 18 * dispatch.pull_stages * dispatch.pull_bytes < scratch <= 68 * 1024
        for use_pull_pipeline in (False, True):
            assert can_fuse_eco_plan(
                physical, ranks, logical, 16, dispatch,
                local_rep=False, use_pull_pipeline=use_pull_pipeline) == use_pull_pipeline
    print('ok EP16 planner scratch and concurrent pull partition')


def _check_shared_single_wave_budget() -> None:
    context = SimpleNamespace(dispatch_sms=20, compute_sms=128)
    runtime = SimpleNamespace(get_context=lambda **_: context)
    env = {
        'GC_MOE_DISPATCH_SMS': '20',
        'GC_MOE_ROUTING_WARPS': '12',
        'GC_MOE_SHARED_BLOCK_M': 'auto',
    }
    query = gc_moe.get_block_m_for_gc_moe_eco
    args = (4, 264, 1920, 128, 8)
    kwargs = dict(shared=True, hidden=2048, intermediate=1024, block_m=16, shared_single_wave=True)
    buffer = SimpleNamespace(group=SimpleNamespace(size=lambda: 4), num_experts=264,
                             num_max_tokens_per_rank=1920, num_topk=8)
    config = ValidatedCall(tokens=128, block_m=16, shared_block_m=0, hidden=2048,
                           intermediate=1024, local_experts=66, shared_experts=1,
                           shared_weight_gran_k=128, clamp=float('inf'), alpha=1.0,
                           fast_math=True, shared_single_wave=True)
    standalone = dict(compute_sms=126, context_compute_sms=128)
    with patch.dict(sys.modules, {'gc_moe.runtime.gc_moe_eco': runtime}), patch.dict(os.environ, env), \
            patch('gc_moe.jit_kernels.heuristics.gc_moe_eco.get_role_config', get_role_config.__wrapped__):
        # BM16 needs 64 compute clusters. The standalone planner leaves 63.
        assert query(*args, **kwargs) == 16
        assert query(*args, eco_logical_experts=256, **kwargs) == 32
        assert query(*args, eco_logical_experts=256, shared_block_m=16, **kwargs) == 16
        try:
            resolve_shared_block_m(config, buffer, **standalone)
        except ValueError as exc:
            assert 'from 16 to 32' in str(exc) and 'shared_l1_acts_sf' in str(exc)
        else:
            raise AssertionError('accepted an ambiguous shared scale layout')
        for block_m in (16, 32):
            explicit = replace(config, shared_block_m=block_m)
            assert resolve_shared_block_m(explicit, buffer, **standalone) == block_m
        assert resolve_shared_block_m(config, buffer, compute_sms=134, context_compute_sms=136) == 16
        with patch.dict(os.environ, {'GC_MOE_SHARED_BLOCK_M': '32'}):
            assert resolve_shared_block_m(config, buffer, **standalone) == 32
        with patch.dict(os.environ, {'GC_MOE_ROUTING_WARPS': '24', 'GC_MOE_PULL_STAGES': '2'}):
            assert query(4, 40, 1920, 128, 4, eco_logical_experts=32, **kwargs) == 16
    print('ok shared single-wave budget with fused and standalone ECO planning')


def _check_cpu() -> None:
    _check_block_m_overrides()
    _check_ep16_plan_fusion()
    _check_shared_single_wave_budget()
    scales = torch.arange(2 * 256 * 8, dtype=torch.int32).reshape(2, 256, 8)
    expected = scales.reshape(2, 2, 4, 32, 8).transpose(2, 3).reshape_as(scales)
    for source in (scales, scales.transpose(-1, -2).contiguous().transpose(-1, -2)):
        packed = _transpose_scales(source)
        assert packed.stride() == (256 * 8, 1, 256)
        assert torch.equal(packed, expected)
    cases = (
        (32, 40, 4),   # general planner path
        (64, 72, 4),   # LEAN planner path
        (64, 80, 8),
        (640, 672, 32),
    )
    for E, P, R in cases:
        pop = 1.0 / (np.arange(E) + 1.0) ** 0.8
        pop /= pop.sum()
        for weights in (pop * (R * 256 * 4), np.full(E, float(R * 256 * 4) / E)):
            phy = _check_placement(weights, R, P)
            _check_section(phy, R, E)
            _check_eplb(phy, E)
            _check_eco_meta(phy, R, E)
        print(f'ok E={E} P={P} R={R}')
    E, P, R = 256, 384, 32
    phy = eco_rebalance_place(np.arange(1, E + 1) ** -1.3, R, P)
    copies = np.bincount(phy, minlength=E)
    assert int((copies * (copies - 1)).sum()) > 2048
    assert int(eco_section(phy, R, E)[2]) == 0
    _check_section(phy, R, E)
    _check_eco_meta(phy, R, E)
    invalid = eco_rebalance_place(np.ones(32), 4, 36)
    try:
        gc_moe.build_eco_meta(invalid, 4, 32)
    except ValueError as exc:
        assert 'multiples of 8' in str(exc)
    else:
        raise AssertionError('accepted an unaligned physical expert count')
    print('all ECO placement checks passed')


@dataclass(frozen=True)
class _Case:
    tokens: int
    topk: int = 4
    hidden: int = 2048
    intermediate: int = 1024
    logical: int = 32
    physical: int = 40
    shared: int = 0
    hot: int = 0
    block_m: int = 64
    uniform_placement: bool = False
    expect_lean: bool | None = None
    eplb: bool = False
    placements: int = 1


def _routed_weights(ids: np.ndarray, case: _Case, device: torch.device):
    weights = []
    for matrix, (n, k) in enumerate(((2 * case.intermediate, case.hidden),
                                      (case.hidden, case.intermediate))):
        payload = torch.empty((len(ids), n, k // 2), device=device, dtype=torch.int8)
        for slot, expert in enumerate(ids):
            gen = torch.Generator(device=device).manual_seed(2 * int(expert) + matrix)
            payload[slot].copy_(torch.randint(-128, 128, (n, k // 2), device=device,
                                              generator=gen, dtype=torch.int16).to(torch.int8))
        scales = torch.full((len(ids), k // 128, n), 0x79797979,
                            device=device, dtype=torch.int32).transpose(-2, -1)
        weights.append((payload, scales))
    return weights


def _shared_weights(case: _Case, device: torch.device):
    weights = []
    gen = torch.Generator(device=device).manual_seed(71)
    shared_i = case.shared * case.intermediate
    for n, k in ((2 * shared_i, case.hidden), (case.hidden, shared_i)):
        payload = (torch.randn((n, k), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)
        scales = torch.full(((k + 511) // 512, n), 0x7F7F7F7F,
                            device=device, dtype=torch.int32).transpose(-2, -1)
        weights.append((payload, scales))
    return weights


def _check_gpu_case(case: _Case, device: torch.device, rank: int, ranks: int) -> None:
    t, topk, e, p = case.tokens, case.topk, case.logical, case.physical
    loads = np.ones(e)
    if not case.uniform_placement:
        loads = 1.0 / (np.arange(e) + 1) ** 0.8
        loads[0] *= 8
    phy = eco_rebalance_place(loads, ranks, p)
    if case.hot:
        assert case.hot <= t and np.count_nonzero(phy == 0) > 1
    if case.uniform_placement:
        assert np.count_nonzero(phy == 0) == 2
        assert int(eco_section(phy, ranks, e)[3]) != 0
    route_scores = np.random.default_rng(43 + rank).random((t, e))
    route_scores[:, 0] = -1.0
    route_scores[:case.hot, 0] = 2.0
    ids = np.argsort(-route_scores, axis=-1)[:, :topk].copy()
    if case.expect_lean is not None:
        assert np.count_nonzero(ids == 0) == case.hot
    routes = torch.from_numpy(ids).to(device)
    route_weights = torch.full((t, topk), 1.0 / topk, device=device)
    gen = torch.Generator(device=device).manual_seed(31 + rank)
    x = (torch.randn((t, case.hidden), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)

    group = dist.group.WORLD
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, e, t, topk, case.hidden,
                                             case.intermediate, num_shared_experts=case.shared)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, p, t, topk, case.hidden,
                                               case.intermediate, num_shared_experts=case.shared)
    for buf in (plain, eco):
        buf.x[:t].copy_(x)
        buf.x_sf[:t].fill_(0x7F7F7F7F)
        buf.topk_idx[:t].copy_(routes)
        buf.topk_weights[:t].copy_(route_weights)
        if case.shared:
            buf.shared_l1_acts_sf.fill_(0x7F7F7F7F)

    plain_ids = np.arange(rank * (e // ranks), (rank + 1) * (e // ranks))
    plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
    plain_kwargs, eco_shared = {}, {}
    if case.shared:
        shared = _shared_weights(case, device)
        p1, p2 = gc_moe.transform_weights_for_gc_moe(*shared)
        e1, e2 = gc_moe.transform_weights_for_gc_moe_eco(*shared)
        plain_kwargs = dict(shared_l1_weights=p1, shared_l2_weights=p2, shared_recipe=(1, 128, 128))
        eco_shared = dict(shared_l1_weights=e1, shared_l2_weights=e2, shared_recipe=(1, 128, 128))

    ref = torch.empty((t, case.hidden), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(ref)
    gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain, **plain_kwargs)
    torch.cuda.synchronize()
    dist.barrier()

    def check(placement: np.ndarray) -> None:
        max_diff = (out.float() - ref.float()).abs().max()
        max_diff = torch.nan_to_num(max_diff, nan=float('inf'))
        dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
        assert max_diff.item() == 0, (case, max_diff.item())
        if case.expect_lean is not None:
            signals = eco.buffer.view(torch.int32)
            plan_ready = (eco.layout.eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4
            epoch = int(signals[plan_ready].item()) - 1
            assert epoch >= 0
            quota = (eco.layout.eco_base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4 + (epoch & 1) * p
            copies = signals[quota:quota + p].cpu().numpy()[placement == 0]
            assert copies.size == 2 and copies.sum() == case.hot * ranks, (case, copies)
            # LEAN assigns whole blocks for 4080 tokens. The even fallback
            # splits this count as 2040/2040, which is not block-aligned.
            if case.expect_lean:
                assert np.all(copies % case.block_m == 0), (case, copies)
            else:
                assert np.all(copies == case.hot * ranks // 2), (case, copies)

    for generation in range(case.placements):
        placement = (phy + generation) % e
        eco_ids = placement[rank * (p // ranks):(rank + 1) * (p // ranks)]
        eco_weights = gc_moe.transform_weights_for_gc_moe_eco(*(
            (payload, scales.contiguous()) for payload, scales in _routed_weights(eco_ids, case, device)
        ))
        eco_kwargs = dict(eco_shared)
        if case.eplb:
            metas, _ = build_eplb_metas(placement, e, device)
            eco_kwargs.update(eplb_meta=metas[0], eplb_logical_experts=e)
        else:
            eco_kwargs['eco_meta'] = gc_moe.build_eco_meta(placement, ranks, e, device)

        def launch():
            gc_moe.fp8_fp4_gc_moe_eco(out, *eco_weights, eco, block_m=case.block_m, **eco_kwargs)

        launch()
        check(placement)
        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(graph):
            launch()
        for _ in range(7):
            graph.replay()
            check(placement)
        if case.placements > 1:
            cache = eco._launch_cache
            contexts = tuple(cache.contexts)
            retained = [weakref.ref(tensor) for pair in eco_weights for tensor in pair]
            retained.extend(weakref.ref(tensor) for entry in cache.dispatch_metas.values()
                            for tensor in entry[:2])
            del eco_weights, eco_kwargs
            assert all(reference() is not None for reference in retained)
            graph.replay()
            check(placement)
            del graph
            eco.release_cached_launches()
            assert not (cache.prepared or cache.dispatch_metas or cache.contexts)
            assert cache.peer_table is None and all(cache not in ctx.graphs for ctx in contexts)
            assert all(reference() is None for reference in retained)
        else:
            del graph
    torch.cuda.synchronize()
    dist.barrier()
    eco.destroy()
    plain.destroy()
    if rank == 0:
        print(f'ok CUDA {case}', flush=True)


def _check_gpu(cases: tuple[_Case, ...]) -> None:
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise RuntimeError('ECO GPU tests require SM100 or SM103')
    dist.init_process_group('nccl', device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    try:
        if ranks != 4:
            raise ValueError('ECO CUDA regression uses four ranks')
        for case in cases:
            _check_gpu_case(case, device, rank, ranks)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true', help='run the four-rank CUDA regression')
    args = parser.parse_args()
    if not args.gpu or int(os.environ.get('RANK', '0')) == 0:
        _check_cpu()
    if args.gpu:
        _check_gpu((
            _Case(1, topk=3),
            _Case(4, placements=5),
            _Case(8, eplb=True),
            _Case(9),
            _Case(64, logical=64, physical=96),
            _Case(2048, logical=64, physical=72, hot=1203),
            _Case(2048, logical=64, physical=96, hot=1203),
            # At 255 BM16 blocks, exercise both compile-time and runtime LEAN selection.
            _Case(1020, topk=1, hidden=4096, hot=1020, block_m=16, uniform_placement=True,
                  expect_lean=True),
            _Case(1021, topk=1, hidden=4096, hot=1020, block_m=16, uniform_placement=True,
                  expect_lean=True),
            _Case(1021, topk=1, hidden=4096, hot=1021, block_m=16, uniform_placement=True,
                  expect_lean=False),
            _Case(2048, topk=1, hidden=4096, hot=2048, block_m=16, uniform_placement=True),
            _Case(4, hidden=1024, intermediate=512, logical=256, physical=1016),
        ))


if __name__ == '__main__':
    main()
