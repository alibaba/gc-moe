"""ECO placement, metadata and routed-only CUDA regressions on four or eight ranks.

Run the CPU checks with `python tests/sm100/test_gc_moe_eco.py` or run the
full suite with `torchrun --standalone --nproc-per-node=8 tests/sm100/test_gc_moe_eco.py`.
"""

from __future__ import annotations

import argparse
import os
import sys
import weakref
from collections.abc import Callable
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
    tokens: int | tuple[int, ...]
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
    check_balance: bool = False
    shared_weight_gran_k: int = 128
    all_routes_invalid: bool = False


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
    from tests.sm100.test_gc_moe_se import cast_shared_weight_to_fp8

    weights = []
    gen = torch.Generator(device=device).manual_seed(71)
    shared_i = case.shared * case.intermediate
    recipe = (1, 1, 32) if case.shared_weight_gran_k == 32 else (1, 128, 128)
    for n, k in ((2 * shared_i, case.hidden), (case.hidden, shared_i)):
        weight = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.05
        weights.append(cast_shared_weight_to_fp8(weight, recipe))
    return weights


def _plan_quota_views(buffer) -> tuple[torch.Tensor, torch.Tensor]:
    signals = buffer.buffer.view(torch.int32)
    base = buffer.layout.eco_base
    ready = (base + ECO_SIGNAL_OFFSETS['eco_plan_ready']) // 4
    physical = buffer.num_experts
    quota = (base + ECO_SIGNAL_OFFSETS['eco_quota']) // 4
    return signals[ready], signals[quota:quota + 2 * physical].view(2, physical)


def _read_plan_quotas(buffer) -> np.ndarray:
    ready, banks = _plan_quota_views(buffer)
    epoch = int(ready.item()) - 1
    assert epoch >= 0, 'online planner did not publish a quota table'
    return banks[epoch & 1].cpu().numpy()


def _check_gpu_case(case: _Case, device: torch.device, rank: int, ranks: int) -> None:
    tokens = case.tokens if isinstance(case.tokens, tuple) else (case.tokens,) * ranks
    assert len(tokens) == ranks and min(tokens) >= 0, (case, ranks)
    t, capacity = tokens[rank], max(1, max(tokens))
    topk, e, p = case.topk, case.logical, case.physical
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
    if case.all_routes_invalid:
        ids.fill(-1)
    routes = torch.from_numpy(ids).to(device)
    route_weights = torch.full((t, topk), 1.0 / topk, device=device)
    gen = torch.Generator(device=device).manual_seed(31 + rank)
    x = (torch.randn((t, case.hidden), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)

    group = dist.group.WORLD
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, e, capacity, topk, case.hidden,
                                             case.intermediate, num_shared_experts=case.shared)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, p, capacity, topk, case.hidden,
                                               case.intermediate, num_shared_experts=case.shared)
    for buf in (plain, eco):
        buf.x[:t].copy_(x)
        buf.x_sf[:t].fill_(0x7F7F7F7F)
        buf.topk_idx.fill_(-1)
        buf.topk_idx[:t].copy_(routes)
        buf.topk_weights[:t].copy_(route_weights)
        if case.shared:
            buf.shared_l1_acts_sf.fill_(0x7F7F7F7F)
    if isinstance(case.tokens, tuple) and t < capacity:
        # Simulate live route IDs left in this workspace by a longer batch.
        eco.topk_idx[t:capacity] = torch.arange(topk, device=device)

    plain_ids = np.arange(rank * (e // ranks), (rank + 1) * (e // ranks))
    plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
    plain_kwargs, eco_shared = {}, {}
    if case.shared:
        shared = _shared_weights(case, device)
        p1, p2 = gc_moe.transform_weights_for_gc_moe(*shared)
        e1, e2 = gc_moe.transform_weights_for_gc_moe_eco(*shared)
        recipe = (1, 1, 32) if case.shared_weight_gran_k == 32 else (1, 128, 128)
        plain_kwargs = dict(shared_l1_weights=p1, shared_l2_weights=p2, shared_recipe=recipe)
        eco_shared = dict(shared_l1_weights=e1, shared_l2_weights=e2)
        if case.shared_weight_gran_k != 32:
            eco_shared['shared_recipe'] = recipe

    ref = torch.empty((t, case.hidden), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(ref)
    gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain, **plain_kwargs)
    torch.cuda.synchronize()
    dist.barrier()

    if case.all_routes_invalid and case.shared:
        from tests.sm100.test_gc_moe_se import cosine, dequantize_reference, reference_linear_pair

        shared_l1, shared_l2 = [dequantize_reference(pair, case.shared_weight_gran_k) for pair in shared]
        expected_shared = reference_linear_pair(x.float(), shared_l1, shared_l2, float('inf'))
        agreement = torch.tensor(cosine(ref, expected_shared), device=device)
        dist.all_reduce(agreement, op=dist.ReduceOp.MIN)
        assert agreement.item() >= 0.99, (case, agreement.item())

    general_plan = eco_section(phy, ranks, e)[3] == 0
    check_counts = case.check_balance or (isinstance(case.tokens, tuple) and general_plan)
    if case.check_balance:
        assert case.hot > 0 and general_plan, 'requires the general planner'
    if check_counts:
        counts = torch.from_numpy(np.bincount(ids[ids >= 0], minlength=e)).to(device)
        dist.all_reduce(counts)
        expected_counts = counts.cpu().numpy()

    def check(placement: np.ndarray) -> None:
        max_diff = (out.float() - ref.float()).abs().max() if t else out.new_zeros((), dtype=torch.float32)
        max_diff = torch.nan_to_num(max_diff, nan=float('inf'))
        dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
        assert max_diff.item() == 0, (case, max_diff.item())
        if check_counts:
            quotas = _read_plan_quotas(eco)
            totals = np.zeros(e, dtype=np.int64)
            np.add.at(totals, placement, quotas)
            assert np.all(quotas >= 0) and np.array_equal(totals, expected_counts), (case, totals, expected_counts)
            if case.check_balance:
                copies = quotas[placement == 0]
                assert copies.size > 1 and copies.min() > 0, (case, copies)
                blocks = (copies + case.block_m - 1) // case.block_m
                assert blocks.max() - blocks.min() <= 1, (case, copies, blocks)
        if case.expect_lean is not None:
            copies = _read_plan_quotas(eco)[placement == 0]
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
            if isinstance(case.tokens, tuple):
                eco_kwargs['num_tokens_per_rank'] = tokens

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


def _check_rank_token_switch(case: _Case, device: torch.device, rank: int, ranks: int, *, fused: bool) -> None:
    vectors = ((case.tokens, 32, 0, 64) + (16,) * (ranks - 4),
               (case.tokens, 32, 64, 0) + (16,) * (ranks - 4))
    counts = tuple(vector[rank] for vector in vectors)
    rows = np.arange(case.tokens * case.topk).reshape(case.tokens, case.topk)
    half = case.logical // 2
    routes = [(rows + 7 * source) % half + (source % 2) * half for source in range(ranks)]
    expected_counts = [np.bincount(np.concatenate([ids[:t].ravel() for ids, t in zip(routes, vector)]),
                                   minlength=case.logical) for vector in vectors]
    assert not np.array_equal(*expected_counts)
    placement = eco_rebalance_place(np.arange(1, case.logical + 1) ** -0.8, ranks, case.physical)
    assert eco_section(placement, ranks, case.logical)[3] == 0, 'requires the general planner'
    meta = gc_moe.build_eco_meta(placement, ranks, case.logical, device)
    group = dist.group.WORLD
    geometry = (case.tokens, case.topk, case.hidden, case.intermediate)
    plain = gc_moe.get_symm_buffer_for_gc_moe(group, case.logical, *geometry)
    eco = gc_moe.get_symm_buffer_for_gc_moe_eco(group, case.physical, *geometry)
    graphs = []
    try:
        gen = torch.Generator(device=device).manual_seed(77 + rank)
        x = (torch.randn((case.tokens, case.hidden), device=device, generator=gen) * 0.125).to(torch.float8_e4m3fn)
        ids = torch.from_numpy(routes[rank]).to(device)
        sf_rows = torch.arange(case.tokens, device=device, dtype=torch.int32)[:, None]
        sf_cols = torch.arange(case.hidden // 128, device=device, dtype=torch.int32)[None, :]
        exponents = 121 + (sf_rows + 3 * sf_cols + rank) % ranks
        scales = exponents * 0x01010101
        for buf in (plain, eco):
            buf.x[:case.tokens].copy_(x)
            buf.x_sf[:case.tokens].copy_(scales)
            buf.topk_idx[:case.tokens].copy_(ids)
            buf.topk_weights[:case.tokens].fill_(1.0 / case.topk)

        plain_ids = np.array_split(np.arange(case.logical), ranks)[rank]
        eco_ids = np.array_split(placement, ranks)[rank]
        plain_weights = gc_moe.transform_weights_for_gc_moe(*_routed_weights(plain_ids, case, device))
        eco_weights = gc_moe.transform_weights_for_gc_moe_eco(*(
            (payload, scales.contiguous()) for payload, scales in _routed_weights(eco_ids, case, device)))
        storage = torch.empty((case.tokens, case.hidden), device=device, dtype=torch.bfloat16)
        refs = [torch.empty_like(storage[:count]) for count in counts]
        torch.cuda.synchronize()
        dist.barrier()
        for ref in refs:
            gc_moe.fp8_fp4_gc_moe(ref, *plain_weights, plain)
            torch.cuda.synchronize()
            dist.barrier()

        def launch(index):
            gc_moe.fp8_fp4_gc_moe_eco(storage[:counts[index]], *eco_weights, eco, eco_meta=meta,
                                     block_m=case.block_m, num_tokens_per_rank=vectors[index])

        plan_ready, quota_banks = _plan_quota_views(eco)

        def check(index, output, ready, banks):
            epoch = int(ready.item()) - 1
            matches = torch.equal(output, refs[index])
            totals = np.zeros(case.logical, dtype=np.int64)
            np.add.at(totals, placement, banks[epoch & 1].cpu().numpy())
            correct = epoch >= 0 and matches and np.array_equal(totals, expected_counts[index])
            failed = torch.tensor(int(not correct), device=device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            assert failed.item() == 0, (vectors[index], rank, epoch, matches, totals, expected_counts[index])

        # Snapshot each result on the launch stream. Both quota banks are kept
        # so selecting the published epoch does not synchronize between launches.
        queued = []
        for index in (0, 1, 0):
            output = storage[:counts[index]]
            output.fill_(float('nan'))
            launch(index)
            queued.append((index, output.clone(), plan_ready.clone(), quota_banks.clone()))
        for snapshot in queued:
            check(*snapshot)

        cache = eco._launch_cache
        prepared_count = len(set(counts))
        assert len(cache.dispatch_metas) == 1 and len(cache.prepared) == prepared_count
        assert sum(len(ctx.graphs[cache]) for ctx in cache.contexts) == prepared_count
        expected_roles = (1, 2, 3) if fused else (1, 2, 3, 4)
        actual_roles = {tuple(binary.role for binary in prepared.binaries) for prepared in cache.prepared.values()}
        assert actual_roles == {expected_roles}, (case, actual_roles, expected_roles)
        for index in (0, 1):
            graph = torch.cuda.CUDAGraph()
            dist.barrier()
            with torch.cuda.graph(graph):
                launch(index)
            graphs.append(graph)
        del graph

        launch(1)
        check(1, storage[:counts[1]], plan_ready, quota_banks)
        for index in (0, 1, 0):
            graphs[index].replay()
            check(index, storage[:counts[index]], plan_ready, quota_banks)
        assert len(cache.dispatch_metas) == 1 and len(cache.prepared) == prepared_count
        assert sum(len(ctx.graphs[cache]) for ctx in cache.contexts) == prepared_count
        contexts = tuple(cache.contexts)
        graphs.clear()
        eco.release_cached_launches()
        assert not (cache.prepared or cache.dispatch_metas or cache.contexts)
        assert all(cache not in ctx.graphs for ctx in contexts)
    finally:
        graphs.clear()
        eco.destroy()
        plain.destroy()
    if rank == 0:
        planner = 'fused' if fused else 'standalone'
        print(f'ok ECO rank token switch with {planner} planner, SF staging and independent CUDA graphs', flush=True)


def _check_gpu(make_cases: Callable[[int], tuple[_Case, ...]], *, check_rank_token_switch: bool = False) -> None:
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise RuntimeError('ECO GPU tests require SM100 or SM103')
    dist.init_process_group('nccl', device_id=device)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    try:
        if ranks not in (4, 8):
            raise ValueError(f'ECO CUDA regression requires 4 or 8 ranks, got {ranks}')
        for case in make_cases(ranks):
            if case.logical % ranks or case.physical % ranks:
                raise ValueError(f'ECO fixture E={case.logical}, P={case.physical} must shard evenly across {ranks} ranks')
            _check_gpu_case(case, device, rank, ranks)
        if check_rank_token_switch:
            with patch.dict(os.environ, {'GC_MOE_PULL_META': '2', 'GC_MOE_PULL_PIPE': '1'}):
                _check_rank_token_switch(_Case(128, logical=64, physical=96), device, rank, ranks, fused=True)
                _check_rank_token_switch(_Case(128, hidden=1024, intermediate=512, logical=256, physical=1016),
                                         device, rank, ranks, fused=False)
    finally:
        dist.destroy_process_group()


def _routed_cases(ranks: int) -> tuple[_Case, ...]:
    # Both rank counts divide the global LEAN limit of 255 BM16 blocks.
    lean_tokens = 255 * 16 // ranks
    return (
        _Case(1, topk=3),
        _Case(4, placements=5),
        _Case(8, eplb=True),
        _Case(9),
        _Case(64, logical=64, physical=96),
        _Case(2048, logical=64, physical=72, hot=1203),
        _Case(2048, logical=64, physical=96, hot=1203),
        # Exercise the compile-time LEAN selection and both runtime outcomes.
        _Case(lean_tokens, topk=1, hidden=4096, hot=lean_tokens, block_m=16,
              uniform_placement=True, expect_lean=True),
        _Case(lean_tokens + 1, topk=1, hidden=4096, hot=lean_tokens, block_m=16,
              uniform_placement=True, expect_lean=True),
        _Case(lean_tokens + 1, topk=1, hidden=4096, hot=lean_tokens + 1, block_m=16,
              uniform_placement=True, expect_lean=False),
        _Case(2048, topk=1, hidden=4096, hot=2048, block_m=16, uniform_placement=True),
        _Case(4, hidden=1024, intermediate=512, logical=256, physical=1016),
        _Case((0,) * ranks),
        _Case((0, 7, 1, 4) * (ranks // 4)),
        _Case((0, 33) * (ranks // 2), logical=64, physical=96, block_m=0),
        _Case((0,) * (ranks - 1) + (65,)),
        _Case(129, topk=1, logical=64, physical=96, hot=129, check_balance=True),
        _Case(33, topk=8, hidden=6144, intermediate=2048, logical=256, physical=288, block_m=0),
        _Case(33, topk=6, hidden=5120, intermediate=2304, logical=384, physical=416, block_m=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true', help='run the four- or eight-rank CUDA regression')
    args = parser.parse_args()
    run_gpu = args.gpu or 'LOCAL_RANK' in os.environ
    if not run_gpu or int(os.environ.get('RANK', '0')) == 0:
        _check_cpu()
    if run_gpu:
        _check_gpu(_routed_cases, check_rank_token_switch=True)


if __name__ == '__main__':
    main()
