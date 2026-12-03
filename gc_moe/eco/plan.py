"""CuTeDSL quota planner and standalone JIT entry point for online ECO.

The independent plan role and fused Role 1 use the same device planner.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from ..layout.gc_moe_eco import ECO_COUNT_MASK, ECO_COUNT_TAG_SHIFT, eco_count_row_words
from ..ptx.ld_st import (
    atom_shared_add_u32,
    atom_shared_min_u32,
    atom_shared_or_u32,
    bar_warp_sync,
    ld_acquire_gpu_u64,
    ld_acquire_sys_u64,
    ld_global_cg_u32x4,
    ld_global_u32,
    ld_global_u32x4,
    ld_global_u64,
    ld_shared_u16,
    ld_volatile_shared_s32,
    ld_volatile_u32,
    ld_volatile_u32x4,
    ld_volatile_u64,
    match_any_sync_mask_u32,
    nanosleep_u32,
    st_global_u32,
    st_release_gpu_u32,
    st_shared_u16,
    st_volatile_shared_s32,
)
from ..ptx.utils import fence_gpu, ffsll_minus1, popcll_u64, sync_aligned, warp_first_set_bit
from ..runtime.jit import CompilerIdentity, assemble_ptx, compile_kernel
from .meta import validate_eco_geometry


ECO_PLAN_ROLE = 4
ECO_UNIT_THREADS = 576
LEAN_MAX_BLOCKS = 255

# Rank-time weights (block wb, active slot wa; token weight = 1) per gc-moe block M
ECO_TIME_WEIGHTS = {16: (249, 140), 32: (272, 117), 64: (260, 111), 96: (384, 82), 128: (293, 52)}


def eco_unit_config(num_ranks: int, block_m: int) -> tuple:
    """Return `(block_m, wb, wa)` cost weights for the ECO planner."""
    wb, wa = ECO_TIME_WEIGHTS[min(ECO_TIME_WEIGHTS, key=lambda b: (abs(b - block_m), b))]
    if num_ranks > 32:
        wb, wa = 10, 12
    return (block_m, wb, wa)


def eco_plan_config(num_physical: int, num_ranks: int, num_logical: int,
                    num_tokens: int, unit: tuple, *,
                    dispatch_sms: int,
                    off_epoch: int, off_reps_ready: int, off_plan_ready: int,
                    off_quota: int, off_quota_start: int, off_routed_pool_blocks: int,
                    off_recv_count_sum: int, off_eco_counts: int,
                    fused: bool = False,
                    local_rep: bool = False) -> EcoPlanConfig:
    """Build the planner configuration from the workspace offsets and live token count."""
    bm, wb, wa = unit[:3]
    return EcoPlanConfig(
        num_physical=num_physical, num_ranks=num_ranks, num_logical=num_logical,
        num_tokens=num_tokens, off_epoch=off_epoch, off_reps_ready=off_reps_ready,
        off_plan_ready=off_plan_ready, off_quota=off_quota,
        off_quota_start=off_quota_start,
        off_routed_pool_blocks=off_routed_pool_blocks,
        off_recv_count_sum=off_recv_count_sum, off_eco_counts=off_eco_counts,
        dispatch_sms=dispatch_sms,
        block_m=bm, wb=wb, wa=wa, fused=fused,
        local_rep=local_rep)


def eco_plan_cache_key(config: EcoPlanConfig) -> tuple:
    """Binary-cache key covering the planner source (via compiler identity) and configuration."""
    return config.cache_key()


@lru_cache(maxsize=64)
def _compile_eco_plan_cached(config: EcoPlanConfig, identity: CompilerIdentity,
                             target: str) -> bytes:
    kernel = EcoPlanKernel(config)
    # Pointer-only ABI placeholders: shapes/strides never reach the kernel body.
    meta_view = make_fake_compact_tensor(Int32, (1,))
    buffer_view = make_fake_compact_tensor(Int32, (1,))
    peers_view = make_fake_compact_tensor(Int64, (1,))
    rank_view = Uint32(0)
    return compile_kernel(
        kernel,
        (meta_view, buffer_view, peers_view, rank_view),
        identity,
        lambda ptx, dump_dir: assemble_ptx(
            ptx, dump_dir, 'eco_plan', target=target,
            ptxas_options=identity.ptxas_options))


def compile_eco_plan(config: EcoPlanConfig, identity: CompilerIdentity,
                     target: str) -> bytes:
    """Compile one planner configuration to a cubin through cute.compile -> ptxas."""
    return _compile_eco_plan_cached(config, identity, target)


@dsl_user_op
def fast_udiv_u32(numerator: Uint32, divisor: Uint32, *, loc=None, ip=None) -> Uint32:
    """Reference `__float2uint_rz((float(n) + 0.5f) * __frcp_rn(float(d)))`."""
    value = llvm.inline_asm(
        T.i32(), [numerator.ir_value(loc=loc, ip=ip),
                  divisor.ir_value(loc=loc, ip=ip)],
        '{ .reg .f32 nf, df, rf; '
        'cvt.rn.f32.u32 nf, $1; '
        'cvt.rn.f32.u32 df, $2; '
        'rcp.rn.f32 rf, df; '
        'add.rn.f32 nf, nf, 0f3F000000; '
        'mul.rn.f32 nf, nf, rf; '
        'cvt.rzi.u32.f32 $0, nf; }',
        '=r,r,r', has_side_effects=False, asm_dialect=llvm.AsmDialect.AD_ATT)
    return Uint32(value)


def _align(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple

def _smem_offsets(num_physical: int, num_ranks: int, num_logical: int) -> dict[str, int]:
    """Byte offsets of the former C++ `EcoPlanSmem` fields (same declaration order/alignas)."""
    (p, r, e) = (num_physical, num_ranks, num_logical)
    g = p - e
    r_lane = r if r >= 32 else 32
    em_w = (p // r + 31) // 32
    em_len = 32 if r * em_w < 32 else r * em_w
    wide = p if 2 * g < p else 2 * g
    offsets: dict[str, int] = {}
    cursor = 0

    def place(name: str, size: int, alignment: int) -> None:
        nonlocal cursor
        cursor = _align(cursor, alignment)
        offsets[name] = cursor
        cursor += size
    place('peers_buf', 64 * 8, 16)
    place('counts', e * 4, 16)
    for name in ('phy', 'clen', 'cst', 'cslot'):
        place(name, p * 4, 16)
    place('ecnt', e * 4, 16)
    place('eoff', e * 4, 16)
    place('ogids', wide * 8, 16)
    place('plist', 2048 * 4, 16)
    for name in ('q', 'y', 'pf', 'rm'):
        place(name, p * 4, 16)
    place('T0', r_lane * 4, 4)
    place('T', r_lane * 4, 4)
    place('Bk', r_lane * 4, 4)
    for name in ('dk2', 'de1', 'dr2', 'ds1b'):
        place(name, r_lane * 4, 4)
    for name in ('s_ns', 's_nb', 's_warm', 's_prev'):
        place(name, 4, 4)
    place('cnt', p * 4, 4)
    place('din2', r_lane * 4, 4)
    place('dip', r * 4, 4)
    place('emask', em_len * 4, 4)
    place('ckey', p * 8, 16)
    place('csh', p * 4, 4)
    place('oadd', wide * 4, 4)
    offsets['size'] = _align(cursor, 16)
    offsets['em_len'] = em_len
    return offsets


@cute.jit
def _ldu32(ptr: cute.Pointer, idx) -> Uint32:
    """Shared/global load normalized to Uint32 (cute pointer loads come back signless)."""
    return Uint32(ptr[idx])


@cute.jit
def _ldi32(ptr: cute.Pointer, idx) -> Int32:
    return Int32(ptr[idx])


@cute.jit
def _ldu64(ptr: cute.Pointer, idx) -> Uint64:
    return Uint64(ptr[idx])


@dataclass(frozen=True)
class EcoPlanConfig:
    """Constexpr configuration of one planner binary (former compile-time defines)."""
    num_physical: int
    num_ranks: int
    num_logical: int
    num_tokens: int
    off_epoch: int
    off_reps_ready: int
    off_plan_ready: int
    off_quota: int
    off_quota_start: int
    off_routed_pool_blocks: int
    off_recv_count_sum: int
    off_eco_counts: int
    dispatch_sms: int
    block_m: int
    wb: int
    wa: int
    fused: bool = False
    local_rep: bool = False

    def __post_init__(self) -> None:
        (p, r, e) = (self.num_physical, self.num_ranks, self.num_logical)
        validate_eco_geometry(e, p, r)
        smem = _smem_offsets(p, r, e)
        set_ = object.__setattr__
        set_(self, 'ps', p)
        set_(self, 'rs', r)
        set_(self, 'es', e)
        set_(self, 's', p // r)
        set_(self, 'plan_warps', 16)
        set_(self, 'plan_threads', 512)
        set_(self, 'index_warps', 0 if self.local_rep else 2)
        set_(self, 'first_index_warp', 16)
        set_(self, 'helpers', 480)
        set_(self, 'threads', 512 if self.local_rep else 576)
        set_(self, 'max_g', p - e)
        set_(self, 'max_pairs', 2048)
        set_(self, 'max_u', 2 * p)
        set_(self, 'r_lane', r if r >= 32 else 32)
        set_(self, 'em_w', (p // r + 31) // 32)
        set_(self, 'em_len', smem['em_len'])
        set_(self, 'hyd_refine', 8)
        set_(self, 'hyd_aug', 64)
        set_(self, 'hyd_depth', 8)
        set_(self, 'hyd_cf', 8)
        set_(self, 'hyd_graph_bfs', r <= 32 and 2048 >= 2 * p + r * r)
        set_(self, 'lean_capable', r <= 64)
        set_(self, 'lean_words', 128 if r <= 32 else 224)
        set_(self, 'check_lean_counts', self.num_tokens * r > LEAN_MAX_BLOCKS * self.block_m)
        set_(self, 'split', 1)
        set_(self, 'ord', 1)
        set_(self, 'pour', 4)
        set_(self, 'tail_shed', 1)
        set_(self, 'qbank', 2 * p <= 2048)
        set_(self, 'qb', p if 2 * p <= 2048 else 0)
        set_(self, 'off_copies', 16)
        set_(self, 'off_phy2log', 16 + e * 16)
        set_(self, 'off_num_fixed', 16 + e * 16 + p)
        set_(self, 'cnt_row_words', eco_count_row_words(e))
        set_(self, 'smem', smem)
        set_(self, 'smem_bytes', smem['size'])
        assert self.threads == self.plan_threads + 32 * self.index_warps
        assert self.max_u <= 2 * p and self.max_pairs >= self.max_u + 2 * r
        assert self.em_len >= 30
        if self.fused and self.smem_bytes > 68 * 1024:
            raise ValueError('ECO placement requires more than 68 KiB of fused planner scratch')

    def cache_key(self) -> tuple:
        return tuple((getattr(self, item.name) for item in fields(self)))


class EcoPlanKernel:
    """Keep the planner configuration on the Python object so cute erases it at trace time."""

    def __init__(self, config: EcoPlanConfig):
        self.cfg = config

    @cute.jit
    def __call__(self, meta: cute.Tensor, buffer: cute.Tensor, peers: cute.Tensor, rank: Uint32) -> None:
        self.kernel(meta, buffer, peers, rank).launch(
            grid=(1, 1, 1), block=(self.cfg.threads, 1, 1),
            max_number_threads=(self.cfg.threads, 1, 1), min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, meta: cute.Tensor, buffer: cute.Tensor, peers: cute.Tensor, rank: Uint32) -> None:
        plan_smem = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(plan_smem.allocate(self.cfg.smem_bytes, 16), dtype=Uint8)
        self.eco_plan_body(slab, meta.iterator, buffer.iterator, peers.iterator, rank)

    @cute.jit
    def eco_plan_in_role1(self, sm_base: cute.Pointer, meta: cute.Pointer, buffer: cute.Pointer, rank: Uint32) -> None:
        """Fused entry: the role-1 CTA calls this body inline (former eco_plan_in_role1)."""
        cfg = self.cfg
        if Uint32(cute.arch.thread_idx()[0]) < Uint32(cfg.threads):
            self.eco_plan_body(sm_base, meta, buffer, sm_base, rank)

    @cute.jit
    def eco_plan_body(self, sm_base: cute.Pointer, meta: cute.Pointer, buffer: cute.Pointer, peers: cute.Pointer, rank: Uint32) -> None:
        cfg = self.cfg
        tid = Uint32(cute.arch.thread_idx()[0])
        lane = tid % Uint32(32)
        warp = tid // Uint32(32)
        signals = cute.recast_ptr(buffer, dtype=Uint32)
        peers_u64 = cute.recast_ptr(peers, dtype=Uint64)
        epoch = ld_volatile_u32(signals + cfg.off_epoch // 4)
        gen = epoch & Uint32(1)
        self._plan_cta(sm_base, meta, signals, peers_u64, rank, tid, lane, warp, epoch, gen)

    @cute.jit
    def _plan_cta(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer, peers: cute.Pointer, rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32, gen: Uint32) -> None:
        cfg = self.cfg
        s = cfg.s
        if cutlass.const_expr(not cfg.local_rep):
            if warp >= Uint32(cfg.first_index_warp):
                nf = ld_global_u32(meta + cfg.off_num_fixed + rank)
                iw = warp - Uint32(cfg.first_index_warp)
                nreps = Uint32(s) - nf
                nrep_slots = nreps if nreps > Uint32(4) else Uint32(4)
                ri = iw
                while ri < nrep_slots:
                    if ri >= nreps:
                        if lane == Uint32(0):
                            st_release_gpu_u32(signals + cfg.off_reps_ready // 4 + Uint32(1) + ri, epoch + Uint32(1))
                    else:
                        slot = nf + ri
                        expert = ld_global_u32(meta + cfg.off_phy2log + rank * Uint32(s) + slot)
                        gs = ld_global_u32(meta + cfg.off_copies + expert * Uint32(16)) & Uint32(65535)
                        crank = gs // Uint32(s)
                        cslot0 = gs % Uint32(s)
                        peer = _ldu64(peers, crank)
                        csum = cute.make_ptr(Uint64, peer + Uint64(cfg.off_recv_count_sum + (gen * Uint32(s) + cslot0) * Uint32(8)), cute.AddressSpace.gmem, assumed_align=8)
                        target_hi = Uint32(cfg.dispatch_sms * cfg.rs)
                        if lane == Uint32(0):
                            obs = ld_volatile_u64(csum)
                            backoff = Uint32(32)
                            while Uint32(obs >> Uint64(32)) != target_hi:
                                nanosleep_u32(backoff)
                                backoff = min(backoff * Uint32(2), Uint32(512))
                                obs = ld_volatile_u64(csum)
                            ld_acquire_sys_u64(csum)
                        bar_warp_sync()
                        if lane == Uint32(0):
                            st_release_gpu_u32(signals + cfg.off_reps_ready // 4 + Uint32(1) + ri, epoch + Uint32(1))
                    ri += Uint32(2)
                bar_warp_sync()
                sync_aligned(64, 3)
                if tid == Uint32(cfg.first_index_warp * 32):
                    fence_gpu()
                    st_release_gpu_u32(signals + cfg.off_reps_ready // 4, epoch + Uint32(1))
            else:
                self._plan_warps(sm_base, meta, signals, peers, rank, tid, lane, warp, epoch, gen)
        else:
            self._plan_warps(sm_base, meta, signals, peers, rank, tid, lane, warp, epoch, gen)

    @cute.jit
    def _load_general_tables(self, sm_base: cute.Pointer, unit: cute.Pointer, helper: Uint32) -> None:
        cfg = self.cfg
        smem = cfg.smem
        clen = cute.recast_ptr(sm_base + smem['clen'], dtype=Int32)
        cst = cute.recast_ptr(sm_base + smem['cst'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        slot_offset = 4 + 2 * cfg.max_g
        expert_offset = slot_offset + cfg.ps
        canonical_offset = expert_offset + cfg.es
        vector = helper
        while vector < Uint32(cfg.ps // 4):
            slot_words = ld_global_u32x4(unit + Uint32(slot_offset + 4 * vector))
            canonical = ld_global_u32x4(unit + Uint32(canonical_offset + 4 * vector))
            for k in cutlass.range_constexpr(4):
                clen[4 * vector + k] = Int32(slot_words[k] & Uint32(255))
                cst[4 * vector + k] = Int32(slot_words[k] >> Uint32(8))
                cslot[4 * vector + k] = Int32(canonical[k])
            vector += Uint32(cfg.helpers)
        vector = helper
        while vector < Uint32(cfg.es // 4):
            expert_words = ld_global_u32x4(unit + Uint32(expert_offset + 4 * vector))
            for k in cutlass.range_constexpr(4):
                ecnt[4 * vector + k] = Int32(expert_words[k] & Uint32(255))
                eoff[4 * vector + k] = Int32(expert_words[k] >> Uint32(8))
            vector += Uint32(cfg.helpers)

    @cute.jit
    def _plan_warps(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer, peers: cute.Pointer, rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32, gen: Uint32) -> None:
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        dip = cute.recast_ptr(sm_base + smem['dip'], dtype=Int32)
        s_ns = cute.recast_ptr(sm_base + smem['s_ns'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        if warp == Uint32(0) and tid == Uint32(0):
            s_ns[0] = Int32(0)
            s_nb[0] = Int32(0)
            s_warm[0] = Int32(0)
            s_prev[0] = Int32(0)
        if warp >= Uint32(1):
            helper = tid - Uint32(32)
            zero_e = helper
            while zero_e < Uint32(e):
                counts[zero_e] = Uint32(0)
                zero_e += Uint32(cfg.helpers)
            bar_warp_sync()
            sync_aligned(480, 2)
            us = meta + ld_global_u32(meta + 15)
            lh = ld_global_u32(us + 3)
            lean_pub = Uint32(1) if lh != Uint32(0) else Uint32(0)
            if helper == Uint32(0):
                plist[cfg.lean_words] = lh >> Uint32(16)
                dip[0] = Int32(lean_pub)
            if lh != Uint32(0) and helper < Uint32(cfg.lean_words):
                plist[helper] = ld_global_u32(us + (lh & Uint32(65535)) + helper)
            if lean_pub != Uint32(0) and helper < Uint32(r):
                din2[helper] = Int32(ld_global_u32(meta + cfg.off_num_fixed + helper))
            if lean_pub == Uint32(0):
                self._load_general_tables(sm_base, us, helper)
            if cutlass.const_expr(p <= cfg.helpers):
                if helper < Uint32(p):
                    phy[helper] = Int32(ld_global_u32(meta + cfg.off_phy2log + helper))
            else:
                pv = helper
                while pv < Uint32(p // 4):
                    (pw0, pw1, pw2, pw3) = ld_global_u32x4(meta + cfg.off_phy2log + Uint32(4 * pv))
                    phy[4 * pv] = Int32(pw0)
                    phy[4 * pv + 1] = Int32(pw1)
                    phy[4 * pv + 2] = Int32(pw2)
                    phy[4 * pv + 3] = Int32(pw3)
                    pv += Uint32(cfg.helpers)
            tag = epoch // Uint32(2) % Uint32(3) + Uint32(1)
            taghi = tag << Uint32(ECO_COUNT_TAG_SHIFT)
            table = signals + cfg.off_eco_counts // 4 + gen * Uint32(r * cfg.cnt_row_words)
            k_vectors = cfg.cnt_row_words // 4
            k_split = cfg.helpers // k_vectors if cfg.helpers // k_vectors > 0 else 1
            k_max_src = (r + k_split - 1) // k_split
            item = helper
            while item < Uint32(k_vectors * k_split):
                cv = item % Uint32(k_vectors)
                part = item // Uint32(k_vectors)
                sums = [Uint32(0)] * 4
                for b in cutlass.range_constexpr(k_max_src):
                    src_b = part + Uint32(b * k_split)
                    valid = src_b < Uint32(r)
                    src_c = min(src_b, Uint32(r - 1))
                    addr = table + (src_c * Uint32(k_vectors) + cv) * Uint32(4)
                    (l0, l1, l2, l3) = ld_global_cg_u32x4(addr)
                    w0 = l0 if valid else taghi
                    w1 = l1 if valid else taghi
                    w2 = l2 if valid else taghi
                    w3 = l3 if valid else taghi
                    stale = (w0 ^ taghi | w1 ^ taghi | w2 ^ taghi | w3 ^ taghi) & Uint32(3 << ECO_COUNT_TAG_SHIFT) != Uint32(0)
                    while stale:
                        nanosleep_u32(Uint32(192))
                        (w0, w1, w2, w3) = ld_volatile_u32x4(addr)
                        stale = (w0 ^ taghi | w1 ^ taghi | w2 ^ taghi | w3 ^ taghi) & Uint32(3 << ECO_COUNT_TAG_SHIFT) != Uint32(0)
                    words = (w0, w1, w2, w3)
                    for k in cutlass.range_constexpr(4):
                        sums[k] += words[k] & Uint32(ECO_COUNT_MASK)
                for k in cutlass.range_constexpr(4):
                    if cv * Uint32(4) + Uint32(k) < Uint32(e):
                        atom_shared_add_u32(counts + cv * Uint32(4) + Uint32(k), sums[k])
                item += Uint32(cfg.helpers)
        bar_warp_sync()
        sync_aligned(512, 1)
        lean_experts = _ldu32(plist, cfg.lean_words)
        lean = lean_experts != Uint32(0)
        if cutlass.const_expr(cfg.check_lean_counts):
            if lean:
                if warp == Uint32(0):
                    exceeds_limit = False
                    if lane < lean_experts:
                        expert = _ldu32(plist, lane)
                        exceeds_limit = _ldu32(counts, expert) > Uint32(LEAN_MAX_BLOCKS * cfg.block_m)
                    # Waterfill and repair can move all of an expert's blocks
                    # to one copy. Every intermediate Bk field must still fit.
                    use_lean = cute.arch.vote_ballot_sync(exceeds_limit) == Uint32(0)
                    if lane == Uint32(0):
                        st_volatile_shared_s32(dip, Int32(use_lean))
                sync_aligned(512, 1)
                lean = ld_volatile_shared_s32(dip) != Int32(0)
                if not lean:
                    if warp >= Uint32(1):
                        unit = meta + ld_global_u32(meta + 15)
                        self._load_general_tables(sm_base, unit, tid - Uint32(32))
                    sync_aligned(512, 1)
        lpub = Uint32(lean)
        if cutlass.const_expr(r <= 32):
            if lean:
                self._lean_init(sm_base, signals, rank, tid, lane, warp, epoch, lpub)
                bar_warp_sync()
                sync_aligned(512, 1)
                self._lean_solve(sm_base, signals, rank, lane, warp, epoch, lpub)
                self._lean_materialize(sm_base, signals, lane, warp, epoch, lpub)
            else:
                self._general_or_even(sm_base, meta, signals, rank, tid, lane, warp, epoch)
        elif lpub != Uint32(0):
            self._lean_ep64(sm_base, signals, rank, lane, warp, epoch)
        else:
            self._general_or_even(sm_base, meta, signals, rank, tid, lane, warp, epoch)
        self._publish(sm_base, meta, signals, rank, tid, lane, warp, epoch, lpub)

    @cute.jit
    def _general_or_even(self, sm_base: cute.Pointer, meta: cute.Pointer,
                         signals: cute.Pointer, rank: Uint32, tid: Uint32,
                         lane: Uint32, warp: Uint32, epoch: Uint32) -> None:
        cfg = self.cfg
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        fallback = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        if warp == Uint32(0):
            units = Uint32(0)
            too_large = False
            expert = lane
            while expert < Uint32(cfg.es):
                if _ldi32(ecnt, expert) > Int32(1):
                    count = _ldu32(counts, expert)
                    blocks = (count + Uint32(cfg.block_m - 1)) // Uint32(cfg.block_m)
                    units += blocks
                    # The general planner's keys have 13 count bits and its
                    # work units use a six-bit block count per expert.
                    too_large = too_large or count >= Uint32(8192) or blocks >= Uint32(64)
                expert += Uint32(32)
            max_units = cute.arch.warp_redux_sync(units, 'add')
            any_large = cute.arch.vote_ballot_sync(too_large) != Uint32(0)
            if lane == Uint32(0):
                st_volatile_shared_s32(fallback, Int32(any_large or max_units > Uint32(cfg.max_u)))
        sync_aligned(512, 1)
        if ld_volatile_shared_s32(fallback) != Int32(0):
            # Split the full count across active copies in canonical order.
            # The packed waterfill workspace cannot represent this histogram.
            phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
            clen = cute.recast_ptr(sm_base + smem['clen'], dtype=Int32)
            cst = cute.recast_ptr(sm_base + smem['cst'], dtype=Int32)
            cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
            quotas = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
            slot = tid
            while slot < Uint32(cfg.ps):
                copies = Uint32(_ldi32(clen, slot))
                quota = Uint32(0)
                if copies != Uint32(0):
                    start = Uint32(_ldi32(cst, slot))
                    ordinal = Uint32(0)
                    while ordinal + Uint32(1) < copies and _ldu32(cslot, start + ordinal) < slot:
                        ordinal += Uint32(1)
                    count = _ldu32(counts, _ldi32(phy, slot))
                    quota = count // copies + Uint32(ordinal < count % copies)
                quotas[slot] = Int32(quota)
                slot += Uint32(cfg.plan_threads)
            sync_aligned(512, 1)
        else:
            self._general_path(sm_base, meta, signals, rank, tid, lane, warp, epoch)

    @cute.jit
    def _lean_init(self, sm_base: cute.Pointer, signals: cute.Pointer, rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32, use_lpub: Uint32) -> None:
        cfg = self.cfg
        (p, r, s) = (cfg.ps, cfg.rs, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        clen = cute.recast_ptr(sm_base + smem['clen'], dtype=Int32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        k_qb = cfg.qb
        oq0 = signals + cfg.off_quota // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        os0 = signals + cfg.off_quota_start // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        if use_lpub != Uint32(0):
            if cutlass.const_expr(r <= 16):
                if warp < Uint32(r):
                    hb = Int32(0)
                    ha = Int32(0)
                    ht = Int32(0)
                    hloc = lane
                    while hloc < Uint32(s):
                        gs = warp * Uint32(s) + hloc
                        is_fx = Int32(hloc) < _ldi32(din2, warp)
                        qs0 = Int32(0)
                        if is_fx:
                            qs0 = Int32(_ldu32(counts, _ldi32(phy, gs)))
                        q[gs] = qs0
                        oq0[gs] = Uint32(qs0)
                        os0[gs] = Uint32(0)
                        hb += (qs0 + Int32(bm - 1)) // Int32(bm) if qs0 > Int32(0) else Int32(0)
                        ha += Int32(1) if qs0 > Int32(0) else Int32(0)
                        ht += qs0
                        hloc += Uint32(32)
                    hb = Int32(cute.arch.warp_redux_sync(hb, 'add'))
                    ha = Int32(cute.arch.warp_redux_sync(ha, 'add'))
                    ht = Int32(cute.arch.warp_redux_sync(ht, 'add'))
                    if lane == Uint32(0):
                        T0[warp] = hb
                        T[warp] = ha
                        dk2[warp] = ht
            else:
                hr = warp << Uint32(1) | lane >> Uint32(4)
                local_lane = lane & Uint32(15)
                hb = Int32(0)
                ha = Int32(0)
                ht = Int32(0)
                if hr < Uint32(r):
                    hloc = local_lane
                    while hloc < Uint32(s):
                        gs = hr * Uint32(s) + hloc
                        is_fixed = Int32(hloc) < _ldi32(din2, hr)
                        quota = Int32(_ldu32(counts, _ldi32(phy, gs))) if is_fixed else Int32(0)
                        q[gs] = quota
                        oq0[gs] = Uint32(quota)
                        os0[gs] = Uint32(0)
                        hb += (quota + Int32(bm - 1)) // Int32(bm) if quota > Int32(0) else Int32(0)
                        ha += Int32(1) if quota > Int32(0) else Int32(0)
                        ht += quota
                        hloc += Uint32(16)
                for off in (8, 4, 2, 1):
                    hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
                    ha += Int32(cute.arch.shuffle_sync_bfly(ha, offset=off, mask=-1, mask_and_clamp=31))
                    ht += Int32(cute.arch.shuffle_sync_bfly(ht, offset=off, mask=-1, mask_and_clamp=31))
                if hr < Uint32(r) and local_lane == Uint32(0):
                    T0[hr] = hb
                    T[hr] = ha
                    dk2[hr] = ht
        else:
            si = tid
            while si < Uint32(p):
                q[si] = Int32(_ldu32(counts, _ldi32(phy, si))) if _ldi32(clen, si) == Int32(1) else Int32(0)
                si += Uint32(cfg.plan_threads)
            bar_warp_sync()
            sync_aligned(512, 1)
            if cutlass.const_expr(r <= 16):
                if warp < Uint32(r):
                    hb = Int32(0)
                    ha = Int32(0)
                    ht = Int32(0)
                    hloc = lane
                    while hloc < Uint32(s):
                        qs0 = _ldi32(q, warp * Uint32(s) + hloc)
                        hb += (qs0 + Int32(bm - 1)) // Int32(bm) if qs0 > Int32(0) else Int32(0)
                        ha += Int32(1) if qs0 > Int32(0) else Int32(0)
                        ht += qs0
                        hloc += Uint32(32)
                    hb = Int32(cute.arch.warp_redux_sync(hb, 'add'))
                    ha = Int32(cute.arch.warp_redux_sync(ha, 'add'))
                    ht = Int32(cute.arch.warp_redux_sync(ht, 'add'))
                    if lane == Uint32(0):
                        T0[warp] = hb
                        T[warp] = ha
                        dk2[warp] = ht
            else:
                hr = warp << Uint32(1) | lane >> Uint32(4)
                local_lane = lane & Uint32(15)
                hb = Int32(0)
                ha = Int32(0)
                ht = Int32(0)
                if hr < Uint32(r):
                    hloc = local_lane
                    while hloc < Uint32(s):
                        quota = _ldi32(q, hr * Uint32(s) + hloc)
                        hb += (quota + Int32(bm - 1)) // Int32(bm) if quota > Int32(0) else Int32(0)
                        ha += Int32(1) if quota > Int32(0) else Int32(0)
                        ht += quota
                        hloc += Uint32(16)
                for off in (8, 4, 2, 1):
                    hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
                    ha += Int32(cute.arch.shuffle_sync_bfly(ha, offset=off, mask=-1, mask_and_clamp=31))
                    ht += Int32(cute.arch.shuffle_sync_bfly(ht, offset=off, mask=-1, mask_and_clamp=31))
                if hr < Uint32(r) and local_lane == Uint32(0):
                    T0[hr] = hb
                    T[hr] = ha
                    dk2[hr] = ht

    @cute.jit
    def _lean_solve(self, sm_base: cute.Pointer, signals: cute.Pointer, rank: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32, use_lpub: Uint32) -> None:
        cfg = self.cfg
        (p, r, s) = (cfg.ps, cfg.rs, cfg.s)
        (bm, wb, wa) = (cfg.block_m, cfg.wb, cfg.wa)
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        s_ns = cute.recast_ptr(sm_base + smem['s_ns'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_warm = cute.recast_ptr(sm_base + smem['s_warm'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        oadd = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        if warp == Uint32(0):
            Bk[lane] = Uint32(0)
            if lane >= Uint32(r):
                T0[lane] = Int32(0)
                T[lane] = Int32(0)
                dk2[lane] = Int32(0)
            f_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
            fm0 = Int32(cute.arch.warp_redux_sync(f_b, 'max'))
            fs0 = Int32(cute.arch.warp_redux_sync(f_b, 'add'))
            ne_l = Uint32(0)
            if lane < _ldu32(plist, 128):
                ne_l = _ldu32(counts, _ldu32(plist, lane))
            nb_l = Uint32(0)
            if ne_l > Uint32(0):
                nb_l = (ne_l + Uint32(bm - 1)) // Uint32(bm)
            rs0 = Int32(cute.arch.warp_redux_sync(Int32(nb_l), 'add'))
            if lane == Uint32(0):
                s_ns[0] = fm0
                s_nb[0] = max(fm0, (fs0 + rs0 + Int32(r - 1)) // Int32(r))
            be_l = Uint32(0)
            if nb_l > Uint32(0):
                be_l = fast_udiv_u32(ne_l, nb_l)
            csh[lane] = Int32(nb_l << Uint32(16) | be_l)
            oadd[lane] = Int32(ne_l) - Int32(be_l * nb_l)
        bar_warp_sync()
        sync_aligned(512, 1)
        for step in cutlass.range_constexpr(6):
            i = Int32(step * 6) + Int32(warp)
            if warp < Uint32(6) and i < Int32(_ldu32(plist, 128)):
                nb_be = _ldi32(csh, i)
                if nb_be != Int32(0):
                    tpk = _ldu32(plist, 64 + lane) if lane < Uint32(r) else Uint32(4294967295)
                    rem_d = Uint32(0)
                    for k in cutlass.range_constexpr(4):
                        tk = tpk >> Uint32(8 * k) & Uint32(255)
                        if tk < Uint32(32) and Int32(tk) > i:
                            rem_d += Uint32(1)
                    nb = nb_be >> Int32(16)
                    has = lane < Uint32(r) and _ldu32(plist, 32 + i) >> lane & Uint32(1) != Uint32(0)
                    snap_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
                    wi = Uint32(0)
                    if cutlass.const_expr(cfg.pour == 4):
                        lb_p4 = _ldi32(s_nb, 0)
                        rem_u = nb
                        while rem_u > Int32(0):
                            cb = snap_b + Int32(wi)
                            cand = Uint32(cb) << Uint32(11) | rem_d << Uint32(5) | lane if has else Uint32(4294967295)
                            win = Uint32(cute.arch.warp_redux_sync(cand, 'umin')) & Uint32(31)
                            cb_w = Int32(cute.arch.shuffle_sync(cb, win))
                            wi_w = Int32(cute.arch.shuffle_sync(Int32(wi), win))
                            take = Int32(2) if rem_u >= Int32(2) and wi_w == Int32(0) and (cb_w + Int32(2) <= lb_p4) else Int32(1)
                            if lane == win:
                                wi += Uint32(take)
                            rem_u -= take
                    else:
                        u = Int32(0)
                        while u < nb:
                            cand = Uint32(snap_b + Int32(wi)) << Uint32(11) | rem_d << Uint32(5) | lane if has else Uint32(4294967295)
                            if Uint32(cute.arch.warp_redux_sync(cand, 'umin')) & Uint32(31) == lane:
                                wi += Uint32(1)
                            u += Int32(1)
                    if wi > Uint32(0):
                        for k in cutlass.range_constexpr(4):
                            if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(i):
                                atom_shared_or_u32(Bk + lane, wi << Uint32(8 * k))
                        atom_shared_add_u32(cute.recast_ptr(T0 + lane, dtype=Uint32), wi)
                        atom_shared_add_u32(cute.recast_ptr(dk2 + lane, dtype=Uint32), wi * (Uint32(nb_be) & Uint32(65535)))
            bar_warp_sync()
            sync_aligned(512, 1)
        if warp == Uint32(0):
            k_r_mask_all = Uint32(4294967295) if r == 32 else Uint32((1 << r) - 1)
            my_b = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
            lb0 = max(_ldi32(s_ns, 0), (Int32(cute.arch.warp_redux_sync(my_b, 'add')) + Int32(r - 1)) // Int32(r))
            top0 = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
            need_hop = top0 > lb0
            if top0 == lb0 + Int32(1):
                wpk_c = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
                act_c = Int32(0)
                if lane < Uint32(r):
                    act_c = _ldi32(T, lane) + (Int32(1) if wpk_c & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_c >> Uint32(8) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_c >> Uint32(16) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_c >> Uint32(24) != Uint32(0) else Int32(0))
                est = Int32(wb) * my_b + Int32(wa) * act_c + _ldi32(dk2, lane) if lane < Uint32(r) else Int32(0)
                hi_est = Int32(cute.arch.warp_redux_sync(est if lane < Uint32(r) and my_b == top0 else Int32(0), 'max'))
                lo_est = Int32(cute.arch.warp_redux_sync(est if lane < Uint32(r) and my_b < top0 else Int32(0), 'max'))
                if hi_est <= lo_est:
                    need_hop = False
            if need_hop:
                if lane == Uint32(0):
                    s_nb[0] = lb0
                    s_warm[0] = Int32(5) if cfg.pour > 0 else Int32(3)
                bar_warp_sync()
                go = _ldi32(s_warm, 0) > Int32(0)
                while go:
                    if lane == Uint32(0):
                        s_warm[0] = _ldi32(s_warm, 0) - Int32(1)
                    top_b = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
                    go = top_b > _ldi32(s_nb, 0)
                    low = Uint32(0)
                    peak = Uint32(0)
                    my_adj = Uint32(0)
                    used = Uint32(0)
                    ne_cnt = Int32(0)
                    if go:
                        low = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and my_b <= top_b - Int32(2)))
                        go = low != Uint32(0)
                    if go:
                        peak = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and my_b == top_b))
                        my_adj = Uint32(0)
                        if lane < Uint32(r):
                            tpk0 = _ldu32(plist, 64 + lane)
                            wpk0 = _ldu32(Bk, lane)
                            for k in cutlass.range_constexpr(4):
                                tk = tpk0 >> Uint32(8 * k) & Uint32(255)
                                if wpk0 >> Uint32(8 * k) & Uint32(255) > Uint32(0) and tk < Uint32(32):
                                    my_adj |= _ldu32(plist, 32 + Int32(tk))
                        my_adj &= ~(Uint32(1) << lane)
                        used = Uint32(0)
                        ne_cnt = Int32(0)
                        pk_it = peak
                        go_a = pk_it != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt < Int32(24))
                        while go_a:
                            p_idx = warp_first_set_bit(pk_it)
                            pk_it &= pk_it - Uint32(1)
                            if used >> p_idx & Uint32(1) == Uint32(0):
                                cd = Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & low & ~used
                                if cd != Uint32(0):
                                    b_idx = warp_first_set_bit(cd)
                                    used |= Uint32(1) << p_idx | Uint32(1) << b_idx
                                    if lane == Uint32(0):
                                        T0[ne_cnt] = Int32(p_idx << Uint32(8) | b_idx)
                                    ne_cnt += Int32(1)
                            go_a = pk_it != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt < Int32(24))
                        can1 = Uint32(cute.arch.vote_ballot_sync(used >> lane & Uint32(1) == Uint32(0) and my_adj & low & ~used != Uint32(0)))
                        pk_it = peak & ~used
                        go_b = pk_it != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt + Int32(2) <= Int32(28))
                        while go_b:
                            p_idx = warp_first_set_bit(pk_it)
                            pk_it &= pk_it - Uint32(1)
                            if used >> p_idx & Uint32(1) == Uint32(0):
                                mc = Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & can1 & ~used
                                while mc != Uint32(0):
                                    m_idx = warp_first_set_bit(mc)
                                    mc &= mc - Uint32(1)
                                    bc = Uint32(cute.arch.shuffle_sync(my_adj, m_idx)) & low & ~used
                                    if bc != Uint32(0):
                                        b_idx = warp_first_set_bit(bc)
                                        used |= Uint32(1) << p_idx | Uint32(1) << m_idx | Uint32(1) << b_idx
                                        if lane == Uint32(0):
                                            T0[ne_cnt] = Int32(p_idx << Uint32(8) | m_idx)
                                            T0[ne_cnt + 1] = Int32(m_idx << Uint32(8) | b_idx)
                                        ne_cnt += Int32(2)
                                        mc = Uint32(0)
                            go_b = pk_it != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt + Int32(2) <= Int32(28))
                        if ne_cnt == Int32(0):
                            nl = k_r_mask_all & ~(peak | low)
                            can2 = Uint32(cute.arch.vote_ballot_sync(nl >> lane & Uint32(1) != Uint32(0) and my_adj & can1 != Uint32(0)))
                            pk_it = Uint32(cute.arch.vote_ballot_sync(peak >> lane & Uint32(1) != Uint32(0) and my_adj & can2 != Uint32(0)))
                            if pk_it != Uint32(0):
                                p_idx = warp_first_set_bit(pk_it)
                                m1 = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & can2)
                                m2 = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, m1)) & can1)
                                b_idx = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, m2)) & low)
                                if lane == Uint32(0):
                                    T0[0] = Int32(p_idx << Uint32(8) | m1)
                                    T0[1] = Int32(m1 << Uint32(8) | m2)
                                    T0[2] = Int32(m2 << Uint32(8) | b_idx)
                                ne_cnt = Int32(3)
                            elif cutlass.const_expr(cfg.pour > 0):
                                can3 = Uint32(cute.arch.vote_ballot_sync(nl >> lane & Uint32(1) != Uint32(0) and my_adj & can2 & ~can1 != Uint32(0)))
                                pk_it = Uint32(cute.arch.vote_ballot_sync(peak >> lane & Uint32(1) != Uint32(0) and my_adj & can3 != Uint32(0)))
                                if pk_it != Uint32(0):
                                    p_idx = warp_first_set_bit(pk_it)
                                    m0 = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, p_idx)) & can3)
                                    m1 = warp_first_set_bit(Uint32(cute.arch.shuffle_sync(my_adj, m0)) & can2 & ~can1)
                                    m2_m = Uint32(cute.arch.shuffle_sync(my_adj, m1)) & can1 & ~(Uint32(1) << m0)
                                    if m2_m != Uint32(0):
                                        m2 = warp_first_set_bit(m2_m)
                                        b_m = Uint32(cute.arch.shuffle_sync(my_adj, m2)) & low
                                        if b_m != Uint32(0):
                                            b_idx = warp_first_set_bit(b_m)
                                            if lane == Uint32(0):
                                                T0[0] = Int32(p_idx << Uint32(8) | m0)
                                                T0[1] = Int32(m0 << Uint32(8) | m1)
                                                T0[2] = Int32(m1 << Uint32(8) | m2)
                                                T0[3] = Int32(m2 << Uint32(8) | b_idx)
                                            ne_cnt = Int32(4)
                        bar_warp_sync()
                    if go:
                        go = ne_cnt != Int32(0)
                    if go:
                        tpk = _ldu32(plist, 64 + lane) if lane < Uint32(r) else Uint32(4294967295)
                        owpk = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
                        open_em0 = Uint32(0)
                        for k in cutlass.range_constexpr(4):
                            owk = owpk >> Uint32(8 * k) & Uint32(255)
                            tk = tpk >> Uint32(8 * k) & Uint32(255)
                            if owk > Uint32(0) and tk < Uint32(32):
                                open_em0 |= Uint32(1) << tk
                        wpk = owpk
                        ei = Int32(0)
                        while ei < ne_cnt:
                            ed = Uint32(_ldi32(T0, ei))
                            a_idx = ed >> Uint32(8)
                            b_idx = ed & Uint32(255)
                            b_open = Uint32(cute.arch.shuffle_sync(open_em0, b_idx))
                            best_sc = Uint32(4294967295)
                            for k in cutlass.range_constexpr(4):
                                owk = owpk >> Uint32(8 * k) & Uint32(255)
                                tk = tpk >> Uint32(8 * k) & Uint32(255)
                                if owk > Uint32(0) and tk < Uint32(32) and (_ldu32(plist, 32 + Int32(tk)) >> b_idx & Uint32(1) != Uint32(0)):
                                    sc = (Uint32(0) if owk == Uint32(1) else Uint32(1)) << Uint32(7) | (Uint32(0) if b_open >> tk & Uint32(1) != Uint32(0) else Uint32(1)) << Uint32(6) | tk
                                    if sc < best_sc:
                                        best_sc = sc
                            ti_s = Uint32(cute.arch.shuffle_sync(best_sc, a_idx))
                            if ti_s != Uint32(4294967295):
                                ti = Int32(ti_s & Uint32(63))
                                if lane == a_idx:
                                    for k in cutlass.range_constexpr(4):
                                        if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(ti):
                                            wpk -= Uint32(1) << Uint32(8 * k)
                                    my_b -= Int32(1)
                                if lane == b_idx:
                                    for k in cutlass.range_constexpr(4):
                                        if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(ti):
                                            wpk += Uint32(1) << Uint32(8 * k)
                                    my_b += Int32(1)
                            ei += Int32(1)
                        Bk[lane] = wpk
                        bar_warp_sync()
                    go = go and _ldi32(s_warm, 0) > Int32(0)
            if use_lpub != Uint32(0):
                my_blk_r = Int32(cute.arch.shuffle_sync(my_b, rank))
                if lane == Uint32(0):
                    st_global_u32(signals + cfg.off_routed_pool_blocks // 4, Uint32(my_blk_r))
            wpk_t = _ldu32(Bk, lane)
            act_t = _ldi32(T, lane) + (Int32(1) if wpk_t & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_t >> Uint32(8) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_t >> Uint32(16) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk_t >> Uint32(24) != Uint32(0) else Int32(0))
            T0[lane] = Int32(wb) * my_b + Int32(wa) * act_t + _ldi32(dk2, lane)
        bar_warp_sync()
        sync_aligned(512, 1)

    @cute.jit
    def _lean_materialize(self, sm_base: cute.Pointer, signals: cute.Pointer, lane: Uint32, warp: Uint32, epoch: Uint32, use_lpub: Uint32) -> None:
        cfg = self.cfg
        (p, r, s) = (cfg.ps, cfg.rs, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        k_qb = cfg.qb
        oq1 = signals + cfg.off_quota // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        os1 = signals + cfg.off_quota_start // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        lpub = use_lpub != Uint32(0)
        for step in cutlass.range_constexpr(2):
            i = Int32(step * 16) + Int32(warp)
            if i < Int32(_ldu32(plist, 128)):
                nb_be = _ldi32(csh, i)
                if nb_be != Int32(0):
                    tpk = _ldu32(plist, 64 + lane) if lane < Uint32(r) else Uint32(4294967295)
                    wpk = _ldu32(Bk, lane) if lane < Uint32(r) else Uint32(0)
                    wi = Int32(0)
                    k_loc = Int32(-1)
                    for k in cutlass.range_constexpr(4):
                        if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(i):
                            wi = Int32(wpk >> Uint32(8 * k) & Uint32(255))
                            k_loc = Int32(k)
                    r_max = Uint32(cute.arch.warp_redux_sync(_ldi32(T0, lane) << Int32(5) | Int32(lane) if wi > Int32(0) else Int32(0), 'max')) & Uint32(31)
                    ne_tot = Int32(_ldu32(counts, _ldu32(plist, i)))
                    rem_t = ne_tot - ((nb_be >> Int32(16)) - Int32(1)) * Int32(bm)
                    qv = ((wi - Int32(1)) * Int32(bm) + rem_t if lane == r_max else wi * Int32(bm)) if wi > Int32(0) else Int32(0)
                    pfx_q = qv
                    for d in (1, 2, 4, 8, 16):
                        up = Int32(cute.arch.shuffle_sync_up(pfx_q, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx_q += up
                    if lane < Uint32(r) and k_loc >= Int32(0):
                        gs = lane * Uint32(s) + Uint32(s - 4) + Uint32(k_loc)
                        if lpub:
                            oq1[gs] = Uint32(qv)
                            os1[gs] = Uint32(pfx_q - qv)
                        elif wi > Int32(0):
                            q[gs] = qv
        bar_warp_sync()
        sync_aligned(512, 1)

    @cute.jit
    def _lean_ep64(self, sm_base: cute.Pointer, signals: cute.Pointer, rank: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32) -> None:
        """EP64 (`32 < R <= 64`) 2-warp register lean fast path.

        `plist` staging: `[0..31]=lean_e`, `[32..95]=rmask64(lo,hi)`, `[96..159]=tail_pk[64]`,
        `[160..223]=rdeg[64]`, `[224]=K_rep`. Rank pairs sync through dedicated barriers 4..11
        (64 threads each), so one waterfill/repair/publication round spans two warps.
        """
        cfg = self.cfg
        (p, r, s) = (cfg.ps, cfg.rs, cfg.s)
        (bm, wb, wa) = (cfg.block_m, cfg.wb, cfg.wa)
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        plist = cute.recast_ptr(sm_base + smem['plist'], dtype=Uint32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        Bk = cute.recast_ptr(sm_base + smem['Bk'], dtype=Uint32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Uint32)
        dr2 = cute.recast_ptr(sm_base + smem['dr2'], dtype=Uint32)
        ds1b = cute.recast_ptr(sm_base + smem['ds1b'], dtype=Int32)
        ogids = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        s_ns = cute.recast_ptr(sm_base + smem['s_ns'], dtype=Int32)
        s_nb = cute.recast_ptr(sm_base + smem['s_nb'], dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        oadd = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        k_qb = cfg.qb
        oq0 = signals + cfg.off_quota // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        os0 = signals + cfg.off_quota_start // 4 + (epoch & Uint32(1)) * Uint32(k_qb)

        def pair_sync(pid: Uint32) -> None:
            bar_warp_sync()
            sync_aligned(64, 4 + pid)

        # Phase A: per-rank fixed loads over 8-lane rank groups (`hr = (warp << 2) | (lane >> 3)`).
        hr = warp << Uint32(2) | lane >> Uint32(3)
        hloc0 = lane & Uint32(7)
        hb = Int32(0)
        ha = Int32(0)
        ht = Int32(0)
        if hr < Uint32(r):
            hloc = hloc0
            while hloc < Uint32(s):
                gs = hr * Uint32(s) + hloc
                is_fx = Int32(hloc) < _ldi32(din2, hr)
                qs0 = Int32(0)
                if is_fx:
                    qs0 = Int32(_ldu32(counts, _ldi32(phy, gs)))
                q[gs] = qs0
                oq0[gs] = Uint32(qs0)
                os0[gs] = Uint32(0)
                hb += (qs0 + Int32(bm - 1)) // Int32(bm) if qs0 > Int32(0) else Int32(0)
                ha += Int32(1) if qs0 > Int32(0) else Int32(0)
                ht += qs0
                hloc += Uint32(8)
        for off in (4, 2, 1):
            hb += Int32(cute.arch.shuffle_sync_bfly(hb, offset=off, mask=-1, mask_and_clamp=31))
            ha += Int32(cute.arch.shuffle_sync_bfly(ha, offset=off, mask=-1, mask_and_clamp=31))
            ht += Int32(cute.arch.shuffle_sync_bfly(ht, offset=off, mask=-1, mask_and_clamp=31))
        if hr < Uint32(r) and hloc0 == Uint32(0):
            T0[hr] = hb
            T[hr] = ha
            dk2[hr] = ht
            Bk[hr] = Uint32(0)
        bar_warp_sync()
        sync_aligned(512, 1)
        if warp == Uint32(0):
            b0 = _ldi32(T0, lane) if lane < Uint32(r) else Int32(0)
            b1 = _ldi32(T0, lane + Uint32(32)) if lane + Uint32(32) < Uint32(r) else Int32(0)
            fm0 = max(Int32(cute.arch.warp_redux_sync(b0, 'max')), Int32(cute.arch.warp_redux_sync(b1, 'max')))
            fs0 = Int32(cute.arch.warp_redux_sync(b0 + b1, 'add'))
            ne_l = Uint32(0)
            if lane < _ldu32(plist, cfg.lean_words):
                ne_l = _ldu32(counts, _ldu32(plist, lane))
            nb_l = Uint32(0)
            if ne_l > Uint32(0):
                nb_l = (ne_l + Uint32(bm - 1)) // Uint32(bm)
            rs0 = Int32(cute.arch.warp_redux_sync(Int32(nb_l), 'add'))
            if lane == Uint32(0):
                s_ns[0] = fm0
                s_nb[0] = max(fm0, (fs0 + rs0 + Int32(r - 1)) // Int32(r))
            be_l = Uint32(0)
            if nb_l > Uint32(0):
                be_l = fast_udiv_u32(ne_l, nb_l)
            csh[lane] = Int32(nb_l << Uint32(16) | be_l)
            oadd[lane] = Int32(ne_l) - Int32(be_l * nb_l)
        bar_warp_sync()
        sync_aligned(512, 1)

        # Phase B: 8 x 2-warp parallel pair-pour waterfill over 64 ranks (<= 4 steps, barriers 4..11).
        epair = warp >> Uint32(1)
        half = warp & Uint32(1)
        r64 = half << Uint32(5) | lane
        k_rep_tot = Int32(_ldu32(plist, cfg.lean_words))
        for step in cutlass.range_constexpr(4):
            i = Int32(step * 8) + Int32(epair)
            if i < k_rep_tot:
                nb_be = _ldi32(csh, i)
                if nb_be != Int32(0):
                    tpk = _ldu32(plist, 96 + r64) if r64 < Uint32(r) else Uint32(4294967295)
                    rem_d = Uint32(0)
                    for k in cutlass.range_constexpr(4):
                        tk = tpk >> Uint32(8 * k) & Uint32(255)
                        if tk < Uint32(32) and Int32(tk) > i:
                            rem_d += Uint32(1)
                    rmask_h = _ldu32(plist, Uint32(32) + Uint32(Int32(2) * i) + half)
                    has = r64 < Uint32(r) and rmask_h >> lane & Uint32(1) != Uint32(0)
                    snap_b = _ldi32(T0, r64) if r64 < Uint32(r) else Int32(0)
                    lb_p4 = _ldi32(s_nb, 0)
                    wi = Uint32(0)
                    rem_u = nb_be >> Int32(16)
                    while rem_u > Int32(0):
                        cb = snap_b + Int32(wi)
                        cand = Uint32(cb) << Uint32(12) | rem_d << Uint32(6) | r64 if has else Uint32(4294967295)
                        cmin = Uint32(cute.arch.warp_redux_sync(cand, 'umin'))
                        if lane == Uint32(0):
                            de1[epair * Uint32(2) + half] = cmin
                        pair_sync(epair)
                        c0 = _ldu32(de1, epair * Uint32(2))
                        c1 = _ldu32(de1, epair * Uint32(2) + Uint32(1))
                        gmin = min(c0, c1)
                        win = gmin & Uint32(63)
                        cb_w = Int32(gmin >> Uint32(12))
                        if r64 == win:
                            dr2[epair] = wi
                        pair_sync(epair)
                        wi_w = Int32(_ldu32(dr2, epair))
                        take = Int32(2) if rem_u >= Int32(2) and wi_w == Int32(0) and cb_w + Int32(2) <= lb_p4 else Int32(1)
                        if r64 == win:
                            wi += Uint32(take)
                        rem_u -= take
                    if wi > Uint32(0):
                        for k in cutlass.range_constexpr(4):
                            if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(i):
                                atom_shared_or_u32(Bk + r64, wi << Uint32(8 * k))
                        atom_shared_add_u32(cute.recast_ptr(T0 + r64, dtype=Uint32), wi)
                        atom_shared_add_u32(cute.recast_ptr(dk2 + r64, dtype=Uint32), wi * (Uint32(nb_be) & Uint32(65535)))
            bar_warp_sync()
            sync_aligned(512, 1)

        # Phase C: 2-warp (64-rank) 1-hop direct peak-to-low repair + `routed_pool_blocks` + tail-shed cost.
        if warp < Uint32(2):
            my_b = _ldi32(T0, r64) if r64 < Uint32(r) else Int32(0)
            wpk = _ldu32(Bk, r64) if r64 < Uint32(r) else Uint32(0)
            tpk = _ldu32(plist, 96 + r64) if r64 < Uint32(r) else Uint32(4294967295)
            sum_h = Int32(cute.arch.warp_redux_sync(my_b, 'add'))
            if lane == Uint32(0):
                de1[warp] = Uint32(sum_h)
            pair_sync(Uint32(0))
            lb0 = max(_ldi32(s_ns, 0), (Int32(_ldu32(de1, 0)) + Int32(_ldu32(de1, 1)) + Int32(r - 1)) // Int32(r))
            low64 = Uint64(0)
            pk64 = Uint64(0)
            ne_cnt = Int32(0)
            r_it = Int32(0)
            r_go = True
            while r_it < Int32(4) and r_go:
                top_h = Int32(cute.arch.warp_redux_sync(my_b, 'max'))
                if lane == Uint32(0):
                    de1[warp] = Uint32(top_h)
                pair_sync(Uint32(0))
                top_b = max(Int32(_ldu32(de1, 0)), Int32(_ldu32(de1, 1)))
                r_go = top_b > lb0
                if r_go:
                    low_h = Uint32(cute.arch.vote_ballot_sync(r64 < Uint32(r) and my_b <= top_b - Int32(2)))
                    pk_h = Uint32(cute.arch.vote_ballot_sync(r64 < Uint32(r) and my_b == top_b))
                    if lane == Uint32(0):
                        de1[Uint32(2) + warp] = low_h
                        de1[Uint32(4) + warp] = pk_h
                    pair_sync(Uint32(0))
                    low64 = Uint64(_ldu32(de1, 3)) << Uint64(32) | Uint64(_ldu32(de1, 2))
                    pk64 = Uint64(_ldu32(de1, 5)) << Uint64(32) | Uint64(_ldu32(de1, 4))
                    r_go = low64 != Uint64(0)
                if r_go:
                    adj64 = Uint64(0)
                    if r64 < Uint32(r):
                        for k in cutlass.range_constexpr(4):
                            tk = tpk >> Uint32(8 * k) & Uint32(255)
                            if wpk >> Uint32(8 * k) & Uint32(255) > Uint32(0) and tk < Uint32(32):
                                adj64 |= Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk + Uint32(1))) << Uint64(32) | Uint64(_ldu32(plist, Uint32(32) + Uint32(2) * tk))
                        adj64 &= ~(Uint64(1) << Uint64(r64))
                    ogids[r64] = adj64
                    pair_sync(Uint32(0))
                    if warp == Uint32(0) and lane == Uint32(0):
                        used = Uint64(0)
                        pit = pk64
                        ne_cnt = Int32(0)
                        while pit != Uint64(0) and low64 & ~used != Uint64(0) and ne_cnt < Int32(24):
                            p_bit = ffsll_minus1(pit)
                            pit &= pit - Uint64(1)
                            cd = _ldu64(ogids, p_bit) & low64 & ~used
                            if cd != Uint64(0):
                                b_bit = ffsll_minus1(cd)
                                used |= Uint64(1) << Uint64(p_bit) | Uint64(1) << Uint64(b_bit)
                                dr2[ne_cnt] = p_bit << Uint32(8) | b_bit
                                ne_cnt += Int32(1)
                        s_prev[0] = ne_cnt
                    pair_sync(Uint32(0))
                    ne_cnt = _ldi32(s_prev, 0)
                    r_go = ne_cnt != Int32(0)
                if r_go:
                    e_i = Int32(0)
                    while e_i < ne_cnt:
                        ab = _ldu32(dr2, e_i)
                        a_idx = ab >> Uint32(8)
                        b_idx = ab & Uint32(255)
                        if r64 == a_idx:
                            best_sc = Uint32(4294967295)
                            for k in cutlass.range_constexpr(4):
                                tk = tpk >> Uint32(8 * k) & Uint32(255)
                                owk = wpk >> Uint32(8 * k) & Uint32(255)
                                if owk > Uint32(0) and tk < Uint32(32):
                                    bm_w = _ldu32(plist, Uint32(32) + Uint32(2) * tk + (b_idx >> Uint32(5)))
                                    if bm_w >> (b_idx & Uint32(31)) & Uint32(1) != Uint32(0):
                                        sc = (Uint32(0) if owk == Uint32(1) else Uint32(1)) << Uint32(6) | tk
                                        if sc < best_sc:
                                            best_sc = sc
                            de1[Uint32(6)] = best_sc
                            if best_sc != Uint32(4294967295):
                                ti = best_sc & Uint32(31)
                                for k in cutlass.range_constexpr(4):
                                    if tpk >> Uint32(8 * k) & Uint32(255) == ti:
                                        wpk -= Uint32(1) << Uint32(8 * k)
                                my_b -= Int32(1)
                        pair_sync(Uint32(0))
                        ti_s = _ldu32(de1, Uint32(6))
                        if ti_s != Uint32(4294967295) and r64 == b_idx:
                            ti = ti_s & Uint32(31)
                            for k in cutlass.range_constexpr(4):
                                if tpk >> Uint32(8 * k) & Uint32(255) == ti:
                                    wpk += Uint32(1) << Uint32(8 * k)
                            my_b += Int32(1)
                        pair_sync(Uint32(0))
                        e_i += Int32(1)
                r_it += Int32(1)
            if r64 < Uint32(r):
                Bk[r64] = wpk
                act_t = _ldi32(T, r64) + (Int32(1) if wpk & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk >> Uint32(8) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk >> Uint32(16) & Uint32(255) != Uint32(0) else Int32(0)) + (Int32(1) if wpk >> Uint32(24) != Uint32(0) else Int32(0))
                ds1b[r64] = Int32(wb) * my_b + Int32(wa) * act_t + _ldi32(dk2, r64)
                if r64 == rank:
                    st_global_u32(signals + cfg.off_routed_pool_blocks // 4, Uint32(my_b))
        bar_warp_sync()
        sync_aligned(512, 1)

        # Phase D: direct 2-warp register publication of `eco_quota` & `eco_quota_start` with single-tail shed.
        for step in cutlass.range_constexpr(4):
            i = Int32(step * 8) + Int32(epair)
            if i < k_rep_tot:
                nb_be = _ldi32(csh, i)
                if nb_be != Int32(0):
                    tpk = _ldu32(plist, 96 + r64) if r64 < Uint32(r) else Uint32(4294967295)
                    wpk = _ldu32(Bk, r64) if r64 < Uint32(r) else Uint32(0)
                    wi = Int32(0)
                    k_loc = Int32(-1)
                    for k in cutlass.range_constexpr(4):
                        if tpk >> Uint32(8 * k) & Uint32(255) == Uint32(i):
                            wi = Int32(wpk >> Uint32(8 * k) & Uint32(255))
                            k_loc = Int32(k)
                    my_rk = Uint32(_ldu32(cute.recast_ptr(ds1b, dtype=Uint32), r64)) << Uint32(6) | r64 if wi > Int32(0) else Uint32(0)
                    rmax_h = Uint32(cute.arch.warp_redux_sync(my_rk, 'max'))
                    if lane == Uint32(0):
                        de1[epair * Uint32(2) + half] = rmax_h
                    pair_sync(epair)
                    r_max = max(_ldu32(de1, epair * Uint32(2)), _ldu32(de1, epair * Uint32(2) + Uint32(1))) & Uint32(63)
                    ne_tot = Int32(_ldu32(counts, _ldu32(plist, i)))
                    rem_t = ne_tot - ((nb_be >> Int32(16)) - Int32(1)) * Int32(bm)
                    qv = ((wi - Int32(1)) * Int32(bm) + rem_t if r64 == r_max else wi * Int32(bm)) if wi > Int32(0) else Int32(0)
                    pfx_q = qv
                    for d in (1, 2, 4, 8, 16):
                        up = Int32(cute.arch.shuffle_sync_up(pfx_q, offset=d, mask=-1, mask_and_clamp=0))
                        if lane >= Uint32(d):
                            pfx_q += up
                    if half == Uint32(0) and lane == Uint32(31):
                        dr2[epair] = Uint32(pfx_q)
                    pair_sync(epair)
                    base_hi = Int32(_ldu32(dr2, epair)) if half == Uint32(1) else Int32(0)
                    if r64 < Uint32(r) and k_loc >= Int32(0):
                        gs = r64 * Uint32(s) + Uint32(s - 4) + Uint32(k_loc)
                        oq0[gs] = Uint32(qv)
                        os0[gs] = Uint32(base_hi + pfx_q - qv)
        bar_warp_sync()
        sync_aligned(512, 1)

    @cute.jit
    def _general_path(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer, rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32) -> None:
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        clen = cute.recast_ptr(sm_base + smem['clen'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        plist_base = sm_base + smem['plist']
        plist = cute.recast_ptr(plist_base, dtype=Uint32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        y = cute.recast_ptr(sm_base + smem['y'], dtype=Int32)
        pf = cute.recast_ptr(sm_base + smem['pf'], dtype=Int32)
        rm = cute.recast_ptr(sm_base + smem['rm'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        hplaced = cute.recast_ptr(sm_base + smem['cnt'], dtype=Uint16)
        hsc = cute.recast_ptr(sm_base + smem['emask'], dtype=Int32)
        ckey = cute.recast_ptr(sm_base + smem['ckey'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        epk = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        oadd = epk
        upos = cute.recast_ptr(plist_base, dtype=Int32)
        s_prev = cute.recast_ptr(sm_base + smem['s_prev'], dtype=Int32)
        erm = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        clane = ckey
        mord = csh
        useq = cute.recast_ptr(sm_base + smem['de1'], dtype=Int32)
        gs1 = tid
        while gs1 < Uint32(p):
            n = Int32(_ldu32(counts, _ldi32(phy, gs1)))
            rm[gs1] = n - ((n + Int32(bm - 1)) // Int32(bm) - Int32(1)) * Int32(bm) if n > Int32(0) else Int32(0)
            if _ldi32(clen, gs1) <= Int32(1):
                single = _ldi32(clen, gs1) == Int32(1)
                q[gs1] = n if single else Int32(0)
                y[gs1] = (n + Int32(bm - 1)) // Int32(bm) - Int32(1) if single and n > Int32(0) else Int32(0)
                pf[gs1] = Int32(1) if single and n > Int32(0) else Int32(0)
            else:
                y[gs1] = Int32(0)
                pf[gs1] = Int32(0)
                q[gs1] = Int32(0)
            gs1 += Uint32(cfg.plan_threads)
        r_iter = tid
        while r_iter < Uint32(r):
            T[r_iter] = Int32(0)
            dk2[r_iter] = Int32(0)
            r_iter += Uint32(cfg.plan_threads)
        if tid == Uint32(0):
            st_volatile_shared_s32(hsc + 0, Int32(0))
            st_volatile_shared_s32(hsc + 1, Int32(0))
            for d in cutlass.range_constexpr(4, 19):
                hsc[d] = Int32(0)
        bar_warp_sync()
        sync_aligned(512, 1)
        gs2 = tid
        while gs2 < Uint32(p):
            if _ldi32(clen, gs2) <= Int32(1) and _ldi32(pf, gs2) != Int32(0):
                atom_shared_add_u32(cute.recast_ptr(T + gs2 // Uint32(s), dtype=Uint32), Uint32(_ldi32(y, gs2) + Int32(1)))
            gs2 += Uint32(cfg.plan_threads)
        if warp == Uint32(0):
            nmv0 = Int32(0)
            for e0 in cutlass.range_constexpr(0, e, 32):
                expert = Int32(e0) + Int32(lane)
                mv = expert < Int32(e) and _ldi32(ecnt, expert) >= Int32(2) and (_ldu32(counts, expert) > Uint32(0))
                bal = Uint32(cute.arch.vote_ballot_sync(mv))
                if mv:
                    hplaced[nmv0 + Int32(cute.arch.popc(bal & (Uint32(1) << lane) - Uint32(1)))] = Uint16(expert)
                nmv0 += Int32(cute.arch.popc(bal))
            if lane == Uint32(0):
                st_volatile_shared_s32(hsc + 0, nmv0)
                s_prev[0] = nmv0
        bar_warp_sync()
        sync_aligned(512, 1)
        nmv = ld_volatile_shared_s32(hsc + 0)
        if warp == Uint32(1):
            fm = Int32(0)
            fs = Int32(0)
            rr = Int32(lane)
            while rr < Int32(r):
                fm = max(fm, _ldi32(T, rr))
                fs += _ldi32(T, rr)
                rr += Int32(32)
            for off in (16, 8, 4, 2, 1):
                fm = max(fm, Int32(cute.arch.shuffle_sync_bfly(fm, offset=off, mask=-1, mask_and_clamp=31)))
                fs += Int32(cute.arch.shuffle_sync_bfly(fs, offset=off, mask=-1, mask_and_clamp=31))
            if lane == Uint32(0):
                st_volatile_shared_s32(hsc + 24, fm)
                st_volatile_shared_s32(hsc + 25, fs)
        f_iter = Int32(tid)
        while f_iter < nmv:
            g = Int32(_ldu32(hplaced, f_iter))
            ord_word = Int32(63) - _ldi32(ecnt, g) << Int32(23) if cfg.ord != 0 else Int32(0)
            oadd[f_iter] = ord_word | Int32(_ldu32(counts, g) << Uint32(10)) | Int32(1023) - _ldi32(cslot, _ldi32(eoff, g))
            f_iter += Int32(cfg.plan_threads)
        bar_warp_sync()
        sync_aligned(512, 1)
        i_iter = Int32(tid)
        while i_iter < nmv:
            expert = Int32(_ldu32(hplaced, i_iter))
            me = _ldi32(oadd, i_iter)
            rk = Int32(0)
            f = Int32(0)
            while f < nmv:
                if _ldi32(oadd, f) > me:
                    rk += Int32(1)
                f += Int32(1)
            mord[rk] = expert
            i_iter += Int32(cfg.plan_threads)
        bar_warp_sync()
        sync_aligned(512, 1)
        w_iter = Int32(warp)
        while w_iter < nmv:
            expert = _ldi32(mord, w_iter)
            oo = _ldi32(eoff, expert)
            kk = _ldi32(ecnt, expert)
            cnt_e = _ldu32(counts, expert)
            nbe = (cnt_e + Uint32(bm - 1)) // Uint32(bm)
            bit = Uint32(1) << (Uint32(_ldi32(cslot, oo + Int32(lane))) // Uint32(s) & Uint32(31)) if lane < Uint32(kk) else Uint32(0)
            rmk = Uint64(cute.arch.warp_redux_sync(bit, 'or'))
            if lane == Uint32(0):
                erm[expert] = rmk if popcll_u64(rmk) == Uint32(kk) else Uint64(0)
                rem_e = cnt_e - fast_udiv_u32(cnt_e, nbe) * nbe if cfg.split != 0 else Uint32(0)
                epk[w_iter] = Int32(Uint32(oo) | Uint32(kk) << Uint32(14) | nbe << Uint32(20) | rem_e << Uint32(26))
            w_iter += Int32(cfg.plan_warps)
        bar_warp_sync()
        sync_aligned(512, 1)
        if warp == Uint32(0):
            if nmv <= Int32(64):
                i0 = Int32(lane)
                i1 = i0 + Int32(32)
                v0 = i0 < nmv
                v1 = i1 < nmv
                e0 = Int32(_ldi32(mord, i0)) if v0 else Int32(0)
                e1 = Int32(_ldi32(mord, i1)) if v1 else Int32(0)
                r64_0 = _ldu64(erm, e0) if v0 else Uint64(0)
                r64_1 = _ldu64(erm, e1) if v1 else Uint64(0)
                m0 = (Uint32(r64_0) if r64_0 != Uint64(0) else Uint32(4294967295)) if v0 else Uint32(0)
                m1 = (Uint32(r64_1) if r64_1 != Uint64(0) else Uint32(4294967295)) if v1 else Uint32(0)
                u0 = Int32(_ldi32(epk, i0) >> Int32(20) & Int32(63)) if v0 else Int32(0)
                u1 = Int32(_ldi32(epk, i1) >> Int32(20) & Int32(63)) if v1 else Int32(0)
                inc0 = u0
                inc1 = u1
                for off in (1, 2, 4, 8, 16):
                    x0 = Int32(cute.arch.shuffle_sync_up(inc0, offset=off, mask=-1, mask_and_clamp=0))
                    x1 = Int32(cute.arch.shuffle_sync_up(inc1, offset=off, mask=-1, mask_and_clamp=0))
                    if i0 >= Int32(off):
                        inc0 += x0
                        inc1 += x1
                sum0 = Int32(cute.arch.shuffle_sync(inc0, 31))
                if v0:
                    upos[256 + i0] = inc0 - u0
                if v1:
                    upos[256 + i1] = sum0 + inc1 - u1
                total_units = sum0 + Int32(cute.arch.shuffle_sync(inc1, 31))
                cmask = Uint32(0)
                ccnt = Int32(0)
                rnd = Int32(0)
                col0 = Int32(0)
                col1 = Int32(0)
                st0 = i0 < Int32(0)
                st1 = i1 < Int32(0)
                ovf = i0 < Int32(0)
                n0 = min(nmv, Int32(32))
                for i in cutlass.range_constexpr(32):
                    if i < n0:
                        m = Uint32(cute.arch.shuffle_sync(m0, i))
                        br = cmask & m != Uint32(0) or ccnt == Int32(cfg.plan_warps)
                        if br:
                            rnd += Int32(1)
                            cmask = Uint32(0)
                            ccnt = Int32(0)
                            ovf = ovf or rnd >= Int32(r)
                        if ovf:
                            pass
                        else:
                            if i0 == Int32(i):
                                col0 = rnd
                                st0 = br
                            cmask |= m
                            ccnt += Int32(1)
                for i in cutlass.range_constexpr(32, 64):
                    if i < nmv:
                        m = Uint32(cute.arch.shuffle_sync(m1, i - 32))
                        br = cmask & m != Uint32(0) or ccnt == Int32(cfg.plan_warps)
                        if br:
                            rnd += Int32(1)
                            cmask = Uint32(0)
                            ccnt = Int32(0)
                            ovf = ovf or rnd >= Int32(r)
                        if ovf:
                            pass
                        else:
                            if i1 == Int32(i):
                                col1 = rnd
                                st1 = br
                            cmask |= m
                            ccnt += Int32(1)
                if lane == Uint32(0):
                    useq0 = Int32(0)
                    useq[0] = useq0
                if v0 and st0:
                    useq[col0] = i0
                if v1 and st1:
                    useq[col1] = i1
                if lane == Uint32(0):
                    hsc[20] = Int32(0) if ovf else rnd + Int32(1)
                    hsc[21] = total_units
                    hsc[22] = rnd + Int32(1)
                    if ovf:
                        pass
                    else:
                        st_volatile_shared_s32(hsc + 1, total_units)
            elif lane == Uint32(0):
                cmask = Uint32(0)
                ccnt = Int32(0)
                nw = Int32(0)
                du = Int32(0)
                ovf = Uint32(0)
                useq[0] = Int32(0)
                go = True
                i = Int32(0)
                while go and i < nmv:
                    r64 = _ldu64(erm, _ldi32(mord, i))
                    m = Uint32(r64) if r64 != Uint64(0) else Uint32(4294967295)
                    if cmask & m != Uint32(0) or ccnt == Int32(cfg.plan_warps):
                        nw += Int32(1)
                        cmask = Uint32(0)
                        ccnt = Int32(0)
                        if nw >= Int32(r):
                            ovf = Uint32(1)
                            go = False
                        else:
                            useq[nw] = i
                    if go:
                        cmask |= m
                        ccnt += Int32(1)
                        upos[256 + i] = du
                        du += _ldi32(epk, i) >> Int32(20) & Int32(63)
                    i += Int32(1)
                hsc[20] = Int32(0) if ovf != Uint32(0) else nw + Int32(1)
                hsc[21] = du
                hsc[22] = nw + Int32(1)
                if ovf == Uint32(0):
                    st_volatile_shared_s32(hsc + 1, du)
        else:
            x = Int32(tid) - Int32(32)
            # Waterfill reads clane[expert_index * 32 + lane], so populate
            # every lane of each replica row cached in the scratch table.
            x_max = min(nmv, Int32(2 * p // 32)) * Int32(32)
            go = x >= Int32(0) and x < x_max
            while go:
                i_idx = x >> Int32(5)
                l_idx = x & Int32(31)
                pval = _ldi32(epk, i_idx)
                clane[x] = Int32(_ldi32(cslot, (pval & Int32(16383)) + l_idx)) if l_idx < pval >> Int32(14) & Int32(63) else Int32(-1)
                x += Int32(cfg.plan_threads) - Int32(32)
                go = x >= Int32(0) and x < x_max
        bar_warp_sync()
        sync_aligned(512, 1)
        self._general_waterfill(sm_base, tid, lane, warp)

    @cute.jit
    def _general_waterfill(self, sm_base: cute.Pointer, tid: Uint32, lane: Uint32, warp: Uint32) -> None:
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        ogids = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        plist_base = sm_base + smem['plist']
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        y = cute.recast_ptr(sm_base + smem['y'], dtype=Int32)
        pf = cute.recast_ptr(sm_base + smem['pf'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Int32)
        hplaced = cute.recast_ptr(sm_base + smem['cnt'], dtype=Uint16)
        hsc = cute.recast_ptr(sm_base + smem['emask'], dtype=Int32)
        ckey = cute.recast_ptr(sm_base + smem['ckey'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        epk = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        upos = cute.recast_ptr(plist_base, dtype=Int32)
        hload = T
        useq = de1
        mord = csh
        erm = ogids
        clane = ckey
        nmv = ld_volatile_shared_s32(hsc + 0)
        if _ldi32(hsc, 20) != Int32(0):
            wv = Int32(0)
            go = wv < _ldi32(hsc, 20)
            while go:
                rs = _ldi32(useq, wv)
                re = _ldi32(useq, wv + Int32(1)) if wv + Int32(1) < _ldi32(hsc, 20) else nmv
                idx = rs + Int32(warp)
                if idx < re:
                    pval = _ldi32(epk, idx)
                    kk0 = pval >> Int32(14) & Int32(63)
                    nb0 = pval >> Int32(20) & Int32(63)
                    ex0 = Int32(Uint32(pval) >> Uint32(26)) if cfg.split != 0 else Int32(0)
                    cs = _ldi32(clane, idx * 32 + Int32(lane)) if idx < Int32(2 * p // 32) else Int32(_ldi32(cslot, (pval & Int32(16383)) + Int32(lane))) if Int32(lane) < kk0 else Int32(-1)
                    dst = _ldi32(upos, 256 + idx)
                    hl_v = _ldi32(hload, cs // Int32(s)) if cs >= Int32(0) else Int32(1 << 20)
                    dealt = Uint32(0)
                    if nb0 >= Int32(cfg.hyd_cf):
                        am = Uint32(4294967295) if kk0 >= 32 else (Uint32(1) << Uint32(kk0)) - Uint32(1)
                        rr = cs // Int32(s) if cs >= Int32(0) else Int32(-1)
                        same_rank = match_any_sync_mask_u32(Uint32(4294967295), Uint32(rr))
                        dup_rank = cs >= Int32(0) and cute.arch.popc(same_rank & am) > Uint32(1)
                        if Uint32(cute.arch.vote_ballot_sync(dup_rank)) == Uint32(0):
                            lo = Int32(cute.arch.warp_redux_sync(hl_v, 'min'))
                            hi = lo + nb0 + Int32(1)
                            while lo + Int32(1) < hi:
                                mid = lo + hi >> Int32(1)
                                fill = max(Int32(0), mid - hl_v) if cs >= Int32(0) else Int32(0)
                                if Int32(cute.arch.warp_redux_sync(fill, 'add')) <= nb0:
                                    lo = mid
                                else:
                                    hi = mid
                            fill0 = max(Int32(0), lo - hl_v) if cs >= Int32(0) else Int32(0)
                            base = Int32(cute.arch.warp_redux_sync(fill0, 'add'))
                            boundary = Uint32(cute.arch.vote_ballot_sync(cs >= Int32(0) and hl_v <= lo))
                            lord = Int32(cute.arch.popc(boundary & (Uint32(1) << lane) - Uint32(1)))
                            w_cnt = fill0 + (Int32(1) if cs >= Int32(0) and hl_v <= lo and (lord < nb0 - base) else Int32(0))
                            inc = w_cnt
                            for off in (1, 2, 4, 8, 16):
                                xv = Int32(cute.arch.shuffle_sync_up(inc, offset=off, mask=-1, mask_and_clamp=0))
                                if Int32(lane) >= Int32(off):
                                    inc += xv
                            pos = inc - w_cnt
                            u = Int32(0)
                            while u < w_cnt:
                                uf = Uint16(32768) if (pos + u < ex0 if cfg.split != 0 else pos + u == nb0 - Int32(1)) else Uint16(0)
                                st_shared_u16(hplaced + dst + pos + u, Uint32(cs) | Uint32(uf))
                                u += Int32(1)
                            if cs >= Int32(0):
                                hload[cs // Int32(s)] = hl_v + w_cnt
                            dealt = Uint32(1)
                    if dealt == Uint32(0):
                        ce = Int32(cs | hl_v << Int32(10)) if cs >= Int32(0) else Int32(2147483647)
                        fw = Int32(0)
                        u = Int32(0)
                        while u < nb0:
                            w_min = Int32(cute.arch.warp_redux_sync(ce, 'min'))
                            if ce == w_min:
                                ce += Int32(1 << 10)
                                fw += Int32(1)
                                uf = Uint16(32768) if (u < ex0 if cfg.split != 0 else u == nb0 - Int32(1)) else Uint16(0)
                                st_shared_u16(hplaced + dst + u, Uint32(w_min & Int32(1023)) | Uint32(uf))
                            u += Int32(1)
                        if cs >= Int32(0) and fw > Int32(0):
                            hload[cs // Int32(s)] = hl_v + fw
                bar_warp_sync()
                sync_aligned(512, 1)
                wv += Int32(1)
                go = wv < _ldi32(hsc, 20)
        elif warp == Uint32(0):
            dst = Int32(0)
            pval = _ldi32(epk, 0)
            cs = _ldi32(clane, Int32(lane))
            flat_all = nmv <= Int32(2 * p // 32)
            i = Int32(0)
            go = i < nmv
            while go:
                kk0 = pval >> Int32(14) & Int32(63)
                nb0 = pval >> Int32(20) & Int32(63)
                ex0 = Int32(Uint32(pval) >> Uint32(26)) if cfg.split != 0 else Int32(0)
                cs_n = Int32(-1)
                pn = pval
                if flat_all:
                    i1 = min(i + Int32(1), nmv - Int32(1))
                    pn = _ldi32(epk, i1)
                    cs_n = _ldi32(clane, i1 * 32 + Int32(lane))
                elif i + Int32(1) < nmv:
                    pn = _ldi32(epk, i + Int32(1))
                    cs_n = _ldi32(clane, (i + Int32(1)) * 32 + Int32(lane)) if i + Int32(1) < Int32(2 * p // 32) else Int32(_ldi32(cslot, (pn & Int32(16383)) + Int32(lane))) if Int32(lane) < pn >> Int32(14) & Int32(63) else Int32(-1)
                hl_v = _ldi32(hload, cs // Int32(s)) if cs >= Int32(0) else Int32(1 << 20)
                dealt = Uint32(0)
                if nb0 >= Int32(cfg.hyd_cf):
                    am = Uint32(4294967295) if kk0 >= 32 else (Uint32(1) << Uint32(kk0)) - Uint32(1)
                    rr = cs // Int32(s) if cs >= Int32(0) else Int32(-1)
                    same_rank = match_any_sync_mask_u32(Uint32(4294967295), Uint32(rr))
                    dup_rank = cs >= Int32(0) and cute.arch.popc(same_rank & am) > Uint32(1)
                    if Uint32(cute.arch.vote_ballot_sync(dup_rank)) == Uint32(0):
                        lo = Int32(cute.arch.warp_redux_sync(hl_v, 'min'))
                        hi = lo + nb0 + Int32(1)
                        while lo + Int32(1) < hi:
                            mid = lo + hi >> Int32(1)
                            fill = max(Int32(0), mid - hl_v) if cs >= Int32(0) else Int32(0)
                            if Int32(cute.arch.warp_redux_sync(fill, 'add')) <= nb0:
                                lo = mid
                            else:
                                hi = mid
                        fill0 = max(Int32(0), lo - hl_v) if cs >= Int32(0) else Int32(0)
                        base = Int32(cute.arch.warp_redux_sync(fill0, 'add'))
                        boundary = Uint32(cute.arch.vote_ballot_sync(cs >= Int32(0) and hl_v <= lo))
                        lord = Int32(cute.arch.popc(boundary & (Uint32(1) << lane) - Uint32(1)))
                        w_cnt = fill0 + (Int32(1) if cs >= Int32(0) and hl_v <= lo and (lord < nb0 - base) else Int32(0))
                        inc = w_cnt
                        for off in (1, 2, 4, 8, 16):
                            xv = Int32(cute.arch.shuffle_sync_up(inc, offset=off, mask=-1, mask_and_clamp=0))
                            if Int32(lane) >= Int32(off):
                                inc += xv
                        pos = inc - w_cnt
                        u = Int32(0)
                        while u < w_cnt:
                            uf = Uint16(32768) if (pos + u < ex0 if cfg.split != 0 else pos + u == nb0 - Int32(1)) else Uint16(0)
                            st_shared_u16(hplaced + dst + pos + u, Uint32(cs) | Uint32(uf))
                            u += Int32(1)
                        if cs >= Int32(0):
                            hload[cs // Int32(s)] = hl_v + w_cnt
                        dealt = Uint32(1)
                if dealt == Uint32(0):
                    ce = Int32(cs | hl_v << Int32(10)) if cs >= Int32(0) else Int32(2147483647)
                    am = Uint32(4294967295) if kk0 >= 32 else (Uint32(1) << Uint32(kk0)) - Uint32(1)
                    u = Int32(0)
                    while u < nb0:
                        w_min = Int32(cute.arch.warp_redux_sync(ce, 'min', am))
                        if ce == w_min:
                            ce += Int32(1 << 10)
                            uf = Uint16(32768) if (u < ex0 if cfg.split != 0 else u == nb0 - Int32(1)) else Uint16(0)
                            st_shared_u16(hplaced + dst + u, Uint32(w_min & Int32(1023)) | Uint32(uf))
                        u += Int32(1)
                    if cs >= Int32(0):
                        hload[cs // Int32(s)] = ce >> Int32(10)
                cs = cs_n
                pval = pn
                dst += nb0
                i += Int32(1)
                go = i < nmv
            if lane == Uint32(0):
                st_volatile_shared_s32(hsc + 1, dst)
        bar_warp_sync()
        sync_aligned(512, 1)
        nu0 = min(ld_volatile_shared_s32(hsc + 1), Int32(cfg.max_u))
        gct = cute.recast_ptr(sm_base + smem['oadd'], dtype=Uint32)
        ws1 = tid
        while ws1 < Uint32(p):
            gct[ws1] = Uint32(0)
            ws1 += Uint32(cfg.plan_threads)
        bar_warp_sync()
        sync_aligned(512, 1)
        i_iter = Int32(tid)
        while i_iter < nu0:
            hp = Uint32(ld_shared_u16(hplaced + i_iter))
            extra = Uint32(1)
            if hp & Uint32(32768) != Uint32(0):
                extra += Uint32(1 << 16 if cfg.split != 0 else 1 << 30)
            atom_shared_add_u32(gct + (hp & Uint32(32767)), extra)
            i_iter += Int32(cfg.plan_threads)
        bar_warp_sync()
        sync_aligned(512, 1)
        ws2 = tid
        while ws2 < Uint32(p):
            gc = Int32(gct[ws2])
            got = gc & Int32(65535) if cfg.split != 0 else gc & Int32(1073741823)
            if cfg.split != 0 and got > Int32(0):
                ne = Int32(_ldu32(counts, _ldi32(phy, ws2)))
                nbs = (ne + Int32(bm - 1)) // Int32(bm)
                q[ws2] += got * (ne // nbs) + (gc >> Int32(16))
            elif got > Int32(0):
                ne = Int32(_ldu32(counts, _ldi32(phy, ws2)))
                nbs = (ne + Int32(bm - 1)) // Int32(bm)
                if gc & Int32(1 << 30) != Int32(0):
                    y[ws2] += got - Int32(1)
                    pf[ws2] = Int32(1)
                    q[ws2] += (got - Int32(1)) * Int32(bm) + ne - (nbs - Int32(1)) * Int32(bm)
                else:
                    y[ws2] += got
                    q[ws2] += got * Int32(bm)
            ws2 += Uint32(cfg.plan_threads)
        bar_warp_sync()
        sync_aligned(512, 1)
        self._general_repair(sm_base, tid, lane, warp)

    @cute.jit
    def _general_repair(self, sm_base: cute.Pointer, tid: Uint32, lane: Uint32, warp: Uint32) -> None:
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        ogids = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        plist_base = sm_base + smem['plist']
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        y = cute.recast_ptr(sm_base + smem['y'], dtype=Int32)
        pf = cute.recast_ptr(sm_base + smem['pf'], dtype=Int32)
        rm = cute.recast_ptr(sm_base + smem['rm'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        a_de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Int32)
        a_dr2 = cute.recast_ptr(sm_base + smem['dr2'], dtype=Int32)
        a_ds1b = cute.recast_ptr(sm_base + smem['ds1b'], dtype=Int32)
        hplaced = cute.recast_ptr(sm_base + smem['cnt'], dtype=Uint16)
        a_din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        a_dip = cute.recast_ptr(sm_base + smem['dip'], dtype=Int32)
        hsc = cute.recast_ptr(sm_base + smem['emask'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        upos = cute.recast_ptr(plist_base, dtype=Int32)
        hload = T
        ucnt = dk2
        mord = csh
        useq = a_de1
        frk = T0
        bpar = a_din2
        bdep = a_dip
        erm = ogids
        nmv = ld_volatile_shared_s32(hsc + 0)
        if warp == Uint32(0):
            nu = min(ld_volatile_shared_s32(hsc + 1), Int32(cfg.max_u))
            lb = max((ld_volatile_shared_s32(hsc + 25) + ld_volatile_shared_s32(hsc + 1) + Int32(r - 1)) // Int32(r), ld_volatile_shared_s32(hsc + 24))
            atlb = Uint32(0)
            pass_idx = Int32(0)
            ref_go = pass_idx < Int32(cfg.hyd_refine)
            while ref_go:
                top = Int32(0)
                rr = Int32(lane)
                while rr < Int32(r):
                    top = max(top, _ldi32(hload, rr))
                    rr += Int32(32)
                for off in (16, 8, 4, 2, 1):
                    top = max(top, Int32(cute.arch.shuffle_sync_bfly(top, offset=off, mask=-1, mask_and_clamp=31)))
                if top <= lb:
                    atlb = Uint32(1)
                    ref_go = False
                else:
                    f0 = Uint32(cute.arch.vote_ballot_sync(Int32(lane) < Int32(r) and _ldi32(hload, lane) + Int32(1) < top))
                    f1 = Uint32(0)
                    if cutlass.const_expr(r > 32):
                        f1 = Uint32(cute.arch.vote_ballot_sync(Int32(lane) + Int32(32) < Int32(r) and _ldi32(hload, min(Int32(lane) + Int32(32), Int32(r - 1))) + Int32(1) < top))
                    fr = Uint64(f0) | Uint64(f1) << Uint64(32)
                    pos = Int32(0)
                    moved = Int32(0)
                    pos_go = pos < nu
                    while pos_go:
                        i = pos + Int32(lane)
                        s_idx = Int32(-1)
                        s2 = Int32(-1)
                        if i < nu:
                            s_idx = Int32(ld_shared_u16(hplaced + i)) & Int32(32767)
                            if _ldi32(hload, s_idx // Int32(s)) == top:
                                expert = _ldi32(phy, s_idx)
                                oo = _ldi32(eoff, expert)
                                em = _ldu64(erm, expert)
                                if em != Uint64(0):
                                    m = em & fr
                                    if m != Uint64(0):
                                        low_bit = m & ~m + Uint64(1)
                                        s2 = Int32(_ldi32(cslot, oo + Int32(popcll_u64(em & low_bit - Uint64(1)))))
                                else:
                                    kk = _ldi32(ecnt, expert)
                                    j = Int32(0)
                                    j_go = j < kk
                                    while j_go:
                                        c = _ldi32(cslot, oo + j)
                                        if _ldi32(hload, c // Int32(s)) + Int32(1) < top:
                                            s2 = c
                                            j_go = False
                                        else:
                                            j += Int32(1)
                                            j_go = j < kk
                        bal = Uint32(cute.arch.vote_ballot_sync(s2 >= Int32(0)))
                        if bal == Uint32(0):
                            pos += Int32(32)
                            pos_go = pos < nu
                        else:
                            fi = Int32(warp_first_set_bit(bal))
                            ai = pos + fi
                            as_ = Int32(cute.arch.shuffle_sync(s_idx, fi))
                            as2 = Int32(cute.arch.shuffle_sync(s2, fi))
                            if lane == Uint32(0):
                                part = ld_shared_u16(hplaced + ai) & Uint32(32768) != Uint32(0)
                                amt = Int32(0)
                                if cfg.split == 0:
                                    if part:
                                        pf[as_] = Int32(0)
                                        pf[as2] = Int32(1)
                                    else:
                                        y[as_] -= Int32(1)
                                        y[as2] += Int32(1)
                                if cfg.split != 0:
                                    ne_u = Uint32(_ldu32(counts, _ldi32(phy, as_)))
                                    nb_u = (ne_u + Uint32(bm - 1)) // Uint32(bm)
                                    amt = Int32(fast_udiv_u32(ne_u, nb_u)) + (Int32(1) if part else Int32(0))
                                else:
                                    amt = _ldi32(rm, as_) if part else Int32(bm)
                                q[as_] -= amt
                                q[as2] += amt
                                hload[as_ // Int32(s)] -= Int32(1)
                                hload[as2 // Int32(s)] += Int32(1)
                                hplaced[ai] = Uint16(ld_shared_u16(hplaced + ai) & Uint32(32768) | Uint32(as2))
                            bar_warp_sync()
                            f0 = Uint32(cute.arch.vote_ballot_sync(Int32(lane) < Int32(r) and _ldi32(hload, lane) + Int32(1) < top))
                            f1 = Uint32(0)
                            if cutlass.const_expr(r > 32):
                                f1 = Uint32(cute.arch.vote_ballot_sync(Int32(lane) + Int32(32) < Int32(r) and _ldi32(hload, min(Int32(lane) + Int32(32), Int32(r - 1))) + Int32(1) < top))
                            fr = Uint64(f0) | Uint64(f1) << Uint64(32)
                            moved = Int32(1)
                            pos = ai + Int32(1)
                            pos_go = pos < nu
                    if Uint32(cute.arch.vote_ballot_sync(moved != Int32(0))) == Uint32(0):
                        ref_go = False
                    else:
                        pass_idx += Int32(1)
                        ref_go = pass_idx < Int32(cfg.hyd_refine)
            if atlb == Uint32(0):
                top0 = Int32(0)
                rr = Int32(lane)
                while rr < Int32(r):
                    top0 = max(top0, _ldi32(hload, rr))
                    rr += Int32(32)
                for off in (16, 8, 4, 2, 1):
                    top0 = max(top0, Int32(cute.arch.shuffle_sync_bfly(top0, offset=off, mask=-1, mask_and_clamp=31)))
                atlb = Uint32(1) if top0 <= lb else Uint32(0)
            if lane == Uint32(0):
                st_volatile_shared_s32(hsc + 26, lb)
                st_volatile_shared_s32(hsc + 27, Int32(atlb))
            if cutlass.const_expr(not cfg.hyd_graph_bfs):
                rr = Int32(lane)
                while rr < Int32(r):
                    ucnt[rr] = Int32(0)
                    rr += Int32(32)
                bar_warp_sync()
                i0 = Int32(0)
                i0_go = i0 < (Int32(0) if atlb != Uint32(0) else nu)
                while i0_go:
                    i = i0 + Int32(lane)
                    act = i < nu
                    rr2 = (Int32(ld_shared_u16(hplaced + i)) & Int32(32767)) // Int32(s) if act else Int32(-1)
                    am = Uint32(cute.arch.vote_ballot_sync(act))
                    match = match_any_sync_mask_u32(am, Uint32(rr2)) if act else Uint32(0)
                    lt = match & (Uint32(1) << lane) - Uint32(1)
                    cr = _ldi32(ucnt, rr2) if act else Int32(0)
                    bar_warp_sync()
                    if act:
                        upos[i] = cr + Int32(cute.arch.popc(lt))
                        if Int32(warp_first_set_bit(match)) == Int32(lane):
                            ucnt[rr2] = cr + Int32(cute.arch.popc(match))
                    bar_warp_sync()
                    i0 += Int32(32)
                    i0_go = i0 < (Int32(0) if atlb != Uint32(0) else nu)
                rr = Int32(lane)
                while rr < Int32(r):
                    useq[rr] = _ldi32(ucnt, rr)
                    rr += Int32(32)
                bar_warp_sync()
        bar_warp_sync()
        sync_aligned(512, 1)
        if cutlass.const_expr(cfg.hyd_graph_bfs):
            self._general_bfs_graph(sm_base, tid, lane, warp)
        else:
            self._general_bfs_walk(sm_base, tid, lane, warp)

    @cute.jit
    def _general_bfs_graph(self, sm_base: cute.Pointer, tid: Uint32, lane: Uint32, warp: Uint32) -> None:
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        ogids = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        plist_base = sm_base + smem['plist']
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        y = cute.recast_ptr(sm_base + smem['y'], dtype=Int32)
        pf = cute.recast_ptr(sm_base + smem['pf'], dtype=Int32)
        rm = cute.recast_ptr(sm_base + smem['rm'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        a_de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Int32)
        a_dr2 = cute.recast_ptr(sm_base + smem['dr2'], dtype=Int32)
        a_ds1b = cute.recast_ptr(sm_base + smem['ds1b'], dtype=Int32)
        hplaced = cute.recast_ptr(sm_base + smem['cnt'], dtype=Uint16)
        a_din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        a_dip = cute.recast_ptr(sm_base + smem['dip'], dtype=Int32)
        hsc = cute.recast_ptr(sm_base + smem['emask'], dtype=Int32)
        ckey = cute.recast_ptr(sm_base + smem['ckey'], dtype=Int32)
        csh = cute.recast_ptr(sm_base + smem['csh'], dtype=Int32)
        epk = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        upos = cute.recast_ptr(plist_base, dtype=Int32)
        bedge = cute.recast_ptr(plist_base + cfg.max_u * 4, dtype=Uint32)
        hload = T
        mord = csh
        useq = a_de1
        frk = T0
        bpar = a_din2
        bdep = a_dip
        bparu = a_dr2
        fseq = a_ds1b
        erm = ogids
        clane = ckey
        s_lb = ld_volatile_shared_s32(hsc + 26)
        if ld_volatile_shared_s32(hsc + 27) == Int32(0):
            nua = min(ld_volatile_shared_s32(hsc + 1), Int32(cfg.max_u))
            r_iter = Int32(tid)
            while r_iter < Int32(r):
                bedge[r_iter] = Uint32(0)
                bedge[r_iter + r] = Uint32(0)
                r_iter += Int32(cfg.plan_threads)
            bar_warp_sync()
            sync_aligned(512, 1)
            i_iter = Int32(tid)
            while i_iter < nua:
                s_idx = Int32(ld_shared_u16(hplaced + i_iter)) & Int32(32767)
                ra = s_idx // Int32(s)
                expert = _ldi32(phy, s_idx)
                em = Uint32(_ldu64(erm, expert))
                if em == Uint32(0):
                    oo = _ldi32(eoff, expert)
                    kk = _ldi32(ecnt, expert)
                    cj = Int32(0)
                    cj_go = cj < kk
                    while cj_go:
                        em |= Uint32(1) << Uint32(_ldi32(cslot, oo + cj)) // Uint32(s)
                        cj += Int32(1)
                        cj_go = cj < kk
                upos[i_iter] = Int32(em)
                clane[i_iter] = expert
                if i_iter < Int32(p):
                    ne_u = Uint32(_ldu32(counts, s_idx))
                    nb_u = (ne_u + Uint32(bm - 1)) // Uint32(bm)
                    mord[i_iter] = Int32(fast_udiv_u32(ne_u, nb_u)) + (Int32(1) if ld_shared_u16(hplaced + i_iter) & Uint32(32768) != Uint32(0) else Int32(0))
                pos = Uint32(atom_shared_add_u32(bedge + (r + ra), Uint32(1)))
                if pos < Uint32(32):
                    bedge[64 + ra * 33 + Int32(pos)] = Uint32(i_iter) | Uint32(s_idx) << Uint32(10) | Uint32(expert) << Uint32(20)
                    atom_shared_or_u32(bedge + ra, em)
                i_iter += Int32(cfg.plan_threads)
            bar_warp_sync()
            sync_aligned(512, 1)
            if warp == Uint32(0):
                ovf = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and _ldu32(bedge, r + Int32(lane)) > Uint32(32)))
                if ovf != Uint32(0):
                    if lane < Uint32(r):
                        bedge[r + Int32(lane)] = Uint32(0)
                    bar_warp_sync()
                    i0 = Int32(0)
                    i0_go = i0 < nua
                    while i0_go:
                        i = i0 + Int32(lane)
                        act = i < nua
                        s0 = Int32(ld_shared_u16(hplaced + i)) & Int32(32767) if act else Int32(0)
                        ra = s0 // Int32(s) if act else Int32(-1)
                        am = Uint32(cute.arch.vote_ballot_sync(act))
                        match = match_any_sync_mask_u32(am, Uint32(ra)) if act else Uint32(0)
                        cnt0 = _ldu32(bedge, r + ra) if act else Uint32(0)
                        bar_warp_sync()
                        if act:
                            pos = cnt0 + Uint32(cute.arch.popc(match & (Uint32(1) << lane) - Uint32(1)))
                            if pos < Uint32(32):
                                bedge[64 + ra * 33 + Int32(pos)] = Uint32(i) | Uint32(s0) << Uint32(10) | Uint32(_ldi32(clane, i)) << Uint32(20)
                            if Int32(warp_first_set_bit(match)) == Int32(lane):
                                bedge[r + ra] = cnt0 + Uint32(cute.arch.popc(match))
                        bar_warp_sync()
                        i0 += Int32(32)
                        i0_go = i0 < nua
                if lane < Uint32(r):
                    bedge[r + Int32(lane)] = min(_ldu32(bedge, r + Int32(lane)), Uint32(32))
                if lane == Uint32(0):
                    hsc[28] = Int32(-1) if ovf != Uint32(0) else Int32(0)
            bar_warp_sync()
            sync_aligned(512, 1)
            it = Int32(0)
            it_go = it < Int32(cfg.hyd_aug)
            while it_go:
                if warp == Uint32(0):
                    dirty = Uint32(ld_volatile_shared_s32(hsc + 28))
                    if dirty != Uint32(0):
                        if lane < Uint32(r) and dirty >> lane & Uint32(1) != Uint32(0):
                            cntr = Int32(_ldu32(bedge, r + Int32(lane)))
                            mm = Uint32(0)
                            j = Int32(0)
                            j_go = j < cntr
                            while j_go:
                                mm |= Uint32(_ldi32(upos, _ldu32(bedge, 64 + Int32(lane) * 33 + j) & Uint32(1023)))
                                j += Int32(1)
                                j_go = j < cntr
                            bedge[Int32(lane)] = mm
                        bar_warp_sync()
                        if lane == Uint32(0):
                            st_volatile_shared_s32(hsc + 28, Int32(0))
                    top = _ldi32(hload, lane) if lane < Uint32(r) else Int32(0)
                    for off in (16, 8, 4, 2, 1):
                        top = max(top, Int32(cute.arch.shuffle_sync_bfly(top, offset=off, mask=-1, mask_and_clamp=31)))
                    if top <= s_lb:
                        if lane == Uint32(0):
                            st_volatile_shared_s32(hsc + 29, Int32(-1))
                    else:
                        peak = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and _ldi32(hload, lane) == top))
                        low = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and _ldi32(hload, lane) <= top - Int32(2)))
                        used = Uint32(0)
                        ne_cnt = Int32(0)
                        ch_cnt = Int32(0)
                        hop1 = Uint32(cute.arch.vote_ballot_sync(lane < Uint32(r) and peak >> lane & Uint32(1) != Uint32(0) and (_ldu32(bedge, lane) & low != Uint32(0))))
                        hop_go = hop1 != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt < Int32(cfg.plan_warps)) and (ch_cnt < Int32(cfg.hyd_aug) - it)
                        while hop_go:
                            a_idx = Int32(warp_first_set_bit(hop1))
                            hop1 &= ~(Uint32(1) << a_idx)
                            cand = _ldu32(bedge, a_idx) & low & ~used
                            if cand != Uint32(0):
                                b_idx = Int32(warp_first_set_bit(cand))
                                if lane == Uint32(0):
                                    frk[ne_cnt] = Int32(a_idx << 8 | b_idx)
                                    hload[a_idx] -= Int32(1)
                                    hload[b_idx] += Int32(1)
                                bar_warp_sync()
                                used |= Uint32(1) << a_idx | Uint32(1) << b_idx
                                peak &= ~(Uint32(1) << a_idx)
                                low &= ~(Uint32(1) << b_idx)
                                ne_cnt += Int32(1)
                                ch_cnt += Int32(1)
                            hop_go = hop1 != Uint32(0) and low & ~used != Uint32(0) and (ne_cnt < Int32(cfg.plan_warps)) and (ch_cnt < Int32(cfg.hyd_aug) - it)
                        if peak & ~used != Uint32(0) and low & ~used != Uint32(0) and (ch_cnt < Int32(cfg.hyd_aug) - it) and (ne_cnt < Int32(cfg.plan_warps)):
                            frontier = peak & ~used
                            visited = frontier | used
                            max_lv = Int32(0)
                            lvl = Int32(0)
                            lvl_go = lvl < Int32(cfg.hyd_depth)
                            while lvl_go:
                                lvl_go = frontier != Uint32(0)
                                disc = Uint32(0)
                                if lvl_go:
                                    if lane == Uint32(0):
                                        fseq[lvl] = Int32(frontier)
                                    active = lane < Uint32(r) and frontier >> lane & Uint32(1) != Uint32(0)
                                    out = _ldu32(bedge, lane) if active else Uint32(0)
                                    for off in (16, 8, 4, 2, 1):
                                        out |= Uint32(cute.arch.shuffle_sync_bfly(out, offset=off, mask=-1, mask_and_clamp=31))
                                    disc = out & ~visited
                                    lvl_go = disc != Uint32(0)
                                if lvl_go:
                                    t_hit = disc & low & ~used
                                    if lane == Uint32(0):
                                        bdep[lvl] = Int32(t_hit)
                                    max_lv = lvl + Int32(1)
                                    lvl_go = t_hit == Uint32(0)
                                if lvl_go:
                                    visited |= disc
                                    frontier = disc
                                    lvl += Int32(1)
                                    lvl_go = lvl < Int32(cfg.hyd_depth)
                            bar_warp_sync()
                            tl = Int32(1)
                            tl_go = tl <= max_lv and ch_cnt < Int32(cfg.hyd_aug) - it and (ne_cnt + tl <= Int32(cfg.plan_warps))
                            while tl_go:
                                tmask = Uint32(_ldi32(bdep, tl - Int32(1))) & ~used
                                tm_go = tmask != Uint32(0) and ch_cnt < Int32(cfg.hyd_aug) - it and (ne_cnt + tl <= Int32(cfg.plan_warps))
                                while tm_go:
                                    term = Int32(warp_first_set_bit(tmask))
                                    tmask &= ~(Uint32(1) << term)
                                    b_cur = term
                                    first_a = Int32(0)
                                    ok_path = Uint32(1)
                                    pmask = Uint32(1) << term
                                    lvl2 = tl
                                    lvl2_go = lvl2 >= Int32(1)
                                    while lvl2_go:
                                        pfront = Uint32(_ldi32(fseq, lvl2 - Int32(1))) & ~used & ~pmask
                                        pred = lane < Uint32(r) and pfront >> lane & Uint32(1) != Uint32(0) and (_ldu32(bedge, lane) >> b_cur & Uint32(1) != Uint32(0))
                                        pm = Uint32(cute.arch.vote_ballot_sync(pred))
                                        if pm == Uint32(0):
                                            ok_path = Uint32(0)
                                            lvl2_go = False
                                        else:
                                            a_idx = Int32(warp_first_set_bit(pm))
                                            if lane == Uint32(0):
                                                bpar[lvl2 - Int32(1)] = Int32(a_idx << 8 | b_cur)
                                            first_a = a_idx
                                            pmask |= Uint32(1) << a_idx
                                            b_cur = a_idx
                                            lvl2 -= Int32(1)
                                            lvl2_go = lvl2 >= Int32(1)
                                    bar_warp_sync()
                                    if ok_path != Uint32(0):
                                        if lane == Uint32(0):
                                            k_idx = Int32(0)
                                            while k_idx < tl:
                                                frk[ne_cnt + k_idx] = _ldi32(bpar, k_idx)
                                                k_idx += Int32(1)
                                            hload[first_a] -= Int32(1)
                                            hload[term] += Int32(1)
                                        bar_warp_sync()
                                        used |= pmask
                                        ne_cnt += tl
                                        ch_cnt += Int32(1)
                                    tm_go = tmask != Uint32(0) and ch_cnt < Int32(cfg.hyd_aug) - it and (ne_cnt + tl <= Int32(cfg.plan_warps))
                                tl += Int32(1)
                                tl_go = tl <= max_lv and ch_cnt < Int32(cfg.hyd_aug) - it and (ne_cnt + tl <= Int32(cfg.plan_warps))
                        if lane == Uint32(0):
                            st_volatile_shared_s32(hsc + 29, Int32(-1) if ch_cnt == Int32(0) else ne_cnt)
                            st_volatile_shared_s32(hsc + 23, ch_cnt)
                bar_warp_sync()
                sync_aligned(512, 1)
                ne_tot = ld_volatile_shared_s32(hsc + 29)
                if ne_tot <= Int32(0):
                    it_go = False
                else:
                    it += min(Int32(16), ld_volatile_shared_s32(hsc + 23))
                    w_act = Uint32(1) if Int32(warp) < ne_tot else Uint32(0)
                    w_a = Int32(0)
                    w_b = Int32(0)
                    w_i = Int32(-1)
                    w_we = Int32(0)
                    w_s = Int32(0)
                    w_s2 = Int32(0)
                    w_amt = Int32(0)
                    if w_act != Uint32(0):
                        ed = _ldi32(frk, warp)
                        w_a = ed >> Int32(8)
                        w_b = ed & Int32(255)
                        cnta = min(Int32(_ldu32(bedge, r + w_a)), Int32(32))
                        myunit = Int32(-1)
                        mye = Int32(0)
                        mypos = Int32(0)
                        myslot = Int32(-1)
                        valid = cnta < Int32(0)
                        if Int32(lane) < cnta:
                            mypos = Int32(lane)
                            mypk = _ldu32(bedge, 64 + w_a * 33 + Int32(lane))
                            myunit = Int32(mypk & Uint32(1023))
                            myslot = Int32(mypk >> Uint32(10) & Uint32(1023))
                            mye = Int32(mypk >> Uint32(20))
                            valid = Uint32(_ldi32(upos, myunit)) >> Uint32(w_b) & Uint32(1) != Uint32(0)
                        ukey = Uint32(1) << Uint32(16) | Uint32(myunit) if valid else Uint32(2147483647)
                        best = Uint32(cute.arch.warp_redux_sync(ukey, 'umin'))
                        winners = Uint32(cute.arch.vote_ballot_sync(valid and ukey == best))
                        if winners != Uint32(0):
                            wl = Int32(warp_first_set_bit(winners))
                            w_i = Int32(cute.arch.shuffle_sync(myunit, wl))
                            w_we = Int32(cute.arch.shuffle_sync(mye, wl))
                            pos0 = Int32(cute.arch.shuffle_sync(mypos, wl))
                            w_s = Int32(cute.arch.shuffle_sync(myslot, wl))
                            oo = _ldi32(eoff, w_we)
                            kk = _ldi32(ecnt, w_we)
                            cm = Int32(lane) < kk and Uint32(_ldi32(cslot, oo + Int32(lane))) // Uint32(s) == Uint32(w_b)
                            cl = Int32(warp_first_set_bit(Uint32(cute.arch.vote_ballot_sync(cm))))
                            w_s2 = Int32(cute.arch.shuffle_sync(Int32(_ldi32(cslot, oo + Int32(lane))) if Int32(lane) == cl else Int32(0), cl))
                            if lane == Uint32(0):
                                part = ld_shared_u16(hplaced + w_i) & Uint32(32768) != Uint32(0)
                                if cfg.split == 0:
                                    if part:
                                        pf[w_s] = Int32(0)
                                    else:
                                        y[w_s] -= Int32(1)
                                if cfg.split != 0:
                                    if w_i < Int32(p):
                                        w_amt = _ldi32(mord, w_i)
                                    else:
                                        ne_u = Uint32(_ldu32(counts, _ldi32(phy, w_s)))
                                        nb_u = (ne_u + Uint32(bm - 1)) // Uint32(bm)
                                        w_amt = Int32(fast_udiv_u32(ne_u, nb_u)) + (Int32(1) if part else Int32(0))
                                else:
                                    w_amt = _ldi32(rm, w_s) if part else Int32(bm)
                                q[w_s] -= w_amt
                                ca = _ldu32(bedge, r + w_a) - Uint32(1)
                                bedge[64 + w_a * 33 + pos0] = _ldu32(bedge, 64 + w_a * 33 + Int32(ca))
                                bedge[r + w_a] = ca
                        else:
                            w_act = Uint32(0)
                    bar_warp_sync()
                    sync_aligned(512, 1)
                    if w_act != Uint32(0) and lane == Uint32(0) and (w_i >= Int32(0)):
                        part = ld_shared_u16(hplaced + w_i) & Uint32(32768) != Uint32(0)
                        if cfg.split == 0:
                            if part:
                                pf[w_s2] = Int32(1)
                            else:
                                y[w_s2] += Int32(1)
                        q[w_s2] += w_amt
                        hplaced[w_i] = Uint16(ld_shared_u16(hplaced + w_i) & Uint32(32768) | Uint32(w_s2))
                        cbn = _ldu32(bedge, r + w_b)
                        if cbn < Uint32(32):
                            bedge[64 + w_b * 33 + Int32(cbn)] = Uint32(w_i) | Uint32(w_s2) << Uint32(10) | Uint32(w_we) << Uint32(20)
                            bedge[r + w_b] = cbn + Uint32(1)
                            bedge[w_b] |= Uint32(_ldi32(upos, w_i))
                        atom_shared_or_u32(cute.recast_ptr(hsc + 28, dtype=Uint32), Uint32(1) << w_a)
                    bar_warp_sync()
                    sync_aligned(512, 1)
                    it_go = it < Int32(cfg.hyd_aug)
        bar_warp_sync()
        sync_aligned(512, 1)

    @cute.jit
    def _general_bfs_walk(self, sm_base: cute.Pointer, tid: Uint32, lane: Uint32, warp: Uint32) -> None:
        """Per-round augmentation without the graph pre-pass (former lines 1390-1526)."""
        cfg = self.cfg
        (p, r, e, s) = (cfg.ps, cfg.rs, cfg.es, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        counts = cute.recast_ptr(sm_base + smem['counts'], dtype=Uint32)
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        ogids = cute.recast_ptr(sm_base + smem['ogids'], dtype=Uint64)
        plist_base = sm_base + smem['plist']
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        y = cute.recast_ptr(sm_base + smem['y'], dtype=Int32)
        pf = cute.recast_ptr(sm_base + smem['pf'], dtype=Int32)
        rm = cute.recast_ptr(sm_base + smem['rm'], dtype=Int32)
        T0 = cute.recast_ptr(sm_base + smem['T0'], dtype=Int32)
        T = cute.recast_ptr(sm_base + smem['T'], dtype=Int32)
        dk2 = cute.recast_ptr(sm_base + smem['dk2'], dtype=Int32)
        a_de1 = cute.recast_ptr(sm_base + smem['de1'], dtype=Int32)
        a_dr2 = cute.recast_ptr(sm_base + smem['dr2'], dtype=Int32)
        a_ds1b = cute.recast_ptr(sm_base + smem['ds1b'], dtype=Int32)
        hplaced = cute.recast_ptr(sm_base + smem['cnt'], dtype=Uint16)
        a_din2 = cute.recast_ptr(sm_base + smem['din2'], dtype=Int32)
        a_dip = cute.recast_ptr(sm_base + smem['dip'], dtype=Int32)
        hsc = cute.recast_ptr(sm_base + smem['emask'], dtype=Int32)
        ckey = cute.recast_ptr(sm_base + smem['ckey'], dtype=Int32)
        epk = cute.recast_ptr(sm_base + smem['oadd'], dtype=Int32)
        upos = cute.recast_ptr(plist_base, dtype=Int32)
        bedge = cute.recast_ptr(plist_base + cfg.max_u * 4, dtype=Uint32)
        hload = T
        useq = a_de1
        frk = T0
        bpar = a_din2
        bdep = a_dip
        bparu = a_dr2
        fseq = a_ds1b
        erm = ogids
        clane = ckey
        s_lb = ld_volatile_shared_s32(hsc + 26)
        nua = min(ld_volatile_shared_s32(hsc + 1), Int32(cfg.max_u))
        it = Int32(0)
        it_go = it < Int32(cfg.hyd_aug)
        while it_go:
            if warp == Uint32(0):
                top = Int32(0)
                rr = Int32(lane)
                while rr < Int32(r):
                    top = max(top, _ldi32(hload, rr))
                    rr += Int32(32)
                for off in (16, 8, 4, 2, 1):
                    top = max(top, Int32(cute.arch.shuffle_sync_bfly(top, offset=off, mask=-1, mask_and_clamp=31)))
                r0 = Int32(lane)
                r1 = r0 + Int32(32)
                src0 = r0 < Int32(r) and _ldi32(hload, r0) == top
                src1 = r1 < Int32(r) and _ldi32(hload, r1) == top
                sm0 = Uint32(cute.arch.vote_ballot_sync(src0))
                sm1 = Uint32(cute.arch.vote_ballot_sync(src1))
                if r0 < Int32(r):
                    f0 = Int32(cute.arch.popc(sm0 & (Uint32(1) << lane) - Uint32(1))) if src0 else Int32(-1)
                    bpar[r0] = Int32(-1) if src0 else Int32(-2)
                    bdep[r0] = Int32(0) if src0 else Int32(-1)
                    fseq[r0] = f0
                    if f0 >= Int32(0):
                        frk[f0] = r0
                if r1 < Int32(r):
                    f1 = Int32(cute.arch.popc(sm0)) + Int32(cute.arch.popc(sm1 & (Uint32(1) << lane) - Uint32(1))) if src1 else Int32(-1)
                    bpar[r1] = Int32(-1) if src1 else Int32(-2)
                    bdep[r1] = Int32(0) if src1 else Int32(-1)
                    fseq[r1] = f1
                    if f1 >= Int32(0):
                        frk[f1] = r1
                if lane == Uint32(0):
                    st_volatile_shared_s32(hsc + 10, top)
                    st_volatile_shared_s32(hsc + 2, Int32(-1))
                    st_volatile_shared_s32(hsc + 3, Int32(0))
                    st_volatile_shared_s32(hsc + 11, Int32(0))
                    st_volatile_shared_s32(hsc + 12, Int32(cute.arch.popc(sm0)) + Int32(cute.arch.popc(sm1)))
                    st_volatile_shared_s32(hsc + 27, Int32(1) if top <= s_lb else Int32(0))
                bar_warp_sync()
                q0 = Int32(lane)
                q1 = q0 + Int32(32)
                if q0 < Int32(r):
                    bedge[q0] = Uint32(4294967295)
                if q1 < Int32(r):
                    bedge[q1] = Uint32(4294967295)
                u0 = Uint32(cute.arch.vote_ballot_sync(q0 < Int32(r) and _ldi32(bpar, min(q0, Int32(r) - 1)) == Int32(-2)))
                u1 = Uint32(cute.arch.vote_ballot_sync(q1 < Int32(r) and _ldi32(bpar, min(q1, Int32(r) - 1)) == Int32(-2)))
                if lane == Uint32(0):
                    hsc[28] = Int32(u0)
                    hsc[29] = Int32(u1)
            bar_warp_sync()
            sync_aligned(512, 1)
            if ld_volatile_shared_s32(hsc + 27) != Int32(0):
                it_go = False
            else:
                lvl = Int32(0)
                lvl_go = lvl < Int32(cfg.hyd_depth)
                while lvl_go:
                    lvl_go = ld_volatile_shared_s32(hsc + 2) < Int32(0)
                    if lvl_go:
                        fb = ld_volatile_shared_s32(hsc + 10)
                        qn = ld_volatile_shared_s32(hsc + 11)
                        unv = Uint64(Uint32(_ldi32(hsc, 28))) | Uint64(Uint32(_ldi32(hsc, 29))) << Uint64(32)
                        i = Int32(warp) * 32 + Int32(lane)
                        i_go = i < nua
                        while i_go:
                            s_idx = Int32(ld_shared_u16(hplaced + i)) & Int32(32767)
                            ra = s_idx // Int32(s)
                            fs = _ldi32(fseq, ra)
                            skip = fs < fb or fs >= qn
                            if skip:
                                pass
                            else:
                                expert = _ldi32(phy, s_idx)
                                oo = _ldi32(eoff, expert)
                                kk = _ldi32(ecnt, expert)
                                pre = Uint32(fs) << Uint32(26) | Uint32(_ldi32(upos, i)) << Uint32(16) | Uint32(i)
                                em = _ldu64(erm, expert)
                                if em != Uint64(0):
                                    m = em & unv & ~(Uint64(1) << Uint32(ra))
                                    m_go = m != Uint64(0)
                                    while m_go:
                                        b_idx = Int32(ffsll_minus1(m))
                                        atom_shared_min_u32(bedge + b_idx, pre | Uint32(popcll_u64(em & (Uint64(1) << Uint32(b_idx)) - Uint64(1))) << Uint32(11))
                                        m &= m - Uint64(1)
                                        m_go = m != Uint64(0)
                                else:
                                    cj = Int32(0)
                                    cj_go = cj < kk
                                    while cj_go:
                                        s2 = _ldi32(cslot, oo + cj)
                                        b_idx = s2 // Int32(s)
                                        if b_idx != ra and _ldi32(bpar, b_idx) == Int32(-2):
                                            atom_shared_min_u32(bedge + b_idx, pre | Uint32(cj) << Uint32(11))
                                        cj += Int32(1)
                                        cj_go = cj < kk
                            i += Int32(512)
                            i_go = i < nua
                        bar_warp_sync()
                        sync_aligned(512, 1)
                        if warp == Uint32(0):
                            top_w = ld_volatile_shared_s32(hsc + 10)
                            r0 = Int32(lane)
                            r1 = r0 + Int32(32)
                            e0 = _ldu32(bedge, r0) if r0 < Int32(r) else Uint32(4294967295)
                            e1 = _ldu32(bedge, r1) if r1 < Int32(r) else Uint32(4294967295)
                            if e0 != Uint32(4294967295):
                                i_d = Int32(e0 & Uint32(2047))
                                cj_d = Int32(e0 >> Uint32(11) & Uint32(31))
                                bpar[r0] = _ldi32(frk, Int32(e0 >> Uint32(26)))
                                bdep[r0] = lvl + Int32(1)
                                bparu[r0] = Int32(i_d << 11 | _ldi32(cslot, _ldi32(eoff, _ldi32(phy, Int32(ld_shared_u16(hplaced + i_d)) & Int32(32767))) + cj_d))
                            if e1 != Uint32(4294967295):
                                i_d = Int32(e1 & Uint32(2047))
                                cj_d = Int32(e1 >> Uint32(11) & Uint32(31))
                                bpar[r1] = _ldi32(frk, Int32(e1 >> Uint32(26)))
                                bdep[r1] = lvl + Int32(1)
                                bparu[r1] = Int32(i_d << 11 | _ldi32(cslot, _ldi32(eoff, _ldi32(phy, Int32(ld_shared_u16(hplaced + i_d)) & Int32(32767))) + cj_d))
                            fmin = Uint32(4294967295)
                            if e0 != Uint32(4294967295) and _ldi32(hload, r0) <= top_w - Int32(2):
                                fmin = e0
                            if e1 != Uint32(4294967295) and _ldi32(hload, r1) <= top_w - Int32(2):
                                fmin = min(fmin, e1)
                            for off in (16, 8, 4, 2, 1):
                                fmin = min(fmin, Uint32(cute.arch.shuffle_sync_bfly(fmin, offset=off, mask=-1, mask_and_clamp=31)))
                            if fmin != Uint32(4294967295):
                                ow0 = e0 == fmin
                                ow1 = e1 == fmin
                                ow = Uint32(cute.arch.vote_ballot_sync(ow0 or ow1))
                                st_volatile_shared_s32(hsc + 2, Int32(cute.arch.shuffle_sync(r0 if ow0 else r1, Int32(warp_first_set_bit(ow)))))
                            else:
                                d0 = e0 != Uint32(4294967295)
                                d1 = e1 != Uint32(4294967295)
                                act = Uint32(cute.arch.vote_ballot_sync(d0 or d1))
                                bth = Uint32(cute.arch.vote_ballot_sync(d0 and d1))
                                if act == Uint32(0):
                                    st_volatile_shared_s32(hsc + 3, Int32(1))
                                else:
                                    qn0 = qn
                                    p0 = Int32(0)
                                    p1 = Int32(0)
                                    for j in cutlass.range_constexpr(32):
                                        ka = Uint32(cute.arch.shuffle_sync(e0, j))
                                        kb = Uint32(cute.arch.shuffle_sync(e1, j))
                                        p0 += (Int32(1) if ka < e0 else Int32(0)) + (Int32(1) if kb < e0 else Int32(0))
                                        p1 += (Int32(1) if ka < e1 else Int32(0)) + (Int32(1) if kb < e1 else Int32(0))
                                    if d0:
                                        fseq[r0] = qn0 + p0
                                        frk[qn0 + p0] = r0
                                    if d1:
                                        fseq[r1] = qn0 + p1
                                        frk[qn0 + p1] = r1
                                    if lane == Uint32(0):
                                        st_volatile_shared_s32(hsc + 11, qn0)
                                        st_volatile_shared_s32(hsc + 12, qn0 + Int32(cute.arch.popc(act)) + Int32(cute.arch.popc(bth)))
                            bar_warp_sync()
                            q0 = Int32(lane)
                            q1 = q0 + Int32(32)
                            if q0 < Int32(r):
                                bedge[q0] = Uint32(4294967295)
                            if q1 < Int32(r):
                                bedge[q1] = Uint32(4294967295)
                            u0 = Uint32(cute.arch.vote_ballot_sync(q0 < Int32(r) and _ldi32(bpar, min(q0, Int32(r) - 1)) == Int32(-2)))
                            u1 = Uint32(cute.arch.vote_ballot_sync(q1 < Int32(r) and _ldi32(bpar, min(q1, Int32(r) - 1)) == Int32(-2)))
                            if lane == Uint32(0):
                                hsc[28] = Int32(u0)
                                hsc[29] = Int32(u1)
                        bar_warp_sync()
                        sync_aligned(512, 1)
                        brk = ld_volatile_shared_s32(hsc + 2) >= Int32(0) or ld_volatile_shared_s32(hsc + 3) != Int32(0)
                        if brk:
                            lvl_go = False
                        else:
                            lvl += Int32(1)
                            lvl_go = lvl < Int32(cfg.hyd_depth)
                    else:
                        lvl_go = False
                if ld_volatile_shared_s32(hsc + 2) < Int32(0):
                    it_go = False
                else:
                    if warp == Uint32(0) and lane == Uint32(0):
                        b = ld_volatile_shared_s32(hsc + 2)
                        b_go = _ldi32(bpar, b) != Int32(-1)
                        while b_go:
                            pk = _ldi32(bparu, b)
                            i_d = pk >> Int32(11)
                            s2 = pk & Int32(2047)
                            s_idx = Int32(ld_shared_u16(hplaced + i_d)) & Int32(32767)
                            a2 = s_idx // Int32(s)
                            part = ld_shared_u16(hplaced + i_d) & Uint32(32768) != Uint32(0)
                            amt = Int32(0)
                            if cfg.split == 0:
                                if part:
                                    pf[s_idx] = Int32(0)
                                    pf[s2] = Int32(1)
                                else:
                                    y[s_idx] -= Int32(1)
                                    y[s2] += Int32(1)
                            if cfg.split != 0:
                                ne_u = Uint32(_ldu32(counts, _ldi32(phy, s_idx)))
                                nb_u = (ne_u + Uint32(bm - 1)) // Uint32(bm)
                                amt = Int32(fast_udiv_u32(ne_u, nb_u)) + (Int32(1) if part else Int32(0))
                            else:
                                amt = _ldi32(rm, s_idx) if part else Int32(bm)
                            q[s_idx] -= amt
                            q[s2] += amt
                            hload[a2] -= Int32(1)
                            hload[b] += Int32(1)
                            hplaced[i_d] = Uint16(ld_shared_u16(hplaced + i_d) & Uint32(32768) | Uint32(s2))
                            upos[i_d] = _ldi32(useq, b)
                            useq[b] += Int32(1)
                            b = _ldi32(bpar, b)
                            b_go = _ldi32(bpar, b) != Int32(-1)
                    bar_warp_sync()
                    sync_aligned(512, 1)
                    it += Int32(1)
                    it_go = it < Int32(cfg.hyd_aug)
        bar_warp_sync()
        sync_aligned(512, 1)

    @cute.jit
    def _publish(self, sm_base: cute.Pointer, meta: cute.Pointer, signals: cute.Pointer, rank: Uint32, tid: Uint32, lane: Uint32, warp: Uint32, epoch: Uint32, use_lpub: Uint32) -> None:
        cfg = self.cfg
        (p, r, s) = (cfg.ps, cfg.rs, cfg.s)
        bm = cfg.block_m
        smem = cfg.smem
        phy = cute.recast_ptr(sm_base + smem['phy'], dtype=Int32)
        cslot = cute.recast_ptr(sm_base + smem['cslot'], dtype=Int32)
        ecnt = cute.recast_ptr(sm_base + smem['ecnt'], dtype=Int32)
        eoff = cute.recast_ptr(sm_base + smem['eoff'], dtype=Int32)
        cst = cute.recast_ptr(sm_base + smem['cst'], dtype=Int32)
        q = cute.recast_ptr(sm_base + smem['q'], dtype=Int32)
        k_qb = cfg.qb
        out_quota = signals + cfg.off_quota // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        out_start = signals + cfg.off_quota_start // 4 + (epoch & Uint32(1)) * Uint32(k_qb)
        if cutlass.const_expr(cfg.lean_capable):
            publish = use_lpub == Uint32(0)
        else:
            publish = True
        if publish:
            pb = tid
            while pb < Uint32(p):
                o = _ldi32(cst, pb)
                k = _ldi32(ecnt, _ldi32(phy, pb))
                start = Int32(0)
                j = Int32(0)
                j_go = j < k
                while j_go:
                    c = _ldi32(cslot, o + j)
                    qc = _ldi32(q, c)
                    if c < Int32(pb):
                        start += qc
                    j += Int32(1)
                    j_go = j < k
                out_quota[pb] = Uint32(_ldi32(q, pb))
                out_start[pb] = Uint32(start)
                pb += Uint32(cfg.plan_threads)
            if warp == Uint32(0):
                lb = Uint32(0)
                s_idx = lane
                s_go = s_idx < Uint32(s)
                while s_go:
                    lb += (Uint32(_ldi32(q, rank * Uint32(s) + s_idx)) + Uint32(bm - 1)) // Uint32(bm)
                    s_idx += Uint32(32)
                    s_go = s_idx < Uint32(s)
                my_blocks = Uint32(cute.arch.warp_redux_sync(lb, 'add'))
                if lane == Uint32(0):
                    st_global_u32(signals + cfg.off_routed_pool_blocks // 4, my_blocks)
            bar_warp_sync()
            sync_aligned(512, 1)
        if tid == Uint32(0):
            if cutlass.const_expr(cfg.local_rep):
                # Local deterministic replica rows: tid 0 waits for this rank's own
                # scan idle warps to publish every replica slot's tagged count-sum
                # (replacing the remote ECO_OWNER_GATE polling of the index warps).
                gen = epoch & Uint32(1)
                nf_self = ld_global_u32(meta + cfg.off_num_fixed + rank)
                target_hi = Uint32(cfg.dispatch_sms * cfg.rs)
                s_i = Uint32(nf_self)
                s_go = s_i < Uint32(cfg.s)
                while s_go:
                    lsum = cute.recast_ptr(
                        signals + cfg.off_recv_count_sum // 4 +
                        (gen * Uint32(cfg.s) + s_i) * Uint32(2), dtype=Uint64)
                    obs = _ldu64(lsum, 0)
                    backoff = Uint32(32)
                    w_go = Uint32(obs >> Uint64(32)) != target_hi
                    while w_go:
                        nanosleep_u32(backoff)
                        backoff = min(backoff * Uint32(2), Uint32(512))
                        obs = _ldu64(lsum, 0)
                        w_go = Uint32(obs >> Uint64(32)) != target_hi
                    ld_acquire_gpu_u64(lsum)
                    s_i += Uint32(1)
                    s_go = s_i < Uint32(cfg.s)
            fence_gpu()
            st_release_gpu_u32(signals + cfg.off_plan_ready // 4, epoch + Uint32(1))
