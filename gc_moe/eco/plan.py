"""ECO ECO plan role: nvcc-compiled CUDA C++ cubin / fused Role-1 PTX, cached by config & source hash."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from functools import lru_cache

from ..layout.gc_moe import ECO_SIGNAL_OFFSETS, MAX_EXPERTS, SIGNAL_OFFSETS

ECO_PLAN_ROLE = 4
ECO_UNIT_THREADS = 576

# Rank-time weights (block wb, active slot wa; token weight = 1) per gc-moe block M
ECO_TIME_WEIGHTS = {16: (249, 140), 32: (272, 117), 64: (260, 111), 96: (384, 82), 128: (293, 52)}

_SOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
_SOURCES = ('eco_kernel.cu', 'include/eco_meta.cuh', 'include/eco_compat.cuh')


def eco_unit_config(num_ranks: int, block_m: int, extra_slots: int = 0, tokens: int = 0) -> tuple:
    """Return `(block_m, wb, wa)` cost weights for the ECO planner."""
    wb, wa = ECO_TIME_WEIGHTS[min(ECO_TIME_WEIGHTS, key=lambda b: (abs(b - block_m), b))]
    if num_ranks > 32:
        wb, wa = 10, 12
    return (block_m, wb, wa)


def _nvcc() -> str:
    return os.environ.get('GC_MOE_NVCC', '/usr/local/cuda/bin/nvcc')


def _cache_dir() -> str:
    path = os.environ.get('GC_MOE_ECO_CACHE_DIR',
                          os.path.join(os.path.expanduser('~'), '.cache', 'gc_moe', 'eco'))
    os.makedirs(path, exist_ok=True)
    return path


def _source_digest() -> str:
    digest = hashlib.sha256()
    for name in _SOURCES:
        with open(os.path.join(_SOURCE_DIR, name), 'rb') as f:
            digest.update(f.read())
    return digest.hexdigest()


def _eco_plan_build_spec(num_physical: int, num_ranks: int, num_logical: int, eco_base: int,
                         topk_offset: int, topk: int, capacity: int, unit: tuple,
                         arch: str = 'sm_103a', dispatch_sms: int = 1, dispatch_warps: int = 1,
                         lean_only: bool = False, local_rep: bool = False):
    if num_logical % 2 or num_physical % num_ranks or num_ranks > 64 or num_physical > 2048:
        raise ValueError('ECO plan needs an even logical expert count, equal ranks <= 64 and <= 2048 slots')
    bm, wb, wa = unit[:3]
    defines = {
        'ECO_P': num_physical,
        'ECO_R': num_ranks,
        'ECO_E': num_logical,
        'ECO_THREADS': ECO_UNIT_THREADS,
        'ECO_QBANK': int(2 * num_physical <= MAX_EXPERTS),
        'ECO_DISPATCH_SMS': dispatch_sms,
        'ECO_DISPATCH_WARPS': dispatch_warps,
        'OFF_EPOCH': SIGNAL_OFFSETS['recv_parity'],
        'OFF_ECO_REPS_READY': eco_base + ECO_SIGNAL_OFFSETS['eco_reps_ready'],
        'OFF_ECO_PLAN_READY': eco_base + ECO_SIGNAL_OFFSETS['eco_plan_ready'],
        'OFF_ECO_QUOTA': eco_base + ECO_SIGNAL_OFFSETS['eco_quota'],
        'OFF_ECO_QUOTA_START': eco_base + ECO_SIGNAL_OFFSETS['eco_quota_start'],
        'OFF_ROUTED_POOL_BLOCKS': SIGNAL_OFFSETS['routed_pool_blocks'],
        'OFF_RECV_COUNT_SUM': SIGNAL_OFFSETS['expert_recv_count_sum'],
        'OFF_ECO_COUNTS': eco_base + ECO_SIGNAL_OFFSETS['eco_counts'],
        'ECO_OWNER_GATE': 1,
        'ECO_LEAN_PUB': 1,
        'ECO_BM': bm,
        'ECO_WB': wb,
        'ECO_WA': wa,
        'ECO_SPLIT': 1,
        'ECO_ORD': 1,
        'ECO_LEAN': 1,
        'ECO_POUR': 4,
        'ECO_TAIL_SHED': 1,
        'ECO_LEAN_ONLY': int(bool(lean_only)),
        'ECO_LOCAL_REP': int(bool(local_rep)),
    }
    flags = tuple(f'-D{k}={v}u' if k.startswith('OFF_') else f'-D{k}={v}' for k, v in sorted(defines.items()))
    key = hashlib.sha256((_source_digest() + ' '.join(flags) + arch).encode()).hexdigest()[:32]
    return key, flags, arch


def eco_plan_cache_key(*args, **kwargs) -> str:
    return _eco_plan_build_spec(*args, **kwargs)[0]


@lru_cache(maxsize=64)
def _compile_eco_plan_cached(key: str, flags: tuple[str, ...], arch: str) -> bytes:
    path = os.path.join(_cache_dir(), f'eco_plan_{key}.cubin')
    if not os.path.exists(path):
        fd, out = tempfile.mkstemp(suffix='.cubin', dir=os.path.dirname(path))
        os.close(fd)
        try:
            cmd = [_nvcc(), '-cubin', '-std=c++17', '-O3', f'-arch={arch}', '-lineinfo', *flags,
                   os.path.join(_SOURCE_DIR, 'eco_kernel.cu'), '-o', out]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f'ECO plan compilation failed:\n{" ".join(cmd)}\n{result.stderr}')
            os.replace(out, path)
        finally:
            if os.path.exists(out):
                os.remove(out)
    with open(path, 'rb') as f:
        return f.read()


def compile_eco_plan(num_physical: int, num_ranks: int, num_logical: int, eco_base: int,
                     topk_offset: int, topk: int, capacity: int, unit: tuple,
                     arch: str = 'sm_103a', dispatch_sms: int = 1, dispatch_warps: int = 1,
                     lean_only: bool = False, local_rep: bool = False) -> bytes:
    return _compile_eco_plan_cached(*_eco_plan_build_spec(
        num_physical, num_ranks, num_logical, eco_base, topk_offset, topk, capacity, unit,
        arch=arch, dispatch_sms=dispatch_sms, dispatch_warps=dispatch_warps,
        lean_only=lean_only, local_rep=local_rep))


@lru_cache(maxsize=64)
def _compile_eco_plan_ptx_cached(key: str, flags: tuple[str, ...], arch: str, smem_off: int) -> str:
    path = os.path.join(_cache_dir(), f'eco_plan_fused5_{key}_{smem_off}.ptx')
    if not os.path.exists(path):
        fd, out = tempfile.mkstemp(suffix='.ptx', dir=os.path.dirname(path))
        os.close(fd)
        try:
            cmd = [_nvcc(), '-ptx', '-std=c++17', '-O3', f'-arch={arch}',
                   '-DECO_FUSED_DEVICE=1', f'-DECO_FUSED_SMEM_OFF={smem_off}', *flags,
                   os.path.join(_SOURCE_DIR, 'eco_kernel.cu'), '-o', out]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f'ECO fused plan PTX compilation failed:\n{" ".join(cmd)}\n{result.stderr}')
            os.replace(out, path)
        finally:
            if os.path.exists(out):
                os.remove(out)
    with open(path, 'r') as f:
        raw = f.read()
    m_start = re.search(r'(?m)^(?:\.visible[ \t]+)?\.func[ \t]+eco_plan_in_role1\b', raw)
    m_end = re.search(r'(?m)^(?:\.visible[ \t]+)?\.entry[ \t]+_eco_keep_fused_entry\b', raw)
    if m_start is None or m_end is None or m_end.start() <= m_start.start():
        raise RuntimeError('eco_plan_in_role1 .func bounds missing from compiled PTX')
    return raw[m_start.start():m_end.start()].strip()


def compile_eco_plan_ptx(num_physical: int, num_ranks: int, num_logical: int, eco_base: int,
                         topk_offset: int, topk: int, capacity: int, unit: tuple,
                         arch: str = 'sm_103f', dispatch_sms: int = 1, dispatch_warps: int = 1,
                         smem_off: int = 2048, lean_only: bool = False, local_rep: bool = False) -> str:
    key, flags, arch_s = _eco_plan_build_spec(
        num_physical, num_ranks, num_logical, eco_base, topk_offset, topk, capacity, unit,
        arch=arch, dispatch_sms=dispatch_sms, dispatch_warps=dispatch_warps,
        lean_only=lean_only, local_rep=local_rep)
    return _compile_eco_plan_ptx_cached(key, flags, arch_s, smem_off)
