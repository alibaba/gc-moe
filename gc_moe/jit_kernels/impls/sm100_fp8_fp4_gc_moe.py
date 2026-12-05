"""Prepare the three CuTe GC role cubins and live TensorMaps for a call.

The supported H/I and token ranges are checked before graph launch. Each
role's PTX/cubin export is owned by its compile, including concurrent ranks.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from math import inf
import os
from pathlib import Path
import re

from cutlass import Float32, Uint32
from cutlass.cute.runtime import from_dlpack
import torch
from cuda.bindings import driver as cu

from ...comm.gc_barrier import DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS
from ...common.tma_copy import use_small_tile_path
from ...impls.sm100_fp8_fp4_gc_moe import GCMoERoleKernel
from ...layout.gc_moe import (
    MAX_RANKS,
    align,
    ceil_div,
)
from ...eco.plan import (
    ECO_PLAN_ROLE,
    ECO_UNIT_THREADS,
    compile_eco_plan,
    compile_eco_plan_ptx,
    eco_plan_cache_key,
    eco_unit_config,
)
from ...runtime.gc_moe import RoleBinary, get_context
from ...runtime.jit import (
    COMPILE_LOCK,
    PTXAS_OPTIONS,
    CompilerIdentity,
    assemble_ptx,
    compile_kernel,
    compiler_identity,
    device_compile_target,
    ptx_target,
)
from ..heuristics.gc_moe import (
    get_combine_geometry,
    get_role_config,
    num_max_live_pool_blocks,
)
from .runtime_utils import (
    TmaDescriptorSpec,
    make_tma_2d_desc,
    make_tma_sf_desc,
    make_tma_weights_2d_desc,
    make_tma_weights_3d_desc,
)


@dataclass(frozen=True)
class GCTmaPlan:
    """Original eighteen maps, optionally followed by four fused-SE prefix maps."""

    l1_acts: TmaDescriptorSpec
    l1_acts_sf: TmaDescriptorSpec
    l1_weights: TmaDescriptorSpec
    l1_weights_sf: TmaDescriptorSpec
    l1_output: TmaDescriptorSpec
    l2_acts: TmaDescriptorSpec
    l2_acts_sf: TmaDescriptorSpec
    l2_weights: TmaDescriptorSpec
    l2_weights_sf: TmaDescriptorSpec
    shared_l1_acts: TmaDescriptorSpec
    shared_l1_acts_sf: TmaDescriptorSpec
    shared_l1_weights: TmaDescriptorSpec
    shared_l1_weights_sf: TmaDescriptorSpec
    shared_l1_output: TmaDescriptorSpec
    shared_l2_acts: TmaDescriptorSpec
    shared_l2_acts_sf: TmaDescriptorSpec
    shared_l2_weights: TmaDescriptorSpec
    shared_l2_weights_sf: TmaDescriptorSpec

    l1_acts_16: TmaDescriptorSpec | None = None
    l2_acts_16: TmaDescriptorSpec | None = None
    l1_acts_24: TmaDescriptorSpec | None = None
    l2_acts_24: TmaDescriptorSpec | None = None

    def ordered(self) -> tuple[TmaDescriptorSpec, ...]:
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        optional = values[18:]
        if any(value is None for value in optional):
            if not all(value is None for value in optional):
                raise ValueError('prefix maps must be all absent or all present')
            return values[:18]
        return values


def build_gc_tma_plan(config, sym_buffer, l1_weights, l2_weights,
                      shared_l1_weights=None, shared_l2_weights=None,
                      shared_weight_gran_k: int = 32, *,
                      routed_block_m: int = 0,
                      shared_block_m: int = 0) -> GCTmaPlan:
    """Describe routed/shared tensors; encode with live pointers at launch.

    Each weight tuple's [0] tensor is the tile-repacked payload prepared by
    the caller; scale factors and activations use their original storage.
    """
    bk, bn = config.block_k, config.block_n
    h, i = sym_buffer.hidden, sym_buffer.intermediate_hidden
    r_bm = routed_block_m or config.block_m
    r_load_m = r_bm // 2
    r_sf_m = align(r_bm, 128)
    sh_bm = shared_block_m or r_bm
    sh_load_m = sh_bm // 2
    sh_sf_m = align(sh_bm, 128)
    ring, sf_ring = sym_buffer.layout.ring_tokens, sym_buffer.layout.sf_ring_tokens
    shared_count = sym_buffer.num_shared_experts
    shared_i = shared_count * i
    if shared_weight_gran_k not in (32, 128):
        raise ValueError('shared UE8M0 K granularity must be 32 or 128')
    if bool(shared_l1_weights) != bool(shared_l2_weights) or \
            bool(shared_l1_weights) != bool(shared_count):
        raise ValueError('shared tensors and expert count disagree')
    def acts(t, inner, outer, block_inner, block_outer, swizzle):
        return make_tma_2d_desc(t, inner, outer, block_inner, block_outer,
                         t.stride(-2), swizzle)

    def scales(t, mn, k, block_mn, gran, groups):
        return make_tma_sf_desc(t, mn, k, block_mn, gran, groups,
                     (bk + gran * 4 - 1) // (gran * 4), t.stride(-1))

    routed = (
        acts(sym_buffer.l1_acts, h, ring, bk, r_load_m, config.swizzle_acts),
        scales(sym_buffer.l1_acts_sf, sf_ring, h, r_sf_m, 32, 1),
        make_tma_weights_3d_desc(l1_weights[0], bk, bn, swizzle=config.swizzle_weights),
        scales(l1_weights[1], 2 * i, h, bn, 32,
               sym_buffer.num_experts // sym_buffer.group.size()),
        acts(sym_buffer.l2_acts, i, ring, bn // 2,
             config.store_m_l1, config.swizzle_output),
        acts(sym_buffer.l2_acts, i, ring, bk, r_load_m, config.swizzle_acts),
        scales(sym_buffer.l2_acts_sf, sf_ring, i, r_sf_m, 32, 1),
        make_tma_weights_3d_desc(l2_weights[0], bk, bn, swizzle=config.swizzle_weights),
        scales(l2_weights[1], h, i, bn, 32,
               sym_buffer.num_experts // sym_buffer.group.size()),
    )
    if shared_count:
        shared_sf_tokens = sym_buffer.shared_l1_acts_sf.shape[0]
        shared = (
            acts(sym_buffer.shared_l1_acts, h,
                 sym_buffer.num_max_tokens_per_rank, bk, sh_load_m, config.swizzle_acts),
            scales(sym_buffer.shared_l1_acts_sf, shared_sf_tokens,
                   h, sh_sf_m, 32, 1),
            make_tma_weights_2d_desc(shared_l1_weights[0], bk, bn, swizzle=config.swizzle_weights),
            scales(shared_l1_weights[1], 2 * shared_i, h, bn,
                   shared_weight_gran_k, 1),
            acts(sym_buffer.shared_l2_acts, shared_i,
                 sym_buffer.num_max_tokens_per_rank, bn // 2,
                 config.store_m_l1, config.swizzle_output),
            acts(sym_buffer.shared_l2_acts, shared_i,
                 sym_buffer.num_max_tokens_per_rank, bk, sh_load_m, config.swizzle_acts),
            scales(sym_buffer.shared_l2_acts_sf,
                   sym_buffer.shared_l2_acts_sf.shape[0],
                   shared_i, sh_sf_m, 32, 1),
            make_tma_weights_2d_desc(shared_l2_weights[0], bk, bn, swizzle=config.swizzle_weights),
            scales(shared_l2_weights[1], h, shared_i, bn,
                   shared_weight_gran_k, 1),
        )
    else:
        # Supply routed maps in unused shared positions.
        shared = routed
    narrow = tuple(acts(t, inner, ring, bk, min(rows, r_load_m),
                        config.swizzle_acts)
                   for rows in (16, 24)
                   for t, inner in ((sym_buffer.l1_acts, h),
                                    (sym_buffer.l2_acts, i))) \
        if use_small_tile_path(shared_count, r_bm) else ()
    return GCTmaPlan(*routed, *shared, *narrow)

def _get_gc_moe_nvlink_barrier_timeout_secs() -> int:
    """Read the positive signed-decimal int32 barrier timeout."""
    name = 'GC_MOE_NVLINK_BARRIER_TIMEOUT_SECS'
    value = os.getenv(name)
    if value is None or value == '':
        return DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS
    if re.fullmatch(r"[ \t\n\v\f\r]*[+-]?[0-9]+", value, re.ASCII) is None:
        raise ValueError(f"Invalid {name}: {value}")
    try:
        seconds = int(value, 10)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: {value}") from exc
    if not 0 < seconds <= 2_147_483_647:
        raise ValueError(f"Invalid {name}: {value}")
    return seconds


def _routed_weight_linger(config, num_topk: int) -> bool:
    """Linger when the uniform-routing estimate gives an expert two or more m-blocks.

    The gate compares average tokens per expert against the tile, so skewed
    routing can leave some experts below one m-block and others above it.
    """
    tokens_per_expert = ceil_div(config.tokens * num_topk, config.local_experts)
    return tokens_per_expert >= 2 * config.block_m


def _compiler_identity(target: str) -> CompilerIdentity:
    return compiler_identity(target, GCMoERoleKernel.__call__,
                             Path(__file__).resolve().parents[2], 'gc_moe_role')


@dataclass
class _Prepared:
    maps: bytes
    binaries: tuple[RoleBinary, RoleBinary, RoleBinary]
    # Hold both payload and SF storage for every graph using these maps.
    keepalive: tuple = ()


# Lifetime owner of loaded weights used by TensorMaps and child/outer graphs.
# Entries remain alive; no cache clear may release in-flight graph resources.
_CACHE: dict[tuple, _Prepared] = {}
_BINARY_CACHE: dict[tuple, tuple[RoleBinary, RoleBinary, RoleBinary]] = {}

# Persistent cubin cache: compiling the role kernels costs minutes of
# single-threaded MLIR/LLVM work per process, and every torchrun rank used to
# redo it. The binary key already carries the full source/toolchain identity,
# so a content-addressed disk entry is exact: any source edit or toolchain
# change is a different key. Override the location with GC_MOE_CUBIN_CACHE.
_DISK_CACHE_MAGIC = b'gc-moe-cubin-v1\n'


def _disk_cache_dir() -> Path:
    override = os.environ.get('GC_MOE_CUBIN_CACHE')
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / '.cubin_cache'


def _disk_cache_key(key: tuple) -> str | None:
    try:
        import pickle
        return hashlib.sha256(pickle.dumps(key, protocol=4)).hexdigest()
    except Exception:
        return None


def _disk_cache_load(digest: str):
    try:
        path = _disk_cache_dir() / f'{digest}.bin'
        raw = path.read_bytes()
        if not raw.startswith(_DISK_CACHE_MAGIC):
            return None
        import pickle
        payload = pickle.loads(raw[len(_DISK_CACHE_MAGIC):])
        entries, stamps = payload
        binaries = []
        for role, cubin, smem_bytes, threads, grid in entries:
            if hashlib.sha256(cubin).hexdigest() != stamps[role]:
                return None
            binaries.append(RoleBinary(role, cubin, smem_bytes, threads, grid))
        return tuple(binaries)
    except Exception:
        return None


def _disk_cache_store(digest: str, binaries) -> None:
    try:
        import pickle
        entries = [(b.role, b.cubin, b.smem_bytes, b.threads, b.grid) for b in binaries]
        stamps = {b.role: hashlib.sha256(b.cubin).hexdigest() for b in binaries}
        raw = _DISK_CACHE_MAGIC + pickle.dumps((entries, stamps), protocol=4)
        directory = _disk_cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f'{digest}.bin'
        tmp = directory / f'{digest}.tmp.{os.getpid()}'
        tmp.write_bytes(raw)
        os.replace(tmp, target)
    except Exception:
        pass


def _get_or_compile_binaries(key: tuple, identity: CompilerIdentity,
                             target: str, compile_roles) -> tuple[RoleBinary, RoleBinary, RoleBinary]:
    """Publish a complete cubin set once, after compiler identity is stable."""
    with COMPILE_LOCK:
        binaries = _BINARY_CACHE.get(key)
        if binaries is None:
            digest = _disk_cache_key(key)
            if digest is not None:
                binaries = _disk_cache_load(digest)
            if binaries is None:
                binaries = tuple(compile_roles())
                if tuple(item.role for item in binaries) not in ((1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 4, 5)):
                    raise RuntimeError('GC role compilation did not produce all three roles (and the ECO plan)')
                if _compiler_identity(target) != identity:
                    raise RuntimeError('compiler identity changed while compiling role binaries')
                if digest is not None:
                    _disk_cache_store(digest, binaries)
            _BINARY_CACHE[key] = binaries
        return binaries


class _SymBufferValue(ctypes.Structure):
    """592-byte by-value symmetric peer-buffer launch argument."""
    _fields_ = (('base', ctypes.c_int64),
                ('offsets', ctypes.c_int64 * 72),
                ('rank_idx', ctypes.c_uint32))


def _sym_buffer_value(sym_buffer) -> _SymBufferValue:
    addresses = tuple(int(ptr) for ptr in sym_buffer.peer_addresses)
    rank = int(sym_buffer.rank_idx)
    if (not 1 <= len(addresses) <= 72 or not 0 <= rank < len(addresses) or
            any(ptr <= 0 or ptr >= 1 << 64 or ptr % 16 for ptr in addresses)):
        raise ValueError('invalid symmetric peer address set')
    base = int(sym_buffer.buffer.data_ptr())
    if addresses[rank] != base:
        raise ValueError('local symmetric buffer differs from rendezvous base')
    value = _SymBufferValue()
    value.base = base if base < 1 << 63 else base - (1 << 64)
    for i, address in enumerate(addresses):
        delta = address - base
        if not -(1 << 63) <= delta < (1 << 63):
            raise ValueError('symmetric peer offset exceeds signed int64')
        value.offsets[i] = delta
    value.rank_idx = rank
    if (ctypes.sizeof(value) != 592 or
            (_SymBufferValue.base.offset, _SymBufferValue.offsets.offset,
             _SymBufferValue.rank_idx.offset) != (0, 8, 584)):
        raise AssertionError('SymBuffer by-value ABI changed')
    return value


def _clean_cute_ptx(ptx: str) -> str:
    if ptx.endswith("\x00"):
        ptx = ptx[:-1]
    if "\x00" in ptx:
        raise RuntimeError('unexpected NUL inside CuTe PTX')
    return ptx


def _rewrite_value_formal(ptx: str, ordinal: int, value_bytes: int,
                          alignment: int, *, raw_param_address: bool = False) -> str:
    """Replace one audited 8B CuTe pointer formal with one value formal."""
    declaration = re.compile(
        r"(?m)^([ \t]*\.param[ \t]+\.align[ \t]+8[ \t]+\.b8[ \t]+)"
        rf"([A-Za-z0-9_.$]+_param_{ordinal})\[8\](,?)[ \t]*$")
    matches = list(declaration.finditer(ptx))
    if len(matches) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} changed")
    name = matches[0].group(2)
    uses = re.findall(r"(?<![A-Za-z0-9_.$])" + re.escape(name) +
                      r"(?![A-Za-z0-9_.$])", ptx)
    if len(uses) != 2:
        raise RuntimeError(f"CuTe value formal {ordinal} has unexpected uses")
    load = re.compile(
        r"(?m)^([ \t]*)ld\.param\.(?:u64|b64)[ \t]+(%rd[0-9]+),[ \t]*\[" +
        re.escape(name) + r"\];[ \t]*$")
    if len(list(load.finditer(ptx))) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} pointer load changed")
    ptx = declaration.sub(
        lambda m: re.sub(r"\.align[ \t]+8\b", f".align {alignment}",
                         m.group(1)) + f"{name}[{value_bytes}]{m.group(3)}",
        ptx, count=1)
    # The reference keeps by-value TensorMap addresses in param space across
    # task-phase selection. The peer value is accessed through a generic
    # address, so only the role2 maps use the raw form here.
    address_op = 'mov.b64' if raw_param_address else 'cvta.param::entry.u64'
    ptx = load.sub(
        lambda m: f"{m.group(1)}{address_op} {m.group(2)}, {name};",
        ptx, count=1)
    return ptx


def _convert_role2_map_uses(ptx: str, map_count: int) -> str:
    """Convert early prefetches and W1 output stores at PTX instruction uses.

    CuTe exposes map parameters as pointers. After the by-value formal rewrite
    those registers contain *param-space* addresses, as in the reference.
    Loader warps convert their two selected maps once per task before the K
    loop. This bridge converts only the earlier prefetches and the per-store
    W1 output map, which the reference also selects inside its elected store.
    Every conversion is scalar; no elected lane executes a warp collective.

    Fail closed on changes to CuTe's generated descriptor instruction forms.
    This bridge deliberately does not depend on PTX register IDs or labels.
    """
    map_ordinals = (4, *range(7, map_count + 6))
    raw_map_regs = []
    for ordinal in map_ordinals:
        raw = re.findall(
            r"(?m)^[ \t]*mov\.b64[ \t]+(%rd[0-9]+),[ \t]*"
            r"[A-Za-z0-9_.$]+_param_" + str(ordinal) + r";[ \t]*$", ptx)
        if len(raw) != 1:
            raise RuntimeError(f"role2 raw TensorMap {ordinal} changed")
        raw_map_regs.append(raw[0])
    if len(set(raw_map_regs)) != map_count:
        raise RuntimeError('role2 TensorMap address registers alias')

    register_decl = re.compile(
        r"(?m)^([ \t]*\.reg[ \t]+\.b64[ \t]+%rd<)([0-9]+)(>;[ \t]*)$")
    declarations = list(register_decl.finditer(ptx))
    if len(declarations) != 1:
        raise RuntimeError('role2 64-bit PTX register declaration changed')
    next_reg = int(declarations[0].group(2))
    prefetch = re.compile(
        r"(?m)^([ \t]*prefetch\.tensormap[ \t]+\[)(%rd[0-9]+)"
        r"(\];[ \t]*)$")
    g2s = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.tensor\.(?:2d|4d)\.cta_group::2"
        r"[^\n]*?\[[^\n]*?\],[ \t]*\[)(%rd[0-9]+)"
        r"(,[ \t]*\{[^\n]+)$")
    s2g = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.tensor\.2d\.global\.shared"
        r"[^\n]*?\[)(%rd[0-9]+)(,[ \t]*\{[^\n]+)$")
    prefetch_regs = [m.group(2) for m in prefetch.finditer(ptx)]
    if len(prefetch_regs) != map_count or set(prefetch_regs) != set(raw_map_regs):
        raise RuntimeError('role2 TensorMap prefetch set changed')
    tensor_op_count = len(re.findall(
        r"(?m)^[ \t]*cp\.async\.bulk\.tensor\.", ptx))
    g2s_count = len(list(g2s.finditer(ptx)))
    s2g_count = len(list(s2g.finditer(ptx)))
    if g2s_count != 16 or s2g_count < 1 or tensor_op_count != \
            g2s_count + s2g_count:
        raise RuntimeError('role2 TensorMap load/store PTX forms changed')
    selected_conversions = re.findall(
        r"(?m)^[ \t]*cvta\.param\.u64[ \t]+(%rd[0-9]+),[ \t]*"
        r"(%rd[0-9]+);[ \t]*$", ptx)
    loader_regs = {m.group(2) for m in g2s.finditer(ptx)}
    if (len(selected_conversions) != 4 or
            len(loader_regs) != 4 or
            loader_regs != {dst for dst, _ in selected_conversions} or
            len({src for _, src in selected_conversions}) != 4 or
            any(src in raw_map_regs for _, src in selected_conversions)):
        raise RuntimeError('role2 loader selected-map conversions changed')
    source_cvta_count = len(selected_conversions)

    def converted_use(match: re.Match[str]) -> str:
        nonlocal next_reg
        prefix, raw_addr, suffix = match.groups()
        generic = f"%rd{next_reg}"
        next_reg += 1
        indent = re.match(r"[ \t]*", prefix).group(0)
        return (f"{indent}cvta.param.u64 {generic}, {raw_addr};\n"
                f"{prefix}{generic}{suffix}")

    ptx = prefetch.sub(converted_use, ptx)
    ptx = s2g.sub(converted_use, ptx)
    ptx = register_decl.sub(
        lambda m: m.group(1) + str(next_reg) + m.group(3), ptx, count=1)
    if len(re.findall(r"\bcvta\.param\.u64\b", ptx)) != \
            source_cvta_count + map_count + s2g_count:
        raise RuntimeError('role2 TensorMap conversion count changed')
    return ptx


def _device_compile_target(device: torch.device) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise NotImplementedError('current three-role device path requires compute capability 10.0 or 10.3')
    return device_compile_target((major, minor))


def _entry_formals(ptx: str) -> list[str]:
    """Read only the launch ABI, excluding function and call-local params."""
    entries = list(re.finditer(
        r"(?m)^[ \t]*\.visible[ \t]+\.entry[ \t]+[A-Za-z0-9_.$]+\([ \t]*$",
        ptx))
    if len(entries) != 1:
        raise RuntimeError('CuTe kernel entry count changed')
    start = entries[0].end()
    closing = re.search(r"(?m)^\)[ \t]*$", ptx[start:])
    if closing is None:
        raise RuntimeError('CuTe kernel entry signature is unterminated')
    lines = [line for line in ptx[start:start + closing.start()].splitlines()
             if line.strip()]
    if not lines or any(re.fullmatch(r"[ \t]*\.param\b[^\n]*", line) is None
                        for line in lines):
        raise RuntimeError('CuTe kernel entry formals changed')
    return lines


def _order_role2_value_formals(ptx: str, map_count: int, eco: bool = False) -> str:
    """Keep ordinary scalars ahead of the configuration-selected value maps (ECO: plus a trailing scalar)."""
    formals = _entry_formals(ptx)
    if len(formals) != map_count + 6 + int(eco):
        raise RuntimeError('role2 value-formal count changed')
    for index, line in enumerate(formals):
        if re.search(r"\b[A-Za-z0-9_.$]+_param_" + str(index) +
                     r"(?:\[[0-9]+\])?,?[ \t]*$", line) is None:
            raise RuntimeError('role2 value-formal order changed')
    order = (0, 1, 2, 3, 5, 6, *((map_count + 6,) if eco else ()), 4, *range(7, map_count + 6))
    ordered = [formals[i].rstrip().rstrip(',') for i in order]
    original = '\n'.join(formals)
    if ptx.count(original) != 1:
        raise RuntimeError('role2 value-formal signature changed')
    return ptx.replace(original, ',\n'.join(ordered), 1)


def _assemble_role_value_params(ptx: str, role: int,
                                dump_dir: str, *, target: str,
                                use_small_tile_path: bool,
                                ptxas_options: tuple[str, ...] = PTXAS_OPTIONS,
                                eco: bool = False,
                                xorder: bool = False,
                                fused_plan_ptx: str = '') -> tuple[str, bytes, str]:
    """Build each role with relative peer value, plus role2's value maps.

    ECO: role1 has a static metadata pointer; roles 2/3 have a trailing single-copy slot count.
    The role2 scalar is reordered ahead of the value maps without changing their PTX parameter ordinals."""
    map_count = 22 if use_small_tile_path else 18
    ptx = _clean_cute_ptx(ptx)
    if ptx_target(ptx) != target:
        raise RuntimeError('CuTe generated a different device target')
    expected = {1: (('ptr', 'ptr', 'u32', 'u32', 'ptr', 'f32', 'f32') if (eco or xorder) else
                    ('ptr', 'ptr', 'u32', 'u32', 'f32', 'f32')),
                2: (('ptr', 'ptr', 'u32', 'u32', 'ptr', 'f32', 'f32') +
                    ('ptr',) * (map_count - 1)),
                3: ('ptr', 'ptr', 'u32', 'u32', 'ptr', 'ptr', 'ptr',
                    'f32', 'f32')}[role]
    if eco and role in (2, 3):
        expected += ('u32',)
    formals = _entry_formals(ptx)
    if len(formals) != len(expected):
        raise RuntimeError(f"role{role} CuTe parameter count changed")
    for index, (line, kind) in enumerate(zip(formals, expected)):
        form = (r"\.align[ \t]+8[ \t]+\.b8[ \t]+\S+_param_" +
                str(index) + r"\[8\]" if kind == 'ptr' else
                r"\." + kind + r"[ \t]+\S+_param_" + str(index))
        if re.search(form + r",?[ \t]*$", line) is None:
            raise RuntimeError(f"role{role} CuTe formal {index} changed")
    if 'cvta.to.param::entry.u64' not in ptx or 'ld.param.u64' not in ptx:
        raise RuntimeError(f"role{role} peer parameter load path is missing")
    ptx = _rewrite_value_formal(ptx, 1, 592, 8)
    if role == 2:
        for map_ordinal in (4, *range(7, map_count + 6)):
            ptx = _rewrite_value_formal(
                ptx, map_ordinal, 128, 128, raw_param_address=True)
        ptx = _convert_role2_map_uses(ptx, map_count)
        ptx = _order_role2_value_formals(ptx, map_count, eco)
    if fused_plan_ptx:
        smem_m = re.search(r'(?m)^\.extern[ \t]+\.shared\b[^\n]*\b([A-Za-z0-9_.$]+)\[\];', ptx)
        if smem_m is None:
            raise RuntimeError('role1 .extern .shared symbol missing for fused planner injection')
        smem_sym = smem_m.group(1)
        if smem_sym != '__dynamic_shmem__0':
            fused_plan_ptx = re.sub(r'\b__dynamic_shmem__0\b', smem_sym, fused_plan_ptx)
        call_pat = re.compile(
            r'//\s*ECO_FUSED_PLAN_CALL\s+(\S+)\s*,\s*(\S+)\s*,\s*(\S+)\s*,\s*(\S+)\s+END_ECO_FUSED_PLAN_CALL')
        matches = list(call_pat.finditer(ptx))
        if len(matches) != 1:
            raise RuntimeError(f'expected exactly 1 ECO_FUSED_PLAN_CALL marker in role1 PTX, got {len(matches)}')
        a0, a1, a2, a3 = matches[0].groups()
        call_asm = (
            '{\n'
            '  .param .b64 _ef_0; .param .b64 _ef_1;\n'
            '  .param .b32 _ef_2; .param .b32 _ef_3;\n'
            f'  st.param.b64 [_ef_0], {a0};\n'
            f'  st.param.b64 [_ef_1], {a1};\n'
            f'  st.param.b32 [_ef_2], {a2};\n'
            f'  st.param.b32 [_ef_3], {a3};\n'
            '  call.uni eco_plan_in_role1, (_ef_0, _ef_1, _ef_2, _ef_3);\n'
            '}'
        )
        ptx = ptx[:matches[0].start()] + call_asm + ptx[matches[0].end():]
        entry_m = re.search(r'(?m)^\.visible[ \t]+\.entry\b', ptx)
        if entry_m is None:
            raise RuntimeError('role1 .visible .entry missing for fused planner injection')
        ptx = ptx[:entry_m.start()] + fused_plan_ptx + '\n\n' + ptx[entry_m.start():]
        ptxas_options = (*ptxas_options, '--maxrregcount=80')
    return assemble_ptx(ptx, dump_dir, f"role{role}_value_params",
                                target=target, ptxas_options=ptxas_options)


def _capture_key(config, sym_buffer, green_context, y, l1_weights, l2_weights,
                 shared_l1_weights, shared_l2_weights, stats,
                 nvlink_timeout_secs: int, routed_weight_linger: bool,
                 self_route_on: bool,
                 role_resources: tuple,
                 combine_resources: tuple, compiler_identity: CompilerIdentity) -> tuple:
    status, cuda_context = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot query CUDA context: {status}")
    layout = sym_buffer.layout
    weights = (*l1_weights, *l2_weights,
               *(shared_l1_weights or ()), *(shared_l2_weights or ()))
    return (int(cuda_context), compiler_identity, green_context.dispatch_sms,
            green_context.compute_sms,
            sym_buffer.buffer.data_ptr(),
            tuple(sym_buffer.peer_addresses), sym_buffer.rank_idx,
            sym_buffer.group.size(), sym_buffer.num_experts,
            sym_buffer.num_max_tokens_per_rank,
            config.tokens, config.block_m, config.shared_block_m,
            config.hidden, config.intermediate,
            config.local_experts, config.shared_experts,
            config.shared_weight_gran_k, config.clamp != inf,
            config.fast_math, sym_buffer.num_topk,
            nvlink_timeout_secs,
            routed_weight_linger,
            stats is not None,
            self_route_on,
            role_resources, combine_resources,
            layout.nbytes, layout.ring_tokens, layout.sf_ring_tokens,
            _tensor_metadata(y),
            _tensor_metadata(stats) if stats is not None else None,
            *(item for tensor in weights
              for item in (tensor.data_ptr(), tuple(tensor.shape),
                           tuple(tensor.stride()), str(tensor.dtype))))


def _tensor_metadata(tensor: torch.Tensor) -> tuple:
    return (tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def _binary_key(compiler_identity: CompilerIdentity, role_kernels: tuple,
                role_resources: tuple, combine_resources: tuple,
                sym_buffer, y: torch.Tensor, weights: tuple,
                stats: torch.Tensor | None) -> tuple:
    """Identify code generation without retaining any live CUDA address.

    Every role kernel attribute is included so new constexpr or derived layout
    fields cannot silently reuse an older cubin. Tensor metadata covers the
    CuTe compile argument types; actual addresses remain in _capture_key.
    """
    key = (compiler_identity,
           tuple(tuple(sorted(vars(kernel).items())) for kernel in role_kernels),
           role_resources, combine_resources,
           sym_buffer.layout.nbytes,
           _tensor_metadata(sym_buffer.buffer), _tensor_metadata(y),
           tuple(_tensor_metadata(tensor) for tensor in weights),
           _tensor_metadata(stats) if stats is not None else None)
    return key


def _check_supported(config, sym_buffer) -> None:
    if (not 1 <= sym_buffer.group.size() <= MAX_RANKS or
            not 1 <= config.local_experts <= 512 or
            sym_buffer.group.size() * config.local_experts > 2048 or
            not 0 < sym_buffer.num_topk or
            sym_buffer.num_topk + bool(config.shared_experts) > 32 or
            config.shared_experts < 0):
        raise NotImplementedError('current CuTe device path needs 1..512 experts/rank, <=2048 total experts, topk>=1 and topk+shared slot<=32')
    if (config.hidden <= 0 or config.intermediate <= 0 or
            config.hidden % 256 != 0 or config.intermediate % 128 != 0 or
            (2 * config.intermediate) // 128 > 64 or
            config.block_m not in (16, 32, 64, 96, 128, 192, 240) or
            config.shared_block_m not in (16, 32, 64, 96, 128, 192, 240) or
            config.tokens < 0):
        raise NotImplementedError('current CuTe device math slice needs 2CTA H/I geometry, <=64 W1 N blocks, supported BM and nonnegative T')


def _check_ring_capacity(config, sym_buffer, compute_sms: int) -> None:
    """Recheck the full-device ring against the actual Green compute partition."""
    layout = sym_buffer.layout
    block_m = config.block_m
    if layout.ring_tokens % block_m:
        raise ValueError('GC ring capacity must contain whole M blocks')
    max_routed = (sym_buffer.num_max_tokens_per_rank * sym_buffer.group.size() *
                  min(sym_buffer.num_topk, config.local_experts))
    max_pool_blocks = ceil_div(max_routed, block_m) + config.local_experts
    live_blocks = num_max_live_pool_blocks(
        max_pool_blocks, compute_sms, config.hidden, config.intermediate)
    ring_blocks = layout.ring_tokens // block_m
    if live_blocks > ring_blocks:
        raise ValueError('GC ring capacity is insufficient for Green compute SMs')
    if layout.sf_ring_tokens < ring_blocks * align(block_m, 128):
        raise ValueError('GC SF ring capacity is insufficient for block M')


_ECO_PEER_TABLES: dict = {}


def prepare_role_binaries(config, y: torch.Tensor,
                          l1_weights: tuple[torch.Tensor, torch.Tensor],
                          l2_weights: tuple[torch.Tensor, torch.Tensor],
                          sym_buffer, shared_l1_weights=None,
                          shared_l2_weights=None, stats=None,
                          context=None, eco_meta=None, eco_state=None,
                          eco_logical_experts: int = 0,
                          eplb_meta=None, eplb_logical_experts: int = 0):
    """Encode live maps once per pointer set and compile each role once/shape.

    ECO (`eco_meta`: the layer's int32 EcoMeta, `eco_state`: optional u16 [P + E] warm-plan state): a fourth
    role plans on its own Green partition, `topk_idx` holds logical experts."""
    _check_supported(config, sym_buffer)
    small_tile_path = use_small_tile_path(config.shared_experts, config.block_m)
    map_count = 22 if small_tile_path else 18
    if config.shared_experts != sym_buffer.num_shared_experts:
        raise ValueError('configuration and symmetric-buffer shared experts disagree')
    eco = eco_meta is not None
    eco_logical = 0
    eco_is_lean = False
    if eco:
        if eco_meta.dtype != torch.int32 or not eco_meta.is_cuda or not eco_meta.is_contiguous():
            raise ValueError('ECO metadata must be a contiguous CUDA int32 tensor')
        if not sym_buffer.layout.eco:
            raise ValueError('ECO needs a symmetric buffer created with eco=True (same shared expert count)')
        eco_logical = int(eco_logical_experts)
        if eco_logical <= 0 or eco_logical % 2:
            raise ValueError('ECO needs the (even) logical expert count')
        if eco_state is not None and (eco_state.dtype != torch.int16 or
                                      eco_state.numel() != sym_buffer.num_experts + eco_logical):
            raise ValueError('ECO state must be int16 [physical + logical experts]')
        eco_dispatch_meta, eco_fixed_by_rank, eco_is_lean = _eco_dispatch_meta(
            eco_meta, eco_logical, sym_buffer.num_experts, sym_buffer.group.size())
    eplb = eplb_meta is not None
    eplb_logical = int(eplb_logical_experts) if eplb else 0
    if eplb:
        if eco:
            raise ValueError('eplb_meta and eco_meta are mutually exclusive')
        exp_words = eplb_logical + (sym_buffer.num_experts + 1) // 2
        if (eplb_logical <= 0 or eplb_meta.dtype != torch.int32 or
                not eplb_meta.is_cuda or not eplb_meta.is_contiguous() or
                eplb_meta.numel() != exp_words):
            raise ValueError(f'eplb_meta must be contiguous CUDA int32[{exp_words}]')
    if context is None:
        context = get_context(num_ranks=sym_buffer.group.size())
    from ...layout.gc_moe import ECO_MAX_ROUTES as _max_routes
    eco_combine_exact = 2 if (eco and sym_buffer.num_max_tokens_per_rank * sym_buffer.num_topk <= _max_routes) else 0
    dispatch_sms = context.dispatch_sms
    # Single-switch ECO: enabling `eco` automatically activates self-route and all fused ECO optimizations.
    self_route_on = True if eco else (os.environ.get('GC_MOE_SELF_ROUTE', '0') == '1')
    role_configs = tuple(get_role_config(role, config.block_m,
                                         sym_buffer.num_experts,
                                         config.hidden,
                                         local_experts=config.local_experts,
                                         self_route=self_route_on,
                                         shared_block_m=config.shared_block_m if role == 2 else None)
                         for role in (1, 2, 3))
    eco_fused_plan = bool(
        eco and self_route_on and
        dispatch_sms >= 2 and role_configs[0].routing_warps * 32 >= 576 and
        role_configs[0].routing_warps * role_configs[0].pull_stages * role_configs[0].pull_bytes >= 100000)
    compute_sms = (context.compute_sms if eco_fused_plan else context.compute_sms - 2) if eco else context.compute_sms
    device = sym_buffer.buffer.device
    weight_pairs = (l1_weights, l2_weights)
    if shared_l1_weights is not None:
        weight_pairs += (shared_l1_weights, shared_l2_weights)
    weights = tuple(tensor for pair in weight_pairs for tensor in pair)
    tensors = (y, *weights, *((stats,) if stats is not None else ()))
    if (device.type != 'cuda' or torch.cuda.current_device() != device.index or
            int(context.device) != device.index or any(tensor.device != device for tensor in tensors)):
        raise ValueError('role tensors and Green contexts must use the current CUDA device')
    _check_ring_capacity(config, sym_buffer, compute_sms)
    compiler_target = _device_compile_target(sym_buffer.buffer.device)
    compiler_identity = _compiler_identity(compiler_target)
    nvlink_timeout_secs = _get_gc_moe_nvlink_barrier_timeout_secs()
    routed_weight_linger = _routed_weight_linger(config, sym_buffer.num_topk)
    role_resources = tuple((item.num_stages, item.dynamic_smem, item.threads)
                           for item in role_configs)
    role3_config = role_configs[2]
    role3_layout = role3_config.shared_layout
    combine_reusable_bytes = role3_layout.reusable_bytes
    if role3_layout.field_end > role3_config.dynamic_smem:
        raise ValueError('role3 shared storage exceeds its launch allocation')
    combine_geometry = get_combine_geometry(
        config.hidden, sym_buffer.num_topk +
        (1 if sym_buffer.num_shared_experts else 0),
        combine_reusable_bytes, role3_config.dynamic_smem)
    combine_chunks, combine_chunk_bytes, _ = combine_geometry
    combine_resources = (combine_reusable_bytes, combine_chunks, combine_chunk_bytes)
    layout = sym_buffer.layout
    eco_plan_grid = (0 if eco_fused_plan else 1) if eco else 0
    eco_plan_args = (
        sym_buffer.num_experts, sym_buffer.group.size(), eco_logical,
        layout.eco_base, layout.views['topk_idx'].offset, sym_buffer.num_topk,
        sym_buffer.num_max_tokens_per_rank,
        eco_unit_config(sym_buffer.group.size(), config.block_m,
                        sym_buffer.num_experts - eco_logical, config.tokens),
    ) if eco else None
    eco_local_rep = bool(
        eco_fused_plan and config.tokens * sym_buffer.num_topk <= 128 and
        config.local_experts <= 12)
    eco_plan_kwargs = dict(
        arch=compiler_target if eco_fused_plan else compiler_target[:-1] + 'a',
        dispatch_sms=dispatch_sms,
        dispatch_warps=role_configs[0].routing_warps,
        lean_only=bool(eco_fused_plan and eco_is_lean and sym_buffer.group.size() <= 32),
        local_rep=eco_local_rep,
    ) if eco else None
    eco_plan_key = eco_plan_cache_key(*eco_plan_args, **eco_plan_kwargs) if eco else ''
    key = _capture_key(config, sym_buffer, context, y, l1_weights, l2_weights,
                       shared_l1_weights, shared_l2_weights, stats,
                       nvlink_timeout_secs, routed_weight_linger, self_route_on,
                       role_resources, combine_resources,
                       compiler_identity) + ((eco_logical, eco_combine_exact,
                                              eco_fused_plan, eco_plan_grid, eco_plan_key) if eco else ()) + (
                                                 (eplb_logical,) if eplb else ())
    prepared = _CACHE.get(key)
    if prepared is None:
        with COMPILE_LOCK:
            prepared = _CACHE.get(key)
            if prepared is None:
                tma_plan = build_gc_tma_plan(role_configs[1], sym_buffer,
                                             l1_weights, l2_weights,
                                             shared_l1_weights, shared_l2_weights,
                                             config.shared_weight_gran_k,
                                             routed_block_m=config.block_m,
                                             shared_block_m=config.shared_block_m)
                payloads = []
                for i, spec in enumerate(tma_plan.ordered()):
                    descriptor = spec.encode()
                    payload = ctypes.string_at(descriptor.getPtr(), 128)
                    if len(payload) != 128:
                        raise RuntimeError(f"TensorMap {i} is not 128 bytes")
                    payloads.append(payload)
                if len(payloads) != map_count:
                    raise RuntimeError('GC role2 TensorMap count disagrees with its configuration')
                maps = b"".join(payloads)
                role_kernels = []
                for index, role in enumerate((1, 2, 3)):
                    role_kernel = GCMoERoleKernel(
                        role, dispatch_sms, compute_sms,
                        config.block_m, config.hidden, config.intermediate,
                        config.tokens, sym_buffer.group.size(), config.local_experts,
                        config.shared_experts,
                        sym_buffer.num_max_tokens_per_rank,
                        finalize_output=role == 3,
                        ring_tokens=layout.ring_tokens,
                        sf_ring_tokens=layout.sf_ring_tokens,
                        topk=sym_buffer.num_topk,
                        shared_weight_gran_k=config.shared_weight_gran_k,
                        activation_clamp=0.0 if config.clamp != inf else inf,
                        fast_math=config.fast_math,
                        has_stats=stats is not None,
                        nvlink_timeout_secs=nvlink_timeout_secs,
                        routed_weight_linger=routed_weight_linger,
                        role_config=role_configs[index],
                        combine_geometry=combine_geometry if role == 3 else None,
                        eco_logical_experts=eco_logical,
                        eplb_logical_experts=eplb_logical if role in (1, 3) else 0,
                        eco_fused_plan=eco_fused_plan,
                        self_route=self_route_on,
                        shared_block_m=config.shared_block_m)
                    role_kernels.append(role_kernel)
                binary_key = _binary_key(
                    compiler_identity, tuple(role_kernels), role_resources,
                    combine_resources, sym_buffer, y, weights, stats) + (
                    eco_fused_plan, eco_plan_grid, eco_plan_key)
                def compile_roles():
                    if eco_fused_plan and eco_local_rep != role_kernels[0].eco_local_rep_idx:
                        raise RuntimeError('ECO local_rep flag disagreed between planner PTX and Role 1 kernel')
                    fused_smem_off = role_configs[0].shared_layout.pull
                    fused_ptx = (compile_eco_plan_ptx(
                                     *eco_plan_args, **eco_plan_kwargs,
                                     smem_off=fused_smem_off)
                                 if eco_fused_plan else '')
                    signal_view = from_dlpack(sym_buffer.buffer.view(torch.int32))
                    peer_view = from_dlpack(sym_buffer.buffer.view(torch.int64).flatten()[:74])
                    map_storage = sym_buffer.buffer.view(torch.uint8).flatten()
                    map_views = tuple(from_dlpack(map_storage[i * 128:(i + 1) * 128])
                                      for i in range(map_count))
                    role3_map_view = from_dlpack(map_storage[:2304])
                    eco_meta_view = from_dlpack(eco_dispatch_meta) if eco else None
                    eplb_meta_view = from_dlpack(eplb_meta) if eplb else None
                    y_view = from_dlpack(y)
                    stats_view = from_dlpack(stats) if stats is not None else signal_view
                    rank_view, token_view = Uint32(0), Uint32(0)
                    clamp_view, alpha_view = Float32(0.0), Float32(1.0)
                    fixed_view = Uint32(0) if eco else None
                    compiled_binaries = []
                    for index, (role, role_kernel) in enumerate(zip((1, 2, 3), role_kernels)):
                        compile_args = ((signal_view, peer_view, rank_view, token_view,
                                         map_views[0], None, None,
                                         clamp_view, alpha_view, *map_views[1:])
                                        if role == 2 else
                                        (signal_view, peer_view, rank_view, token_view,
                                         eco_meta_view if eco else (eplb_meta_view if eplb else role3_map_view),
                                         y_view, stats_view,
                                         clamp_view, alpha_view)
                                        if role == 3 else
                                        (signal_view, peer_view, rank_view, token_view,
                                         eco_meta_view if eco else eplb_meta_view,
                                         None, None,
                                         clamp_view, alpha_view))
                        if eco and role == 2:
                            compile_args += (None,) * (22 - map_count) + (fixed_view,)
                        elif eco and role == 3:
                            compile_args += (None,) * 21 + (fixed_view,)
                        cubin = compile_kernel(
                            role_kernel, compile_args, compiler_identity,
                            lambda ptx, dump_dir, _fp=(fused_ptx if role == 1 else ''): _assemble_role_value_params(
                                ptx, role, dump_dir, target=compiler_target,
                                use_small_tile_path=small_tile_path,
                                ptxas_options=compiler_identity.ptxas_options,
                                eco=eco, xorder=eplb and role == 1,
                                fused_plan_ptx=_fp))
                        role_config = role_configs[index]
                        compiled_binaries.append(RoleBinary(
                            role, cubin, role_config.dynamic_smem,
                            role_config.threads,
                            dispatch_sms if role == 1 else
                            compute_sms if role == 2 else
                            role_kernel.finalize_sms))
                    if eco and not eco_fused_plan:
                        compiled_binaries.append(RoleBinary(
                            ECO_PLAN_ROLE,
                            compile_eco_plan(*eco_plan_args, **eco_plan_kwargs),
                            0,
                            ECO_UNIT_THREADS,
                            eco_plan_grid))
                    return compiled_binaries

                binaries = _get_or_compile_binaries(
                    binary_key, compiler_identity, compiler_target, compile_roles)
                prepared = _Prepared(maps, binaries, weights)
                if _compiler_identity(compiler_target) != compiler_identity:
                    raise RuntimeError('compiler identity changed while preparing role binaries')
                _CACHE[key] = prepared
    if len(prepared.maps) != map_count * 128:
        raise RuntimeError('cached TensorMap payload disagrees with its configuration')
    signal_arg = ctypes.c_void_p(sym_buffer.buffer.data_ptr())
    peer_arg = _sym_buffer_value(sym_buffer)
    rank_arg = ctypes.c_uint32(sym_buffer.rank_idx)
    token_arg = ctypes.c_uint32(config.tokens)
    clamp_arg = ctypes.c_float(config.clamp)
    alpha_arg = ctypes.c_float(config.alpha)
    map_args = tuple((ctypes.c_uint8 * 128).from_buffer_copy(
        prepared.maps[i * 128:(i + 1) * 128]) for i in range(map_count))
    role3_map_arg = (ctypes.c_void_p(eco_dispatch_meta.data_ptr()) if eco else
                     ctypes.c_void_p(eplb_meta.data_ptr()) if eplb else
                     ctypes.c_void_p(sym_buffer.buffer.data_ptr()))
    y_arg = ctypes.c_void_p(y.data_ptr())
    stats_arg = ctypes.c_void_p(stats.data_ptr() if stats is not None else
                               sym_buffer.buffer.data_ptr())
    fixed_args = (ctypes.c_uint32(eco_fixed_by_rank[sym_buffer.rank_idx]),) if eco else ()
    if eco:
        role1_args = (signal_arg, peer_arg, rank_arg, token_arg,
                      ctypes.c_void_p(eco_dispatch_meta.data_ptr()), clamp_arg, alpha_arg)
    elif eplb:
        role1_args = (signal_arg, peer_arg, rank_arg, token_arg,
                      ctypes.c_void_p(eplb_meta.data_ptr()), clamp_arg, alpha_arg)
    else:
        role1_args = (signal_arg, peer_arg, rank_arg, token_arg, clamp_arg, alpha_arg)
    arguments = (role1_args,
                 (signal_arg, peer_arg, rank_arg, token_arg,
                  clamp_arg, alpha_arg, *fixed_args, *map_args),
                 (signal_arg, peer_arg, rank_arg, token_arg, role3_map_arg,
                  y_arg, stats_arg, clamp_arg, alpha_arg, *fixed_args))
    if eco and not eco_fused_plan:
        key = (sym_buffer.buffer.device.index, tuple(sym_buffer.peer_addresses))
        peers = _ECO_PEER_TABLES.get(key)
        if peers is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('run ECO GC MoE once outside graph capture first')
            peers = _ECO_PEER_TABLES[key] = torch.tensor(key[1], dtype=torch.int64, device=sym_buffer.buffer.device)
        arguments += ((ctypes.c_void_p(eco_dispatch_meta.data_ptr()), ctypes.c_void_p(sym_buffer.buffer.data_ptr()),
                       ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(peers.data_ptr()),
                       ctypes.c_uint32(sym_buffer.rank_idx), ctypes.c_uint32(config.tokens)),)
    return list(prepared.binaries), arguments

_ECO_DISPATCH_METAS = {}


def _eco_dispatch_meta(eco_meta: torch.Tensor, num_logical: int, num_physical: int,
                       num_ranks: int) -> tuple[torch.Tensor, tuple[int, ...], bool]:
    """Fixed-size dispatch metadata and each rank's static single-copy prefix.

    Keep only the EcoMeta header/copies/phy2log/num_fixed prefix, followed by one word per physical slot.
    The planner receives the original metadata, whose variable-length unit section must not specialize role1.
    Retain the source tensor to prevent allocator pointer reuse from hitting an unrelated cached placement.
    A placement must stay immutable while a graph using it can replay: changing it requires preparing the
    derived table again and recapturing the graph's by-value single-copy slot counts.
    """
    version = None if eco_meta.is_inference() else eco_meta._version
    key = (eco_meta.device, eco_meta.data_ptr(), eco_meta.numel(), version,
           num_logical, num_physical, num_ranks)
    cached = _ECO_DISPATCH_METAS.get(key)
    if cached is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('run ECO GC MoE once outside graph capture first')
        meta = eco_meta.cpu()
        phy2log = meta[16 + num_logical * 16:16 + num_logical * 16 + num_physical].to(torch.int64)
        fixed_offset = 16 + num_logical * 16 + num_physical
        prefix_words = fixed_offset + num_ranks
        fixed = tuple(int(x) for x in meta[fixed_offset:prefix_words].tolist())
        if len(fixed) != num_ranks or any(not 0 <= x <= num_physical // num_ranks for x in fixed):
            raise ValueError('invalid ECO single-copy slot prefixes')
        local = num_physical // num_ranks
        # Only single-copy slots receive routing-time count pushes. The plan kernel materializes
        # replica slots' per-source counts into their native receive-count rows, so the pull path
        # reads every slot identically; passive copies have zero quota and need no count publication.
        info = [int(expert) | ((1 << 31) if slot % local < fixed[slot // local] else 0)
                for slot, expert in enumerate(phy2log.tolist())]
        tail = torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in info], dtype=torch.int32)
        copy_count = [0] * num_logical
        for expert in phy2log.tolist():
            copy_count[int(expert)] += 1
        replica_id = [0] * num_logical
        replica_count = 0
        for expert, count in enumerate(copy_count):
            if count > 1:
                replica_count += 1
                replica_id[expert] = replica_count
        rep = torch.tensor(replica_id + [replica_count], dtype=torch.int32)
        copy_mask = []
        for expert in range(num_logical):
            mask = 0
            base = 16 + expert * 16
            for word_index in range(16):
                word = int(meta[base + word_index])
                for shift in (0, 16):
                    copy_slot = (word >> shift) & 0xffff
                    if copy_slot < 0x8000 and copy_slot < num_physical:
                        mask |= 1 << (copy_slot // local)
            copy_mask.append(mask)
        if num_ranks <= 32:
            masks = torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in copy_mask], dtype=torch.int32)
        else:
            masks64 = []
            for m64 in copy_mask:
                lo = m64 & 0xffffffff
                hi = (m64 >> 32) & 0xffffffff
                masks64.append(lo - (1 << 32) if lo >= (1 << 31) else lo)
                masks64.append(hi - (1 << 32) if hi >= (1 << 31) else hi)
            masks = torch.tensor(masks64, dtype=torch.int32)
        # Contiguous packed `uint16[E]` (`E//2` int32 words = 768B = 6 cache lines!) of `(canon_slot | repbit15)`
        # so Role 1 stages `copies_pk` in 6 coalesced cache lines instead of 192 stride-64B cold HBM misses!
        pk16 = []
        for e2 in range(0, num_logical, 2):
            w0 = int(meta[16 + e2 * 16])
            c0 = (w0 & 0xffff) | (0x8000 if ((w0 >> 16) & 0xffff) < 0x8000 else 0)
            w1 = int(meta[16 + (e2 + 1) * 16])
            c1 = (w1 & 0xffff) | (0x8000 if ((w1 >> 16) & 0xffff) < 0x8000 else 0)
            v32 = c0 | (c1 << 16)
            pk16.append(v32 - (1 << 32) if v32 >= (1 << 31) else v32)
        pk16_t = torch.tensor(pk16, dtype=torch.int32)
        # Compact hot-head layout (~3.5-5.5 KB contiguous for ECO_LEAN + Role 1 + Role 3):
        #   [header:16 | canon_pk16:E/2 | phy2log:P | num_fixed:R | copymask:(R<=32?E:2E) | pad4 | lean_table]
        # Followed by cold fallback tail: [copies:E*16 | slot_info:P | repid:E+1 | pad4 | unit_pad:8192].
        header_t = meta[:16].clone()
        copies_t = meta[16:16 + num_logical * 16]
        phy2log_t = meta[16 + num_logical * 16:fixed_offset]
        num_fixed_t = meta[fixed_offset:prefix_words]
        uoff0 = int(meta[15].item())
        lean_words = 128 if num_ranks <= 32 else 224
        lean_buf = torch.zeros(lean_words, dtype=torch.int32)
        header_t[13] = 0
        if 0 < uoff0 < meta.numel():
            usec_cpu = meta[uoff0:]
            if usec_cpu.numel() >= 4:
                lh = int(usec_cpu[3].item()) & 0xffffffff
                l_off = lh & 0xffff
                l_krep = (lh >> 16) & 0xffff
                if l_krep > 0 and l_off + lean_words <= usec_cpu.numel():
                    lean_buf.copy_(usec_cpu[l_off:l_off + lean_words])
                    header_t[13] = l_krep
        hot_pre = torch.cat([header_t, pk16_t, phy2log_t, num_fixed_t, masks])
        lean_pad = (-hot_pre.numel()) % 4
        cold_pre = torch.cat([
            hot_pre,
            torch.zeros(lean_pad, dtype=torch.int32),
            lean_buf,
            copies_t, tail, rep,
        ])
        unit_pad_words = 8192
        pad_align = (-cold_pre.numel()) % 4
        uoff_new = cold_pre.numel() + pad_align
        unit_pad = torch.zeros(pad_align + unit_pad_words, dtype=torch.int32)
        if 0 < uoff0 < meta.numel():
            usec_cpu = meta[uoff0:]
            if usec_cpu.numel() > unit_pad_words:
                raise ValueError('ECO unit section exceeds fixed fused-metadata pad')
            unit_pad[pad_align:pad_align + usec_cpu.numel()].copy_(usec_cpu)
            cold_pre[15] = uoff_new
        dispatch_meta = torch.cat([cold_pre, unit_pad]).to(device=eco_meta.device, dtype=torch.int32).contiguous()
        is_lean = bool(int(header_t[13].item()) > 0)
        cached = _ECO_DISPATCH_METAS[key] = (eco_meta, dispatch_meta, fixed, is_lean)
    return cached[1], cached[2], cached[3]


def launch_gc_moe(config, y, l1_weights, l2_weights, sym_buffer,
                  shared_l1_weights, shared_l2_weights, stats,
                  eco_meta=None, eco_state=None, eco_logical_experts: int = 0,
                  eplb_meta=None, eplb_logical_experts: int = 0) -> None:
    context = get_context(num_ranks=sym_buffer.group.size())
    binaries, arguments = prepare_role_binaries(
        config, y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights, stats, context,
        eco_meta=eco_meta, eco_state=eco_state, eco_logical_experts=eco_logical_experts,
        eplb_meta=eplb_meta, eplb_logical_experts=eplb_logical_experts)
    context.launch(binaries, arguments)
