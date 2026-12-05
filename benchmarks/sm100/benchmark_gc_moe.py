"""
Multi-GPU decode benchmark comparing GC MoE with Mega MoE.

Decode captures one operator call in an outer CUDA graph and replays it
inner_iters times per event window. A zero graph cutoff selects eager timing.
The GC operator uses an internal three-node graph in both modes. Event times
include any CPU submission gaps; no launch-overhead subtraction is applied.
Inputs are staged once before timing. Both operators use the same warmup,
L2 flush, rank barriers and iteration counts.

Throughput uses actual routes and a common slowest-rank latency per operator.
HBM is a weight+scale working-set MODEL; NVLink is useful assignment payload,
not physical traffic or single-link bandwidth. See throughput_metrics in JSON.

Usage: /opt/conda310/bin/python -m torch.distributed.run --nproc_per_node=8 \
    benchmarks/sm100/benchmark_gc_moe.py
"""

import argparse
import ctypes
from functools import lru_cache
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Optional

_REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.distributed as dist

# Host configuration printing inside an eager timing window adds I/O latency.
os.environ["DG_PRINT_CONFIGS"] = "0"
try:
    import deep_gemm
    from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
except ImportError:
    deep_gemm = None
    per_token_cast_to_fp4 = per_token_cast_to_fp8 = None
import gc_moe
assert Path(gc_moe.__file__).resolve().is_relative_to(Path(_REPO_ROOT).resolve()), gc_moe.__file__


DEFAULT_TOKENS_PER_RANK: List[int] = [
    1, 2, 4, 8, 16, 32, 64, 128, 256,
]
FP4_BLOCK = 32

_L2_FLUSH_BUF: Optional[torch.Tensor] = None


def _flush_l2(device: torch.device) -> None:
    global _L2_FLUSH_BUF
    if _L2_FLUSH_BUF is None or _L2_FLUSH_BUF.device != device:
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        _L2_FLUSH_BUF = torch.empty(max(l2_bytes * 2, 256 * 1024 * 1024),
                                    dtype=torch.int8, device=device)
    _L2_FLUSH_BUF.zero_()


def _bench_gpu_time_ms(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    inner_iters: int,
    device: torch.device,
    barrier_fn: Optional[Callable[[], None]] = None,
    inter_iter_sleep_s: float = 0.005,
) -> Dict[str, float]:
    """Event-window latency per eager call, including CPU submission gaps."""
    if inner_iters < 1:
        raise ValueError("inner_iters must be >= 1")

    for _ in range(warmup):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        for _ in range(inner_iters):
            fn()
    torch.cuda.synchronize(device)

    tp_out = os.environ.get('GC_TP')
    if tp_out:
        import torch.profiler as tprof
        with tprof.profile(activities=[tprof.ProfilerActivity.CPU, tprof.ProfilerActivity.CUDA]) as prof:
            if os.environ.get('GC_TP_EAGER') == '1':
                fn()
            else:
                g.replay()
            torch.cuda.synchronize(device)
        if dist.get_rank() < int(os.environ.get('GC_TP_NRANK', '4')):
            prof.export_chrome_trace(f"{tp_out}_rank{dist.get_rank()}.json.gz")
        if barrier_fn is not None:
            barrier_fn()

    times = []
    for _ in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end) / inner_iters)

    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "windows_ms": arr.tolist(),
    }


def _bench_cuda_graph_ms(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    inner_iters: int,
    device: torch.device,
    barrier_fn: Optional[Callable[[], None]] = None,
    inter_iter_sleep_s: float = 0.005,
    window_fn: Optional[Callable[[int], None]] = None,
) -> Dict[str, float]:
    """Capture one call, time inner_iters replays, and divide the event time."""
    if inner_iters < 1:
        raise ValueError("inner_iters must be >= 1")

    # JIT-warm the kernel before capture; stream capture forbids any
    # host-side work (NVRTC compile, allocator growth, ...).
    for _ in range(3):
        fn()
    torch.cuda.synchronize(device)

    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(g, stream=capture_stream):
            fn()
    torch.cuda.current_stream(device).wait_stream(capture_stream)
    torch.cuda.synchronize(device)

    for _ in range(warmup):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        for _ in range(inner_iters):
            g.replay()
    torch.cuda.synchronize(device)

    tp_out = os.environ.get('GC_TP')
    if tp_out:
        import torch.profiler as tprof
        with tprof.profile(activities=[tprof.ProfilerActivity.CPU, tprof.ProfilerActivity.CUDA]) as prof:
            if os.environ.get('GC_TP_EAGER') == '1':
                fn()
            else:
                g.replay()
            torch.cuda.synchronize(device)
        if dist.get_rank() < int(os.environ.get('GC_TP_NRANK', '4')):
            prof.export_chrome_trace(f"{tp_out}_rank{dist.get_rank()}.json.gz")
        if barrier_fn is not None:
            barrier_fn()

    times = []
    for _ in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        _flush_l2(device)
        torch.cuda.synchronize(device)
        time.sleep(inter_iter_sleep_s)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iters):
            g.replay()
        end.record()
        torch.cuda.synchronize(device)
        times.append(start.elapsed_time(end) / inner_iters)
        if window_fn is not None:
            window_fn(len(times) - 1)

    # Release the captured graph before the next sweep point reuses the
    # backing buffers.
    del g
    arr = np.asarray(times, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "windows_ms": arr.tolist(),
    }


def _weight_storage(weights, local_experts=None):
    """Read tensor metadata only; count both layers' numel() * element_size().

    Routed payloads and scales have an equal-size leading expert axis in both
    transforms. Check that each expert occupies its own dense storage slab
    before dividing bytes. Shared tensors contain all shared experts together.
    Tensor-visible packing/padding is included; allocator slack is excluded.
    """
    if len(weights) != 2 or any(len(pair) != 2 for pair in weights):
        raise ValueError("expected two (payload, scale) weight pairs")
    layers = []
    for pair in weights:
        layer = {}
        for name, tensor in zip(("payload", "scale"), pair):
            shape, strides = list(tensor.shape), list(tensor.stride())
            numel, itemsize = tensor.numel(), tensor.element_size()
            if local_experts is not None:
                if local_experts <= 0 or not shape or shape[0] != local_experts:
                    raise ValueError("routed weights need a leading local-expert axis")
                slab = numel // local_experts
                dense_span = 1
                for stride, size in sorted(zip(strides[1:], shape[1:])):
                    if size > 1:
                        if stride != dense_span:
                            raise ValueError("expert storage must be dense and nonoverlapping")
                        dense_span *= size
                if numel % local_experts or dense_span != slab or strides[0] != slab:
                    raise ValueError("expert storage slabs must have equal size")
            layer[name] = dict(shape=shape, stride=strides, dtype=str(tensor.dtype),
                               numel=numel, element_size=itemsize, bytes=numel * itemsize)
        layers.append(layer)
    total = sum(t["bytes"] for layer in layers for t in layer.values())
    return dict(layers=layers, total_bytes=total,
                bytes_per_expert=total // local_experts if local_experts is not None else None)


def _common_weight_storage(baseline, candidate, canonical):
    """Use one common numerator, falling back to original quantized inputs.

    All arguments are plain metadata dictionaries from _weight_storage.
    The current Mega/GC permutations preserve component bytes; record the
    runtime check rather than assuming scale dtype or physical layout.
    """
    equal = all(baseline["layers"][i][kind]["bytes"] == candidate["layers"][i][kind]["bytes"]
                for i in range(2) for kind in ("payload", "scale"))
    selected = baseline if equal else canonical
    return dict(baseline=baseline, gc=candidate, canonical_quantized_input=canonical,
                transformed_component_bytes_equal=equal,
                numerator_basis="matching_transformed_tensor_storage" if equal else "canonical_quantized_input",
                effective_total_bytes=selected["total_bytes"],
                effective_bytes_per_expert=selected["bytes_per_expert"])


def _local_route_summary(routes, num_experts):
    """CPU histogram of actual top-k assignments; never deduplicate routes."""
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    histogram = [0] * num_experts
    for token_routes in routes:
        for expert in token_routes:
            if not isinstance(expert, int) or not 0 <= expert < num_experts:
                raise ValueError("route expert must be in [0, num_experts)")
            histogram[expert] += 1
    return dict(local_tokens=len(routes), expert_route_counts=histogram)


def _throughput_workload(route_summaries, weight_storage_by_rank, hidden, intermediate, shared_intermediate=0):
    """Pure CPU counts; ranks own contiguous equal-size blocks of experts.

    HBM is a weight+scale working-set MODEL, not physical HBM traffic. Count
    each hit expert once on its owner and shared weights once per nonempty
    source rank. NVLink counts every remote assignment, including multiple
    experts on the same destination for one token. Shared work stays local.
    """
    world = len(route_summaries)
    if len(weight_storage_by_rank) != world:
        raise ValueError("weight storage must match route summary ranks")
    if not world or hidden <= 0 or hidden % 128 or intermediate <= 0 or shared_intermediate < 0:
        raise ValueError("need ranks, positive H divisible by 128, I > 0 and shared I >= 0")
    experts = len(route_summaries[0]["expert_route_counts"])
    if not experts or experts % world:
        raise ValueError("experts must divide evenly across ranks")
    local_experts = experts // world
    histograms = [row["expert_route_counts"] for row in route_summaries]
    for row, hist in zip(route_summaries, histograms):
        if (len(hist) != experts or any(not isinstance(n, int) or n < 0 for n in hist)
                or row["local_tokens"] < 0):
            raise ValueError("invalid route counts")
    incoming = [sum(hist[e] for hist in histograms) for e in range(experts)]
    per_rank = []
    for rank, row in enumerate(route_summaries):
        storage = weight_storage_by_rank[rank]
        start, end = rank * local_experts, (rank + 1) * local_experts
        active = [e for e in range(start, end) if incoming[e]]
        received = sum(incoming[start:end])
        source_remote = sum(histograms[rank]) - sum(histograms[rank][start:end])
        received_remote = received - sum(histograms[rank][start:end])
        tokens = row["local_tokens"]
        routed_flops = 6 * received * hidden * intermediate
        shared_flops = 6 * tokens * hidden * shared_intermediate
        routed_bytes = len(active) * storage["routed_weight_storage"]["effective_bytes_per_expert"]
        shared_bytes = (storage["shared_weight_storage"]["effective_total_bytes"]
                        if shared_intermediate and tokens else 0)
        per_rank.append(dict(
            rank=rank, local_tokens=tokens, incoming_route_assignments=received,
            owned_expert_route_counts=incoming[start:end], unique_active_experts=active,
            source_remote_assignments=source_remote, received_remote_assignments=received_remote,
            routed_matmul_flops=routed_flops, shared_matmul_flops=shared_flops,
            effective_matmul_flops=routed_flops + shared_flops,
            routed_weight_scale_working_set_bytes=routed_bytes,
            shared_weight_scale_working_set_bytes=shared_bytes,
            hbm_weight_scale_working_set_bytes=routed_bytes + shared_bytes,
            nvlink_injected_tx_payload_bytes=source_remote * (hidden + hidden // 32) + received_remote * (2 * hidden),
        ))
    remote = sum(row["source_remote_assignments"] for row in per_rank)
    return dict(
        world_size=world, global_tokens=sum(row["local_tokens"] for row in per_rank),
        routed_assignments=sum(incoming), remote_assignments=remote,
        unique_active_experts=sum(len(row["unique_active_experts"]) for row in per_rank),
        shared_intermediate=shared_intermediate,
        shared_active_ranks=sum(row["local_tokens"] > 0 for row in per_rank) if shared_intermediate else 0,
        routed_matmul_flops=sum(row["routed_matmul_flops"] for row in per_rank),
        shared_matmul_flops=sum(row["shared_matmul_flops"] for row in per_rank),
        effective_matmul_flops=sum(row["effective_matmul_flops"] for row in per_rank),
        hbm_weight_scale_working_set_bytes=sum(row["hbm_weight_scale_working_set_bytes"] for row in per_rank),
        nvlink_useful_payload_bytes=remote * (3 * hidden + hidden // 32),
        per_rank=per_rank,
    )


def _throughput_rates(workload, latency_us):
    """All rates use this operator's original slowest-rank median latency."""
    if not math.isfinite(latency_us) or latency_us <= 0:
        raise ValueError("throughput latency_us must be finite and > 0")
    def rates(row, payload_key):
        return dict(effective_tflops=row["effective_matmul_flops"] / (latency_us * 1e6),
                    hbm_weight_scale_working_set_gbps=row["hbm_weight_scale_working_set_bytes"] / (latency_us * 1e3),
                    nvlink_useful_payload_gbps=row[payload_key] / (latency_us * 1e3))
    aggregate = rates(workload, "nvlink_useful_payload_bytes")
    per_rank = []
    for row in workload["per_rank"]:
        rate = rates(row, "nvlink_injected_tx_payload_bytes")
        rate["nvlink_injected_tx_payload_gbps"] = rate.pop("nvlink_useful_payload_gbps")
        per_rank.append(dict(rank=row["rank"], **rate))
    return dict(denominator_slowest_rank_median_us=latency_us, aggregate=aggregate,
                per_gpu_average={key: value / workload["world_size"] for key, value in aggregate.items()},
                per_rank=per_rank)


def _collect_weight_storage(routed_storage, shared_storage=None):
    """Gather plain weight metadata once before the token sweep, in rank order."""
    local = dict(routed_weight_storage=routed_storage, shared_weight_storage=shared_storage)
    weight_storage_by_rank = [None] * dist.get_world_size()
    dist.all_gather_object(weight_storage_by_rank, local)
    return weight_storage_by_rank


def _collect_throughput_workload(indices, num_experts, hidden, intermediate,
                                 weight_storage_by_rank, shared_intermediate=0):
    """Gather routes after BOTH operator timings; reuse the CPU weight metadata."""
    local = _local_route_summary(indices.detach().cpu().tolist(), num_experts)
    route_summaries = [None] * dist.get_world_size()
    dist.all_gather_object(route_summaries, local)
    return _throughput_workload(route_summaries, weight_storage_by_rank,
                                hidden, intermediate, shared_intermediate)


def _print_throughput_metrics(tokens, throughput):
    for operator, rate in throughput.items():
        total, average = rate["aggregate"], rate["per_gpu_average"]
        print(f"METRICS tokens_per_rank={tokens} operator={operator} "
              f"slowest_rank_median_us={rate['denominator_slowest_rank_median_us']:.6f} "
              f"effective_TFLOPS_aggregate={total['effective_tflops']:.6f} "
              f"effective_TFLOPS_per_gpu_average={average['effective_tflops']:.6f} "
              f"HBM_weight_scale_working_set_MODEL_GBps_aggregate={total['hbm_weight_scale_working_set_gbps']:.6f} "
              f"HBM_weight_scale_working_set_MODEL_GBps_per_gpu_average={average['hbm_weight_scale_working_set_gbps']:.6f} "
              f"NVLink_useful_payload_GBps_aggregate={total['nvlink_useful_payload_gbps']:.6f} "
              f"NVLink_useful_payload_GBps_per_gpu_average={average['nvlink_useful_payload_gbps']:.6f}", flush=True)


def _throughput_definitions():
    return dict(
        denominator="Each operator's unchanged operator_stats[operator].slowest_rank_median_us; same global latency for all its rates/ranks",
        units=dict(flops="FLOP", storage="byte", latency="us", effective_tflops="10^12 FLOP/s",
                   hbm_weight_scale_working_set_gbps="decimal GB/s (10^9 byte/s)",
                   nvlink_useful_payload_gbps="decimal GB/s (10^9 byte/s)",
                   nvlink_injected_tx_payload_gbps="decimal GB/s (10^9 byte/s)"),
        rate_formulas=dict(effective_tflops="FLOPs / (latency_us * 1e6)", gbps="bytes / (latency_us * 1e3)"),
        aggregation="aggregate is N GPUs combined; per_gpu_average = aggregate / N; per_rank uses actual received routes/local shared tokens and the same global latency",
        effective_matmul_flops="routed: 6 * actual global route assignments * H * I; shared: 6 * global source tokens * H * shared_intermediate; shared_intermediate = I * num_shared_experts",
        hbm_weight_scale_working_set_model="Sum FP4 payload+scale tensor bytes for unique hit experts once on each owner; add all local shared FP8 payload+scale bytes once on each nonempty rank",
        weight_storage_by_rank="Top-level weight_storage_by_rank[rank] records routed_weight_storage for that expert owner and shared_weight_storage for that source rank (null without shared experts), once for the entire sweep; results[].workload.per_rank[].rank indexes this list. Each layer records actual transformed shape/stride/dtype/numel/element_size and numel * element_size bytes. Leading routed expert axis and equal dense slabs are checked. Tensor-visible packing/padding included; stride gaps/allocator slack excluded. Component bytes checked Mega vs GC; equal -> common transformed bytes, unequal -> common original quantized input bytes",
        nvlink_useful_payload="remote assignments * (H + H/32 + 2H): GC role1 pulls FP8 H and packed UE8M0 H/32 bytes, role2 returns BF16 2H bytes; H divisible by 128. No token-destination deduplication, no local/shared payload, no TX+RX double count",
        nvlink_per_rank_injected_tx="source_remote * (H + H/32) + received_remote * 2H; sum equals global one-way useful payload",
        comparison="Mega and GC share identical workload numerators; NVLink is the common GC assignment-payload model, not measured implementation-specific traffic",
        estimate_caveats=[
            "HBM is a weight+scale working-set effective bandwidth MODEL, not actual physical HBM traffic, cache misses or evidence of HBM saturation",
            "HBM excludes activations, outputs, intermediates, metadata, padding work, repeated CTA loads and cache-hit effects",
            "FLOPs exclude padding, SwiGLU, quantization/dequantization and repeated math",
            "NVLink excludes route metadata, routing weights, control, barriers and protocol overhead; aggregate/per-GPU average are not single-link bandwidth or measured peak",
            "Rates use end-to-end operator latency; no hardware profiling or additional tracing",
        ],
    )


def cast_grouped_weights_to_fp4(bf16_weights: torch.Tensor):
    L, N, K = bf16_weights.shape
    w = torch.empty((L, N, K // 2), device=bf16_weights.device, dtype=torch.int8)
    w_sf = torch.empty(
        (L, N, K // FP4_BLOCK), device=bf16_weights.device, dtype=torch.float,
    )
    for i in range(L):
        w[i], w_sf[i] = per_token_cast_to_fp4(
            bf16_weights[i], use_ue8m0=True, gran_k=FP4_BLOCK,
        )
    w_sf = deep_gemm.transform_sf_into_required_layout(
        w_sf, N, K, (1, FP4_BLOCK), L,
    )
    return w, w_sf


def build_local_weights(
    Eloc: int, intermediate: int, hidden: int, rank: int, device: torch.device,
):
    g = torch.Generator(device=device).manual_seed(7 + rank)
    w1_local = torch.randn(
        Eloc, 2 * intermediate, hidden,
        dtype=torch.bfloat16, device=device, generator=g,
    ) * 0.05
    w2_local = torch.randn(
        Eloc, hidden, intermediate,
        dtype=torch.bfloat16, device=device, generator=g,
    ) * 0.05
    return w1_local, w2_local


def build_tokens(
    T: int, hidden: int, num_experts: int, num_topk: int,
    rank: int, device: torch.device,
):
    g_x = torch.Generator(device=device).manual_seed(42 + rank * 7919)
    x = torch.randn(
        T, hidden, dtype=torch.bfloat16, device=device, generator=g_x,
    ) * 0.5
    g_r = torch.Generator(device=device).manual_seed(1000 + rank * 31)
    scores = torch.randn(
        T, num_experts, dtype=torch.float32, device=device, generator=g_r,
    )
    topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_w = torch.softmax(topk_w, dim=-1)
    topk_idx = topk_idx.to(torch.int64)
    return x, topk_idx, topk_w


# ---------------------------------------------------------------------------
# Trace / multi-algorithm benchmark helpers (`--routing-trace` + `--mode`)
# ---------------------------------------------------------------------------

_EPLB_MAP_CUDA_SRC = r"""
#include <cstdint>

extern "C" __global__ void eplb_map_ids_kernel(
    const int64_t* __restrict__ raw_topk,
    const int32_t* __restrict__ log2phy,
    const int32_t* __restrict__ counts,
    int64_t* __restrict__ out_topk,
    uint32_t numel,
    uint32_t rank,
    uint32_t stride,
    uint32_t num_logical)
{
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < numel;
         idx += gridDim.x * blockDim.x) {
        const int64_t e = raw_topk[idx];
        int64_t phy = e;
        if (e >= 0 && static_cast<uint64_t>(e) < num_logical) {
            const uint32_t cnt = static_cast<uint32_t>(counts[e]);
            const uint32_t rep = (idx + rank) % cnt;
            phy = static_cast<int64_t>(log2phy[static_cast<uint32_t>(e) * stride + rep]);
        }
        out_topk[idx] = phy;
    }
}
"""


@lru_cache(maxsize=8)
def _get_eplb_map_kernel(arch: str):
    from cuda.bindings import driver as cu
    nvcc = next((c for c in (
        os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
        shutil.which("nvcc"),
    ) if c and os.path.isfile(c)), None)
    if nvcc is None:
        raise RuntimeError("nvcc not found")
    cache_dir = os.path.join(
        os.environ.get("GC_MOE_ECO_CACHE_DIR", os.path.expanduser("~/.cache/gc_moe/eco")),
        "eplb_map",
    )
    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha256((_EPLB_MAP_CUDA_SRC + "|" + arch).encode()).hexdigest()[:16]
    cubin_path = os.path.join(cache_dir, f"eplb_map_{arch}_{digest}.cubin")
    if not os.path.exists(cubin_path):
        fd_cu, cu_path = tempfile.mkstemp(suffix=".cu", dir=cache_dir)
        os.close(fd_cu)
        fd_cb, tmp_cb = tempfile.mkstemp(suffix=".cubin", dir=cache_dir)
        os.close(fd_cb)
        try:
            with open(cu_path, "w") as f:
                f.write(_EPLB_MAP_CUDA_SRC)
            res = subprocess.run(
                [nvcc, "-cubin", "-std=c++17", "-O3", f"-arch={arch}", cu_path, "-o", tmp_cb],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"eplb_map_ids_kernel nvcc failed:\n{res.stderr}")
            os.replace(tmp_cb, cubin_path)
        finally:
            for p in (cu_path, tmp_cb):
                if os.path.exists(p):
                    os.remove(p)
    cubin = open(cubin_path, "rb").read()
    err, lib = cu.cuLibraryLoadData(cubin, None, None, 0, None, None, 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLibraryLoadData failed: {err}")
    err, kfn = cu.cuLibraryGetKernel(lib, b"eplb_map_ids_kernel")
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLibraryGetKernel failed: {err}")
    return lib, kfn


class _EplbOnlineMapper:
    """Graph-safe online `log2phy` mapper for standalone operators (e.g. `fp8_fp4_mega_moe`)."""

    def __init__(self, phy2log_layers: np.ndarray, num_logical: int, device: torch.device):
        phy2log_layers = np.asarray(phy2log_layers, dtype=np.int64)
        if phy2log_layers.ndim == 1:
            phy2log_layers = phy2log_layers[None, :]
        self.phy2log_np = phy2log_layers
        self.num_logical = int(num_logical)
        self.device = device
        cc = torch.cuda.get_device_capability(device)
        arch = f"sm_{cc[0] * 10 + cc[1]}a" if cc[0] >= 9 else f"sm_{cc[0] * 10 + cc[1]}"
        self._lib, self._kfn = _get_eplb_map_kernel(arch)
        max_c = 1
        per_layer = []
        for p2l in phy2log_layers:
            copies = [np.nonzero(p2l == e)[0] for e in range(num_logical)]
            max_c = max(max_c, max(len(c) for c in copies))
            per_layer.append(copies)
        self.stride = int(((max_c + 3) // 4) * 4)
        self.log2phy, self.counts = [], []
        for copies in per_layer:
            tab = np.full((num_logical, self.stride), -1, dtype=np.int32)
            cnt = np.empty(num_logical, dtype=np.int32)
            for e, c in enumerate(copies):
                cnt[e] = len(c)
                tab[e, :len(c)] = c.astype(np.int32)
            self.log2phy.append(torch.from_numpy(tab.reshape(-1)).to(device))
            self.counts.append(torch.from_numpy(cnt).to(device))

    def launch(self, raw_topk: torch.Tensor, out_topk: torch.Tensor, rank: int, layer: int) -> None:
        from cuda.bindings import driver as cu
        numel = int(raw_topk.numel())
        l2p = self.log2phy[layer % len(self.log2phy)]
        cnt = self.counts[layer % len(self.counts)]
        c_args = (
            ctypes.c_void_p(int(raw_topk.data_ptr())),
            ctypes.c_void_p(int(l2p.data_ptr())),
            ctypes.c_void_p(int(cnt.data_ptr())),
            ctypes.c_void_p(int(out_topk.data_ptr())),
            ctypes.c_uint32(numel),
            ctypes.c_uint32(int(rank)),
            ctypes.c_uint32(self.stride),
            ctypes.c_uint32(self.num_logical),
        )
        ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
        threads = 256
        blocks = max(1, (numel + threads - 1) // threads)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = cu.cuLaunchKernel(self._kfn, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, 0)[0]
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"eplb_map_ids_kernel launch failed: {err}")


def _build_slot_expert_weights(logical_ids, hidden: int, inter: int, device: torch.device, mega: bool = False):
    """Deterministic FP4 W1/W2 per physical slot; replicas of the same logical expert share identical weights."""
    def cast(n: int, k: int, salt: int):
        w = torch.empty((len(logical_ids), n, k // 2), device=device, dtype=torch.int8)
        w_sf = torch.empty((len(logical_ids), n, k // 32), device=device, dtype=torch.float)
        for idx, e in enumerate(logical_ids):
            gen = torch.Generator(device=device).manual_seed(7 + 2 * int(e) + salt)
            bf16 = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.05
            w[idx], w_sf[idx] = per_token_cast_to_fp4(bf16, use_ue8m0=True, gran_k=32)
        return w, deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 32), len(logical_ids))
    xfm = deep_gemm.transform_weights_for_mega_moe if mega else gc_moe.transform_weights_for_gc_moe
    return xfm(cast(2 * inter, hidden, 0), cast(hidden, inter, 1), activation="swiglu")


def _build_shared_weights(n_shared: int, gran_k: int, hidden: int, inter: int, device: torch.device, mega: bool = False):
    """Fused Shared-Expert FP8 weights (`gran_k` in `{32, 128}`)."""
    from deep_gemm.utils import per_block_cast_to_fp8
    si = inter * n_shared
    gen = torch.Generator(device=device).manual_seed(11)
    raw = (torch.randn((2 * si, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05,
           torch.randn((hidden, si), dtype=torch.bfloat16, device=device, generator=gen) * 0.05)
    out = []
    for w in raw:
        n, k = w.shape
        if gran_k == 128:
            q, sf = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=128)
            sfe = sf.repeat_interleave(128, dim=0)[:n].float()
            if sfe.size(-1) % 4:
                sfe = torch.nn.functional.pad(sfe, (0, (4 - sfe.size(-1) % 4) % 4), value=0.0)
            pk = ((sfe.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous().view(torch.int32)
            mn_al = (n + 3) // 4 * 4
            sf_out = torch.zeros((pk.size(-1), mn_al), dtype=torch.int32, device=w.device)
            sf_out[:, :n] = pk.transpose(0, 1)
            out.append((q, sf_out.transpose(0, 1)[:n, :]))
        else:
            q, sf = per_block_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
            sf = sf.repeat_interleave(32, dim=0)[:n]
            out.append((q, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), num_groups=None)))
    xfm = deep_gemm.transform_weights_for_mega_moe if mega else gc_moe.transform_weights_for_gc_moe
    return xfm(*out, activation="swiglu")


def _stage_shared_input_sf(x_sf: torch.Tensor, like: torch.Tensor, shared_bm: int) -> torch.Tensor:
    dst = torch.zeros_like(like)
    t = torch.arange(x_sf.size(0), dtype=torch.long, device=x_sf.device)
    w = t % shared_bm
    dst[t // shared_bm * ((shared_bm + 127) // 128 * 128) + (w // 128) * 128 + (w % 32) * 4 + (w % 128) // 32] = x_sf
    return dst


def _load_eco_metas(path: str, num_logical: int, device: torch.device):
    from gc_moe.eco.meta import eco_section
    metas_np = np.load(path)
    P, R = int(metas_np[0, 2]), int(metas_np[0, 3])
    out, p2l_list = [], []
    for m in metas_np:
        m = np.asarray(m, np.int64) & 0xFFFFFFFF
        p2l = m[16 + num_logical * 16:16 + num_logical * 16 + P].copy()
        p2l_list.append(p2l)
        u0 = int(m[15])
        base = m[:u0] if 0 < u0 < len(m) else m
        off = (len(base) + 3) // 4 * 4
        sec = eco_section(p2l, R, num_logical).astype(np.int64) & 0xFFFFFFFF
        mm = np.concatenate([base, np.zeros(off - len(base), np.int64), sec])
        mm[15] = off
        mm[14] |= 2
        out.append(torch.from_numpy(np.ascontiguousarray(mm.astype(np.uint32).view(np.int32))).to(device))
    p2l_path = path.replace(".npy", "_phy2log.npy")
    phy2log = np.load(p2l_path) if os.path.exists(p2l_path) else np.stack(p2l_list)
    return out, phy2log


def _align_first_launch():
    import gc_moe.jit_kernels.impls.sm100_fp8_fp4_gc_moe as jit_impl
    aligned = set()

    def launch(config, y, l1, l2, sym_buffer, s1, s2, stats, **kw):
        context = jit_impl.get_context(num_ranks=sym_buffer.group.size())
        binaries, arguments = jit_impl.prepare_role_binaries(config, y, l1, l2, sym_buffer, s1, s2, stats, context, **kw)
        if id(binaries[0]) not in aligned and not torch.cuda.is_current_stream_capturing():
            aligned.add(id(binaries[0]))
            torch.cuda.synchronize()
            dist.barrier()
        context.launch(binaries, arguments)

    jit_impl.launch_gc_moe = launch


def _compute_slot_metrics(q_slots, R: int, P: int, bm: int, wb: int = 260, wa: int = 111) -> dict:
    S = P // R
    qr = np.asarray(q_slots, dtype=np.int64).reshape(R, S)
    br = ((qr + bm - 1) // bm).sum(1)
    ar = (qr > 0).sum(1)
    tr = qr.sum(1)
    bn = int(np.argmax(wb * br + wa * ar + tr))
    return dict(
        blk_pk=int(br.max()),
        blk_mean=float(br.mean()),
        bn_blk=int(br[bn]),
        crit_act=int(ar[bn]),
        max_act=int(ar.max()),
        mean_act=float(ar.mean()),
        sum_act=int(ar.sum()),
        blk_imb=float(br.max() / max(br.mean(), 1e-9)),
        tok_imb=float(tr.max() / max(tr.mean(), 1e-9)),
    )


def _parse_mode_spec(spec: str):
    tags = set()
    if "@" in spec:
        spec, tag_str = spec.split("@", 1)
        tags = set(tag_str.split(","))
    parts = spec.split(":")
    name, kind, P = parts[0], parts[1], int(parts[2])
    file_path = parts[3] if len(parts) > 3 and parts[3] else None
    p2l_path = parts[4] if len(parts) > 4 and parts[4] else None
    return name, kind, P, file_path, p2l_path, tags


def _run_trace_modes(args, device: torch.device, rank: int, R: int) -> None:
    """Evaluate multi-algorithm routing modes (`plain`, `eplb`, `eplb_e2e`, `ora`, `eco`, `mega_*`) on real traces."""
    from gc_moe.eco.meta import build_eplb_metas
    from gc_moe.runtime.gc_moe import get_context

    HIDDEN, INTER, TOPK, E, NS = (
        args.hidden, args.intermediate_hidden, args.num_topk, args.num_experts, args.num_shared_experts
    )
    _align_first_launch()

    modes = [_parse_mode_spec(s) for s in args.mode]
    has_gc = any(not k.startswith("mega_") for _, k, _, _, _, _ in modes)
    has_mega = any(k.startswith("mega_") for _, k, _, _, _, _ in modes)
    sh_recipe = (1, 128, 128) if args.shared_weight_gran_k == 128 else (1, 1, 32)
    shared = _build_shared_weights(NS, args.shared_weight_gran_k, HIDDEN, INTER, device, mega=False) if (NS and has_gc) else None
    shared_kw = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1], shared_recipe=sh_recipe) if shared else {}
    mega_shared = _build_shared_weights(NS, args.shared_weight_gran_k, HIDDEN, INTER, device, mega=True) if (NS and has_mega) else None
    mega_shared_kw = dict(shared_l1_weights=mega_shared[0], shared_l2_weights=mega_shared[1], shared_recipe=sh_recipe) if mega_shared else {}

    off = np.load(args.routing_trace, mmap_mode="r")
    calls_total, r_ranks, T, topk = off.shape
    if r_ranks != R or topk != TOPK:
        raise ValueError(f"routing trace shape {off.shape} disagrees with world_size={R}, topk={TOPK}")

    n_calls = min([calls_total] + [np.load(f, mmap_mode="r").shape[0]
                                   for _, k, _, f, _, _ in modes if k in ("eplb", "mega_eplb", "ora")])
    call_ids = sorted({int(round(j * (n_calls - 1) / max(args.calls - 1, 1))) for j in range(args.calls)})

    gen = torch.Generator(device=device).manual_seed(1234 + rank)
    x = torch.randn((T, HIDDEN), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    topk_w = torch.rand((T, TOPK), device=device, generator=gen).softmax(-1)
    _flush_l2(device)
    flush = _L2_FLUSH_BUF

    orig_sr = os.environ.get("GC_MOE_SELF_ROUTE", "0")
    compute_sms = get_context(num_ranks=R).compute_sms if has_gc else 0
    compute_clusters = max(1, compute_sms // 2) if compute_sms else 1
    max_sh_clusters = max((2 * INTER * max(1, NS)) // 256, HIDDEN // 256) if NS else 0

    results, y_first = {}, {}
    if rank == 0:
        print(f"=== GC-MoE Trace Benchmark: R={R} GPUs ({torch.cuda.get_device_name(device)}), "
              f"T={T}/rank, E={E}, topk={TOPK}, H={HIDDEN}, I={INTER}, shared={NS} (gran_k={args.shared_weight_gran_k}), "
              f"bm={args.block_m or 'auto'}, sh_bm={args.shared_block_m or ('single_wave' if args.shared_single_wave else 'auto')}, "
              f"cold_l2={args.cold_l2}, calls={len(call_ids)} ===", flush=True)

    for name, kind, P, path, p2l_override, tags in modes:
        # ECO is single-switch self-route by default; non-ECO modes honor @sr0 / @sr1 tags.
        if kind != "eco":
            os.environ["GC_MOE_SELF_ROUTE"] = "0" if "sr0" in tags else ("1" if "sr1" in tags else orig_sr)

        L = P // R
        is_mega = kind.startswith("mega_")
        metas = states = phy2log = eplb_metas = mega_mapper = None
        routing = off
        if kind == "eco":
            metas, phy2log = _load_eco_metas(path, E, device)
            states = [None] * len(metas)
        elif kind == "eplb_e2e":
            eplb_metas, phy2log = build_eplb_metas(np.load(path), E, device)
        elif kind == "mega_eplb_e2e":
            mega_mapper = _EplbOnlineMapper(np.load(path), E, device)
            phy2log = mega_mapper.phy2log_np
        elif kind in ("eplb", "mega_eplb", "ora"):
            routing = np.load(path, mmap_mode="r")
            p2l_file = p2l_override or (args.phy2log.format(P=P) if args.phy2log else "")
            if p2l_file:
                phy2log = np.load(p2l_file)
                if phy2log.ndim == 1:
                    phy2log = phy2log[None, :]
        elif kind not in ("plain", "mega_plain"):
            raise ValueError(f"unknown mode kind: {kind}")

        ids = np.arange(rank * L, (rank + 1) * L) if phy2log is None else phy2log[0][rank * L:(rank + 1) * L]
        weights = _build_slot_expert_weights(ids, HIDDEN, INTER, device, mega=is_mega)
        if is_mega:
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                dist.group.WORLD, P, T, TOPK, HIDDEN, INTER,
                num_shared_experts=NS, mma_type="fp8xfp4", activation="swiglu")
            bm = deep_gemm.get_block_m_for_mega_moe(R, P, buf.num_max_tokens_per_rank, T, TOPK, "fp8xfp4")
            sbm = bm
        else:
            buf = gc_moe.get_symm_buffer_for_gc_moe(
                dist.group.WORLD, P, T, TOPK, HIDDEN, INTER, num_shared_experts=NS,
                **({"eco": True} if kind == "eco" else {}))
            bm = args.block_m or gc_moe.get_block_m_for_gc_moe(R, P, buf.num_max_tokens_per_rank, T, TOPK)
            sbm = gc_moe.get_shared_block_m_for_gc_moe(
                R, P, buf.num_max_tokens_per_rank, T, TOPK, HIDDEN, INTER, NS,
                block_m=bm, shared_block_m=args.shared_block_m,
                shared_single_wave=bool(args.shared_single_wave), compute_sms=compute_sms)
        shared_sf = _stage_shared_input_sf(x_sf, buf.shared_l1_acts_sf, sbm) if NS else None
        y = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        sh_m_blocks = ((T + sbm - 1) // sbm) if NS else 0
        sh_waves = ((sh_m_blocks * max_sh_clusters + compute_clusters - 1) // compute_clusters) if NS else 0

        per_call, load_metrics = [], []
        for i in call_ids:
            layer = 0 if phy2log is None else (i % len(phy2log))
            buf.x[:T].copy_(x_fp8)
            buf.x_sf[:T].copy_(x_sf)
            _rt = np.asarray(routing[i, rank])
            raw_rt_dev = torch.from_numpy(_rt.astype(np.int64)).to(device)
            buf.topk_idx[:T].copy_(raw_rt_dev)
            if hasattr(buf, "topk16"):
                buf.topk16[:T].copy_(torch.from_numpy(_rt.astype(np.uint16)).to(device))
            buf.topk_weights[:T].copy_(topk_w)
            if shared_sf is not None:
                buf.shared_l1_acts_sf.copy_(shared_sf)
            if states:
                for st in states:
                    if st is not None:
                        st.zero_()
            torch.cuda.synchronize()
            dist.barrier()

            extra = (
                dict(eco_meta=metas[layer], eco_state=states[layer], eco_logical_experts=E)
                if kind == "eco" else
                (dict(eplb_meta=eplb_metas[layer], eplb_logical_experts=E) if kind == "eplb_e2e" else {})
            )

            def call():
                if is_mega:
                    if kind == "mega_eplb_e2e":
                        mega_mapper.launch(raw_rt_dev, buf.topk_idx[:T], rank, layer)
                    deep_gemm.fp8_fp4_mega_moe(
                        y, *weights, buf, recipe=(1, 1, 32), activation=args.activation,
                        activation_clamp=args.activation_clamp, activation_alpha=args.activation_alpha,
                        fast_math=bool(args.fast_math), **mega_shared_kw)
                else:
                    gc_moe.fp8_fp4_gc_moe(
                        y, *weights, buf, recipe=(1, 1, 32), activation=args.activation,
                        activation_clamp=args.activation_clamp, activation_alpha=args.activation_alpha,
                        fast_math=bool(args.fast_math), block_m=args.block_m,
                        shared_block_m=args.shared_block_m,
                        shared_single_wave=bool(args.shared_single_wave),
                        **shared_kw, **extra)

            if args.check and i == call_ids[0]:
                call()
                torch.cuda.synchronize()
                y_first[name] = y.clone()
                if states and states[layer] is not None:
                    states[layer].zero_()

            if kind == "eco":
                call()
                torch.cuda.synchronize()
                sig_i32 = buf.buffer.view(torch.int32)
                from gc_moe.layout.gc_moe import ECO_SIGNAL_OFFSETS, SIGNAL_OFFSETS
                ep = int(sig_i32[SIGNAL_OFFSETS["recv_parity"] // 4].item())
                last_qb = (ep - 1) & 1
                qb_slots = P if 2 * P <= 2048 else 0
                q_off = (buf.layout.eco_base + ECO_SIGNAL_OFFSETS["eco_quota"]) // 4 + last_qb * qb_slots
                q_rep = sig_i32[q_off:q_off + P].cpu().numpy().astype(np.int64)
                if rank == 0:
                    p2l_row = phy2log[layer]
                    cnt_e = np.bincount(np.asarray(off[i]).ravel(), minlength=E)[:E]
                    ecnt = np.bincount(p2l_row, minlength=E)
                    q_full = np.array([cnt_e[int(p2l_row[s])] if ecnt[int(p2l_row[s])] == 1 else q_rep[s] for s in range(P)], dtype=np.int64)
                    load_metrics.append(_compute_slot_metrics(q_full, R, P, bm))
            elif rank == 0:
                if kind in ("eplb_e2e", "mega_eplb_e2e"):
                    p2l_row = phy2log[layer]
                    copies_e = [np.nonzero(p2l_row == e)[0] for e in range(E)]
                    q_full = np.zeros(P, dtype=np.int64)
                    for r_src in range(R):
                        flat_e = np.asarray(off[i, r_src]).ravel()
                        for idx_f, e_val in enumerate(flat_e):
                            if 0 <= e_val < E:
                                cs = copies_e[int(e_val)]
                                q_full[int(cs[(idx_f + r_src) % len(cs)])] += 1
                else:
                    q_full = np.bincount(np.asarray(routing[i]).ravel(), minlength=P)[:P]
                load_metrics.append(_compute_slot_metrics(q_full, R, P, bm))

            fn = (lambda: (flush.zero_(), call())) if args.cold_l2 else call
            m = _bench_cuda_graph_ms(fn, warmup=args.warmup, iters=args.iters, inner_iters=args.inner_iters,
                                     device=device, barrier_fn=dist.barrier)
            med = m["median_ms"] * 1e3
            if args.cold_l2:
                f_cost = _bench_cuda_graph_ms(lambda: flush.zero_(), warmup=args.warmup, iters=args.iters,
                                              inner_iters=args.inner_iters, device=device, barrier_fn=dist.barrier)
                med -= f_cost["median_ms"] * 1e3
            per_rank = [None] * R
            dist.all_gather_object(per_rank, med)
            per_call.append(dict(call=i, slowest_rank_median_us=max(per_rank), per_rank_median_us=per_rank))

        if args.profile_calls and args.profile_dir:
            import torch.profiler as tprof
            mode_pdir = os.path.join(args.profile_dir, name)
            os.makedirs(mode_pdir, exist_ok=True)
            cs = torch.cuda.Stream(device=device)
            cs.wait_stream(torch.cuda.current_stream(device))
            tg = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cs):
                with torch.cuda.graph(tg, stream=cs):
                    call()
            torch.cuda.current_stream(device).wait_stream(cs)
            torch.cuda.synchronize()
            with tprof.profile(activities=[tprof.ProfilerActivity.CUDA]) as prof:
                dist.barrier()
                for _ in range(args.profile_calls):
                    tg.replay()
                    torch.cuda.synchronize()
            prof.export_chrome_trace(os.path.join(mode_pdir, f"rank{rank}.json"))
            del tg

        s = [c["slowest_rank_median_us"] for c in per_call]
        agg_load = {}
        eff_sr = 1 if (kind == "eco" or is_mega) else int(os.environ.get("GC_MOE_SELF_ROUTE", "0"))
        if rank == 0 and load_metrics:
            agg_load = {
                k: float(np.mean([row[k] for row in load_metrics]))
                for k in ("blk_pk", "blk_mean", "bn_blk", "crit_act", "max_act", "mean_act", "sum_act", "blk_imb", "tok_imb")
            }
            agg_load["blk_pk_max"] = int(max(row["blk_pk"] for row in load_metrics))
            agg_load["max_act_peak"] = int(max(row["max_act"] for row in load_metrics))
            print(f"== {name:<18s} (P={P}, bm={bm}, sh_bm={sbm}[w{sh_waves}], sr={eff_sr}): "
                  f"mean {np.mean(s):7.2f} us (med {np.median(s):7.2f}, p90 {np.percentile(s, 90):7.2f}) | "
                  f"blk {agg_load['blk_pk']:5.2f} (pk {agg_load['blk_pk_max']:2d}) | "
                  f"act {agg_load['crit_act']:5.2f} (max {agg_load['max_act']:5.2f}, pk {agg_load['max_act_peak']:2d}) | "
                  f"imb blk {agg_load['blk_imb']:.3f} / tok {agg_load['tok_imb']:.3f}", flush=True)
        results[name] = dict(
            kind=kind, P=P, block_m=bm, shared_block_m=sbm,
            shared_m_blocks=sh_m_blocks, shared_waves=sh_waves,
            self_route=eff_sr,
            mean_us=float(np.mean(s)), median_us=float(np.median(s)),
            p90_us=float(np.percentile(s, 90)),
            min_us=float(np.min(s)), max_us=float(np.max(s)),
            load_metrics=agg_load, per_call=per_call,
        )
        try:
            buf.destroy()
        except Exception as exc:
            print(f"teardown warning (rank {rank}): {exc}", flush=True)
        del buf, weights
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()

    os.environ["GC_MOE_SELF_ROUTE"] = orig_sr

    check = {}
    if args.check:
        gc_ref = next((y_first[n] for n, k, _, _, _, _ in modes if k == "plain"), None)
        mega_ref = next((y_first[n] for n, k, _, _, _, _ in modes if k == "mega_plain"), None)
        ref_names = {next((n for n, k, _, _, _, _ in modes if k == rk), "") for rk in ("plain", "mega_plain")}
        for name, kind, _, _, p2l_ov, _ in modes:
            if name in ref_names:
                continue
            ref = mega_ref if kind.startswith("mega_") else gc_ref
            if ref is not None and (kind in ("plain", "ora", "eco", "eplb_e2e", "mega_plain", "mega_eplb_e2e")
                                    or (kind in ("eplb", "mega_eplb") and p2l_ov)):
                d = torch.tensor([(y_first[name].float() - ref.float()).abs().max().item()], device=device)
                dist.all_reduce(d, op=dist.ReduceOp.MAX)
                check[name] = float(d.item())
        if rank == 0:
            print("check max|diff| vs plain:", check, flush=True)

    if rank == 0 and args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(dict(
                gpu=torch.cuda.get_device_name(device), ranks=R, tokens_per_rank=T,
                hidden=HIDDEN, intermediate=INTER, num_logical_experts=E, topk=TOPK,
                num_shared_experts=NS, shared_weight_gran_k=args.shared_weight_gran_k,
                block_m=args.block_m, shared_block_m=args.shared_block_m,
                shared_single_wave=bool(args.shared_single_wave),
                cold_l2=args.cold_l2, calls=call_ids,
                results=results, check=check,
            ), f, indent=2)
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--intermediate-hidden", "--intermediate", dest="intermediate_hidden", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--num-topk", "--topk", dest="num_topk", type=int, default=8)
    parser.add_argument("--num-shared-experts", type=int, default=0)
    parser.add_argument("--shared-weight-gran-k", type=int, choices=[32, 128], default=128)
    parser.add_argument("--block-m", type=int, default=0, help="Pin routed block M (0: heuristic).")
    parser.add_argument("--shared-block-m", type=int, default=0, help="Pin shared-expert block M (0: heuristic / single-wave).")
    parser.add_argument("--shared-single-wave", action="store_true",
                        help="Widen shared-expert block M automatically so Shared W1/W2 fit in a single compute wave.")
    parser.add_argument("--routing-trace", "--off", dest="routing_trace", type=str, default="",
                        help="Optional trace .npy [calls, ranks, T, topk] for multi-mode evaluation (`--mode`).")
    parser.add_argument("--mode", action="append", default=[],
                        help="Trace mode spec NAME:KIND:P[:FILE[:PHY2LOG]][@sr0|@sr1], repeatable.")
    parser.add_argument("--phy2log", type=str, default="", help="Fallback phy2log path pattern with {P}.")
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--profile-calls", type=int, default=0)
    parser.add_argument("--profile-dir", type=str, default="")
    parser.add_argument("--num-tokens-per-rank-list", type=str, default="")
    parser.add_argument("--num-max-tokens-per-rank", type=int, default=0)
    parser.add_argument("--activation", choices=("swiglu",), default="swiglu")
    parser.add_argument("--activation-alpha", type=float, default=1.0)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--fast-math", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument(
        "--inner-iters", type=int, default=100,
        help="Kernel calls per timed window; amortizes per-call launch "
             "overhead by pipelining launches behind GPU execution.",
    )
    parser.add_argument(
        "--cuda-graph-max-tokens-per-rank", type=int, default=256,
        help="Use CUDA Graph timing up to this many tokens per rank (default: 256). "
             "Set 0 to use eager timing for all points.",
    )
    parser.add_argument("--output-json", type=str, default="results/_performance_results_gc.json")
    args = parser.parse_args()

    if args.mode:
        if not args.routing_trace:
            raise ValueError("--mode requires --routing-trace (or --off)")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", device_id=device)
        _run_trace_modes(args, device, dist.get_rank(), dist.get_world_size())
        return

    sweep = DEFAULT_TOKENS_PER_RANK if not args.num_tokens_per_rank_list else \
        [int(t) for t in args.num_tokens_per_rank_list.split(",") if t.strip()]
    num_max_tokens_per_rank = args.num_max_tokens_per_rank or max(sweep)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    num_ranks = dist.get_world_size()

    if rank == 0:
        print(f"[benchmarks/sm100/benchmark_gc_moe] world_size={num_ranks} device={device}")

    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in [(10, 0), (10, 3)]:
        if rank == 0:
            print(f"Skipping: SM100/SM103 only, got SM{major}{minor}")
        dist.destroy_process_group()
        raise RuntimeError("SM100/SM103 hardware is required; no timings were measured")

    if args.num_experts % num_ranks != 0:
        if rank == 0:
            print(f"Skipping: num_experts={args.num_experts} not divisible by "
                  f"num_ranks={num_ranks}")
        dist.destroy_process_group()
        return

    Eloc = args.num_experts // num_ranks
    if rank == 0:
        print(f"Config: hidden={args.hidden} intermediate={args.intermediate_hidden} "
              f"experts={args.num_experts} topk={args.num_topk} "
              f"experts_per_rank={Eloc} activation={args.activation} "
              f"alpha={args.activation_alpha} clamp={args.activation_clamp}")
        print(f"num_max_tokens_per_rank={num_max_tokens_per_rank} sweep={sweep}")
        print(f"warmup={args.warmup} iters={args.iters} inner_iters={args.inner_iters}")

    w1_local, w2_local = build_local_weights(
        Eloc, args.intermediate_hidden, args.hidden, rank, device,
    )
    if rank == 0:
        print("Quantizing weights to FP4 ...")
    l1_packed = cast_grouped_weights_to_fp4(w1_local)
    l2_packed = cast_grouped_weights_to_fp4(w2_local)
    base_weights = deep_gemm.transform_weights_for_mega_moe(
        l1_packed, l2_packed, activation=args.activation,
    )
    candidate_weights = gc_moe.transform_weights_for_gc_moe(
        l1_packed, l2_packed, activation=args.activation,
    )
    routed_storage = _common_weight_storage(
        _weight_storage(base_weights, Eloc),
        _weight_storage(candidate_weights, Eloc),
        _weight_storage((l1_packed, l2_packed), Eloc),
    )
    base_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, args.num_experts, num_max_tokens_per_rank,
        args.num_topk, args.hidden, args.intermediate_hidden,
        activation=args.activation,
    )
    candidate_buffer = gc_moe.get_symm_buffer_for_gc_moe(
        dist.group.WORLD, args.num_experts, num_max_tokens_per_rank,
        args.num_topk, args.hidden, args.intermediate_hidden,
        activation=args.activation,
    )
    if rank == 0:
        print(f"Symmetric buffers: Mega {base_buffer.buffer.nbytes / 2 ** 30:.3f} GiB, GC {candidate_buffer.buffer.nbytes / 2 ** 30:.3f} GiB")

    weight_storage_by_rank = _collect_weight_storage(routed_storage)
    results = []
    for T in sweep:
        if T > num_max_tokens_per_rank:
            if rank == 0:
                print(f"  Skipping T={T} (> num_max_tokens_per_rank)")
            continue

        x_bf16, topk_idx, topk_w = build_tokens(
            T, args.hidden, args.num_experts, args.num_topk, rank, device,
        )
        x_fp8, x_sf = per_token_cast_to_fp8(
            x_bf16, use_ue8m0=True, gran_k=FP4_BLOCK, use_packed_ue8m0=True,
        )
        # Stage inputs into the symmetric buffer ONCE — the timed window
        # below contains only the fused MoE kernel call.
        for buffer in (base_buffer, candidate_buffer):
            buffer.x[:T].copy_(x_fp8)
            buffer.x_sf[:T].copy_(x_sf)
            buffer.topk_idx[:T].copy_(topk_idx)
            buffer.topk_weights[:T].copy_(topk_w)
        torch.cuda.synchronize(device)
        dist.barrier()

        outputs = {
            "baseline": torch.empty((T, args.hidden), dtype=torch.bfloat16, device=device),
            "gc": torch.empty((T, args.hidden), dtype=torch.bfloat16, device=device),
        }
        operators = {
            "baseline": (deep_gemm.fp8_fp4_mega_moe, base_weights, base_buffer),
            "gc": (gc_moe.fp8_fp4_gc_moe, candidate_weights, candidate_buffer),
        }
        def invoke(name):
            operator, weights, buffer = operators[name]
            operator(outputs[name], *weights, buffer,
                     recipe=(1, 1, FP4_BLOCK), activation=args.activation,
                     activation_clamp=args.activation_clamp, activation_alpha=args.activation_alpha,
                     fast_math=bool(args.fast_math))

        use_cuda_graph = (
            args.cuda_graph_max_tokens_per_rank > 0
            and T <= args.cuda_graph_max_tokens_per_rank
        )
        bench_fn = _bench_cuda_graph_ms if use_cuda_graph else _bench_gpu_time_ms
        operator_stats = {}
        # Equal inputs, capacity, warmup/iterations/L2 flush/timing on both paths.
        # Alternate the operator order across points to reduce drift bias.
        order = ["baseline", "gc"]
        if len(results) % 2:
            order.reverse()
        for name in order:
            measured = bench_fn(
                lambda name=name: invoke(name), warmup=args.warmup, iters=args.iters,
                inner_iters=args.inner_iters, device=device, barrier_fn=dist.barrier)
            measured["operator"] = ("deep_gemm.fp8_fp4_mega_moe" if name == "baseline"
                                    else "gc_moe.fp8_fp4_gc_moe")
            measured["rank"] = rank
            rank_windows = [None] * num_ranks
            dist.all_gather_object(rank_windows, measured)
            measured["ranks"] = rank_windows
            measured["per_rank_median_us"] = [float(row["median_ms"]) * 1e3 for row in rank_windows]
            measured["slowest_rank_median_us"] = max(measured["per_rank_median_us"])
            operator_stats[name] = measured
        workload = _collect_throughput_workload(
            topk_idx, args.num_experts, args.hidden, args.intermediate_hidden,
            weight_storage_by_rank,
        )
        throughput = {name: _throughput_rates(workload, measured["slowest_rank_median_us"])
                      for name, measured in operator_stats.items()}
        stats = operator_stats["gc"]
        stats["mode"] = "cuda_graph" if use_cuda_graph else "eager"
        baseline_us = operator_stats["baseline"]["slowest_rank_median_us"]
        gc_us = operator_stats["gc"]["slowest_rank_median_us"]
        speedup = baseline_us / gc_us

        if rank == 0:
            print(
                f"  T={T:6d}  mode={stats['mode']:10s}  "
                f"median={stats['median_ms']*1e3:8.1f} us  "
                f"min={stats['min_ms']*1e3:8.1f}  max={stats['max_ms']*1e3:8.1f}  "
                f"std={stats['std_ms']*1e3:5.1f}  "
                f"slowest_rank_median={gc_us:8.1f} us"
            )

        results.append({
            "num_tokens_per_rank": T,
            "num_tokens_global": T * num_ranks,
            "baseline_us": baseline_us,
            "gc_us": gc_us,
            "speedup": speedup,
            "operator_stats": operator_stats,
            "workload": workload,
            "throughput": throughput,
            "mode": stats["mode"],
            "median_us": stats["median_ms"] * 1e3,
            "mean_us": stats["mean_ms"] * 1e3,
            "std_us": stats["std_ms"] * 1e3,
            "min_us": stats["min_ms"] * 1e3,
            "max_us": stats["max_ms"] * 1e3,
            "slowest_rank_median_us": gc_us,
            "fastest_rank_median_us": min(stats["per_rank_median_us"]),
        })

        if rank == 0:
            print(f"COMPARE tokens_per_rank={T} total_tokens={T * num_ranks} mode={stats['mode']} mega={baseline_us:.3f}us gc={gc_us:.3f}us speedup={speedup:.5f}")
            _print_throughput_metrics(T, throughput)
        del outputs, x_bf16, x_fp8, x_sf, topk_idx, topk_w
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump({
                "world_size": num_ranks,
                "throughput_metrics": _throughput_definitions(),
                "weight_storage_by_rank": weight_storage_by_rank,
                "config": {
                    "hidden": args.hidden,
                    "intermediate_hidden": args.intermediate_hidden,
                    "num_experts": args.num_experts,
                    "num_topk": args.num_topk,
                    "activation": args.activation,
                    "activation_alpha": args.activation_alpha,
                    "activation_clamp": args.activation_clamp,
                    "fast_math": bool(args.fast_math),
                    "num_max_tokens_per_rank": num_max_tokens_per_rank,
                },
                "requested_capacity": num_max_tokens_per_rank,
                "aligned_capacity": {"baseline": base_buffer.num_max_tokens_per_rank, "candidate": candidate_buffer.num_max_tokens_per_rank},
                "operators": {"baseline": "deep_gemm.fp8_fp4_mega_moe", "candidate": "gc_moe.fp8_fp4_gc_moe"},
                "modules": {"baseline": deep_gemm.__file__, "candidate": gc_moe.__file__},
                "warmup": args.warmup,
                "iters": args.iters,
                "inner_iters": args.inner_iters,
                "cuda_graph_max_tokens_per_rank": args.cuda_graph_max_tokens_per_rank,
                "results": results,
            }, f, indent=2)
        print(f"\nWrote {args.output_json}")

    candidate_buffer.destroy()
    base_buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
