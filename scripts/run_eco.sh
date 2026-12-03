#!/bin/bash
# Run online ECO accuracy and decode benchmarks.
set -euo pipefail

suffix=
test_args=(--gpu)
if [[ "${GC_MOE_ECO_SE_MODE:-0}" == "1" ]]; then
    suffix=_se
    test_args=()
fi

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: scripts/run_eco${suffix}.sh [GPUS] [both|test|bench] [--models glm5.2,dsv4.1-flash] [benchmark overrides...]"
    echo "Defaults to four GPUs. The accuracy suite requires four ranks."
    exit 0
fi

world_size=${GC_MOE_NUM_GPUS:-4}
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    world_size=$1
    shift
fi
stage=both
case "${1:-}" in
    test|bench|both) stage=$1; shift ;;
    benchmark) stage=bench; shift ;;
    all) shift ;;
esac
if [[ ! "$world_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPU count must be a positive integer" >&2
    exit 2
fi
if [[ "$stage" != bench ]] && (( world_size != 4 )); then
    echo "The ECO accuracy suite requires four ranks" >&2
    exit 2
fi

models_csv=${GC_MOE_MODELS:-glm5.2,dsv4.1-flash}
extra_args=()
while (( $# )); do
    case "$1" in
        --models) models_csv=${2:?--models requires a comma-separated model list}; shift ;;
        --models=*) models_csv=${1#--models=} ;;
        *) extra_args+=("$1") ;;
    esac
    shift
done
IFS=',' read -r -a models <<< "$models_csv"
for model in "${models[@]}"; do
    case "$model" in
        glm5.2|dsv4.1-flash) ;;
        *) echo "Unknown model '$model' (expected glm5.2 or dsv4.1-flash)" >&2; exit 2 ;;
    esac
done
if [[ -z "$models_csv" ]]; then
    echo "Select at least one model" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PATH=/opt/conda310/bin:/usr/local/cuda/bin:/usr/local/cmake/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

nodes=${GC_MOE_NUM_NODES:-1}
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ ]] || (( world_size % nodes != 0 )); then
    echo "GC_MOE_NUM_NODES must divide the GPU count" >&2
    exit 2
fi
local_ranks=$(( world_size / nodes ))
rendezvous=(--standalone)
if (( nodes > 1 )); then
    rendezvous=(--nnodes "$nodes" --node_rank "${GC_MOE_NODE_RANK:?set the node rank}"
                --master_addr "${GC_MOE_MASTER_ADDR:?set the rendezvous address}")
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
    if (( ${#visible_gpus[@]} < local_ranks )); then
        echo "Fewer visible GPUs than local ranks ($local_ranks)" >&2
        exit 2
    fi
else
    visible_gpus=()
    for (( gpu=0; gpu<local_ranks; gpu++ )); do
        visible_gpus+=("$gpu")
    done
fi
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${visible_gpus[*]:0:local_ranks}")

# Use a short path for the symmetric-memory Unix sockets.
if [[ -n "${TMPDIR:-}" && ${#TMPDIR} -gt 40 ]]; then
    mkdir -p "$TMPDIR"
    exec {tmp_fd}<"$TMPDIR"
    export TMPDIR="/proc/$$/fd/$tmp_fd"
fi
result_dir=${GC_MOE_RESULT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/gc-moe-eco${suffix}-results.XXXXXX")}
mkdir -p "$result_dir"
echo "Results: $result_dir"

wait_gpus_idle() {
    local free_mib=${GC_MOE_GPU_IDLE_MIN_FREE_MIB:-51200}
    local idle_since=0 now snapshot processes
    echo "Waiting for GPUs [$CUDA_VISIBLE_DEVICES] to be idle for 10s"
    while :; do
        snapshot=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits)
        processes=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader,nounits)
        now=$(date +%s)
        if [[ -z "$processes" ]] && awk -F, -v ranks="$local_ranks" -v free="$free_mib" '
            NF != 2 || $1 !~ /^[[:space:]]*0[[:space:]]*$/ ||
                $2 !~ /^[[:space:]]*[0-9]+[[:space:]]*$/ || $2 < free { busy = 1 }
            END { exit (busy || NR != ranks) }
        ' <<< "$snapshot"; then
            if (( idle_since == 0 )); then idle_since=$now; fi
            if (( now - idle_since >= 10 )); then return; fi
        else
            idle_since=0
        fi
        sleep 2
    done
}

launch() {
    local port=$1
    shift
    wait_gpus_idle
    "${GC_MOE_PYTHON_BIN:-/opt/conda310/bin/python}" -m torch.distributed.run \
        "${rendezvous[@]}" --nproc_per_node "$local_ranks" --master_port "$port" "$@"
}

if [[ "$stage" != bench ]]; then
    launch "${GC_MOE_TEST_PORT:-${MASTER_PORT:-29501}}" "tests/sm100/test_gc_moe_eco${suffix}.py" "${test_args[@]}"
fi
if [[ "$stage" != test ]]; then
    for model in "${models[@]}"; do
        case "$model" in
            glm5.2) hidden=6144; intermediate=2048; experts=256; topk=8; shared_k=128 ;;
            dsv4.1-flash) hidden=5120; intermediate=2304; experts=384; topk=6; shared_k=32 ;;
        esac
        if (( experts % world_size != 0 )); then
            echo "$model has $experts experts, which must divide evenly across $world_size ranks" >&2
            exit 2
        fi
        shared_args=()
        if [[ "$suffix" == _se ]]; then
            shared_args=(--num-shared-experts 1 --shared-weight-gran-k "$shared_k")
        fi
        echo "Benchmarking $model on $world_size GPUs"
        launch "${GC_MOE_BENCH_PORT:-29502}" "benchmarks/sm100/benchmark_gc_moe_eco${suffix}.py" \
            --hidden "$hidden" --intermediate-hidden "$intermediate" \
            --num-experts "$experts" --num-topk "$topk" "${shared_args[@]}" \
            --calls 1 \
            --output-json "$result_dir/_performance_results_${model}_gc_eco${suffix}_decode.json" \
            "${extra_args[@]}"
    done
fi
