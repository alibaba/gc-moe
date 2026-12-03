"""Multi-GPU ECO GC MoE decode benchmark with fused shared experts."""

if __package__:
    from .benchmark_gc_moe_eco import _make_parser, _run_benchmark
else:
    from benchmark_gc_moe_eco import _make_parser, _run_benchmark


def main() -> None:
    parser = _make_parser(__doc__)
    parser.add_argument("--num-shared-experts", type=int, default=1)
    parser.add_argument("--shared-weight-gran-k", type=int, choices=(32, 128), default=128)
    parser.add_argument("--shared-block-m", type=int, default=0,
                        help="Pin shared-expert block M (0: heuristic).")
    parser.add_argument("--shared-single-wave", action="store_true",
                        help="Widen shared block M so W1 and W2 fit in a single compute wave.")
    parser.set_defaults(output_json="results/_performance_results_gc_eco_se.json")
    args = parser.parse_args()
    if args.num_shared_experts < 1:
        parser.error("the fused SE benchmark requires --num-shared-experts >= 1")
    _run_benchmark(parser, args)


if __name__ == "__main__":
    main()
