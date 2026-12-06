"""ECO CUDA regressions with fused shared experts on four or eight ranks."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.sm100.test_gc_moe_eco import _Case, _check_gpu


def _shared_cases(ranks: int) -> tuple[_Case, ...]:
    return (
        _Case(32, hidden=4096, shared=1, placements=5),
        _Case(128, hidden=4096, shared=1),
        _Case((0, 33) * (ranks // 2), shared=1),
        _Case(33, topk=8, hidden=6144, intermediate=2048, logical=256, physical=288,
              shared=1, block_m=0),
        _Case(33, topk=6, hidden=5120, intermediate=2304, logical=384, physical=416,
              shared=1, block_m=0, shared_weight_gran_k=32),
        _Case(17, shared=1, shared_weight_gran_k=32, all_routes_invalid=True),
    )


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    _check_gpu(_shared_cases)


if __name__ == '__main__':
    main()
