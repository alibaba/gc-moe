"""Four-rank ECO CUDA regressions with fused shared experts."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.sm100.test_gc_moe_eco import _Case, _check_gpu


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    _check_gpu((
        _Case(32, hidden=4096, shared=1, placements=5),
        _Case(128, hidden=4096, shared=1),
    ))


if __name__ == '__main__':
    main()
