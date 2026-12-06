"""Fixed-address online ECO readiness with fused shared experts on four or eight ranks.

  torchrun --standalone --nproc-per-node=8 tests/sm100/test_gc_moe_eco_se_readiness.py

Use --mode eager for the control or --steps 1 for the first A-to-B transition.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.sm100.test_gc_moe_eco_readiness import run_readiness


if __name__ == '__main__':
    run_readiness(shared=1, description=__doc__)
