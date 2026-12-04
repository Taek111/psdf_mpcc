"""Re-run the original grid profiler at 10 and 17 obstacles."""

from pathlib import Path
import sys


RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.with_name("psdf_v2_graph_scaling_20261204")))

import profile_scaling as scaling


def keep_grid_prefix(regions, polygons, count):
    if count > len(regions):
        raise ValueError("The requested count exceeds the original grid")
    return regions, polygons


if __name__ == "__main__":
    scaling.RUN_DIR = RUN_DIR / "grid"
    scaling.RUN_DIR.mkdir(exist_ok=False)
    scaling.COUNTS = (10, 17)
    scaling.extend_grid = keep_grid_prefix
    scaling.main()
