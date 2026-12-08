"""Record actual B=16 linearization batches during a separate seed-0 maze run."""

from functools import wraps
import argparse
from pathlib import Path
import sys

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2]))

import numpy as np
import test_nmpc
from control.psdf_optimizer import PSDFOptimizer, PSDFOptimizerParam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-run", type=Path, default=RUN_DIR / "capture_run")
    cli = parser.parse_args()
    experiment = RUN_DIR.parent / "navigation" / "experiment.yaml"
    args = test_nmpc.build_parser().parse_args([
        "-c", str(experiment), "--trials", "1", "--results-dir", str(cli.capture_run),
    ])
    config = test_nmpc.load_runtime_config(args.config)
    config["test_configs"][0]["optimizer_type"] = "psdf"
    config["psdf"] = {"device": "cuda", "use_cuda_graph": True}
    snapshots = []
    original_init = PSDFOptimizer.initialize_distance_query
    original_params = PSDFOptimizerParam.__init__

    @wraps(original_init)
    def initialize_ped(optimizer, *init_args, **kwargs):
        result = original_init(optimizer, *init_args, **kwargs)
        query = optimizer.ped_model.get_params

        @wraps(query)
        def record(poses):
            params = query(poses)
            snapshots.append(poses.copy())
            return params

        optimizer.ped_model.get_params = record
        return result

    @wraps(original_params)
    def initialize_params(params):
        original_params(params)
        params.use_debug = False

    PSDFOptimizer.initialize_distance_query = initialize_ped
    PSDFOptimizerParam.__init__ = initialize_params
    test_nmpc.simulation_mpc._get_current_psdf_for_logging = staticmethod(lambda *_: np.nan)
    rows = test_nmpc.run_trial_batch(args, config)
    if len(rows) != 1 or rows[0]["status"] != "success":
        raise RuntimeError(f"Input-capture navigation did not reach the goal: {rows}")
    poses = np.stack(snapshots)
    if poses.ndim != 3 or poses.shape[1:] != (16, 3) or not np.isfinite(poses).all():
        raise RuntimeError(f"Unexpected captured pose batches: {poses.shape}")
    geometry = config["rectangle_geometry"]
    np.savez_compressed(
        RUN_DIR / "poses.npz",
        poses=poses,
        seed=rows[0]["start_seed"],
        length=geometry["length"],
        width=geometry["width"],
    )
    print(f"Captured {len(poses)} actual horizon input batches")


if __name__ == "__main__":
    main()
