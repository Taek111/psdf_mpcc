"""Compare exhaustive GJK/EPA CPU and PSDF v2 CUDA Graph maze navigation."""

import argparse
import csv
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[2]
sys.path.insert(0, str(ROOT))

MODES = {
    "gjk_exhaustive_cpu": ("gjk", "cpu"),
    "v2_cuda_graph": ("psdf", "cuda"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--trials", type=int, default=3)
    cli = parser.parse_args()
    optimizer_type, device = MODES[cli.mode]
    use_graph = optimizer_type == "psdf"

    import casadi
    import numpy as np
    import torch
    import test_nmpc
    from control.gjk_optimizer import GJKOptimizer
    from control.psdf_optimizer import PSDFOptimizer, PSDFOptimizerParam

    output_dir = RUN_DIR / cli.mode
    output_dir.mkdir()
    args = test_nmpc.build_parser().parse_args([
        "-c", str(RUN_DIR / "experiment.yaml"),
        "--results-dir", str(output_dir / "results"),
        "--trials", str(cli.trials),
    ])
    config = test_nmpc.load_runtime_config(args.config)
    config["test_configs"][0]["optimizer_type"] = optimizer_type
    config["psdf"] = {"device": device, "use_cuda_graph": use_graph}
    if device == "cuda":
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    (output_dir / "environment.json").write_text(json.dumps({
        "mode": cli.mode,
        "gjk_obstacle_search": "exhaustive, with one pairwise query per obstacle",
        "gjk_optimizer_sha256": sha256(
            (ROOT / "control" / "gjk_optimizer.py").read_bytes()
        ).hexdigest(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "casadi": casadi.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch_threads": torch.get_num_threads(),
        "diagnostic_pose_query": "disabled uniformly by the comparison harness",
        "environment": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MPLBACKEND",
        )},
        "timing_scope": {
            "trial_wall_s": "run_single_test including initialization, navigation and cleanup",
            "initial_setup_s": "first optimizer.setup including acados code generation",
            "solve_nlp_s": "get_params, acados solver.solve and surrounding parameter work",
            "query_s": "get_params over N+1 poses including transfers and first-time capture",
            "acados_s": "acados solver.solve using optimizer's own recorded clock",
        },
    }, indent=2) + "\n")

    samples = []
    graph_counts = {"queries": 0, "captures": 0, "replays": 0}
    obstacle_counts = set()
    slots = {}
    query_s = initial_setup_s = None
    optimizer_class = PSDFOptimizer if use_graph else GJKOptimizer
    original_init = optimizer_class.initialize_distance_query
    original_param = PSDFOptimizerParam.__init__
    original_setup = optimizer_class.setup
    original_solve = optimizer_class.solve_nlp
    original_trial = test_nmpc.run_single_test

    @wraps(original_param)
    def initialize_param(self):
        original_param(self)
        self.use_debug = False

    @wraps(original_init)
    def initialize_ped(self, *args, **kwargs):
        result = original_init(self, *args, **kwargs)
        if torch.device(getattr(self, "device", "cpu")).type != device:
            raise RuntimeError(f"Expected {device}, got {self.device}")
        if use_graph:
            slots.update(psdf_clusters=self.psdf_wrapper.K_max, psdf_edges_per_cluster=self.psdf_wrapper.E_max)
        get_params = self.ped_model.get_params

        @wraps(get_params)
        def timed_get_params(poses):
            nonlocal query_s
            graph_before = use_graph and self.psdf_wrapper._graph is not None
            started = perf_counter()
            try:
                params = get_params(poses)
            finally:
                query_s = perf_counter() - started
            if use_graph:
                obstacle_counts.add(self.psdf_wrapper.active_clusters)
                graph_counts["queries"] += 1
                if self.psdf_wrapper._graph is not None:
                    graph_counts["captures"] += int(not graph_before)
                    graph_counts["replays"] += 1
            else:
                obstacle_counts.add(len(self.ped_model._polygons))
            return params

        self.ped_model.get_params = timed_get_params
        return result

    @wraps(original_setup)
    def timed_setup(self, *args, **kwargs):
        nonlocal initial_setup_s
        if self._is_initialized:
            return original_setup(self, *args, **kwargs)
        started = perf_counter()
        try:
            return original_setup(self, *args, **kwargs)
        finally:
            initial_setup_s = perf_counter() - started

    @wraps(original_solve)
    def timed_solve(self):
        nonlocal query_s
        query_s = None
        before = len(self.solver_times)
        started = perf_counter()
        try:
            return original_solve(self)
        finally:
            elapsed = perf_counter() - started
            recorded = len(self.solver_times) > before
            samples.append({
                "step": len(samples) + 1,
                "query_s": query_s,
                "solve_nlp_s": elapsed,
                "acados_s": self.solver_times[-1] if recorded else None,
                "acados_status": int(self.solver.status) if recorded else None,
            })

    PSDFOptimizerParam.__init__ = initialize_param
    optimizer_class.initialize_distance_query = initialize_ped
    optimizer_class.setup = timed_setup
    optimizer_class.solve_nlp = timed_solve
    test_nmpc.simulation_mpc._get_current_psdf_for_logging = staticmethod(lambda *_: np.nan)

    with (output_dir / "trial_timing.csv").open("x", newline="") as trials_file, (
        output_dir / "step_timing.csv"
    ).open("x", newline="") as steps_file:
        trials = csv.DictWriter(trials_file, fieldnames=(
            "mode", "seed", "status", "simulation_s", "trial_wall_s",
            "initial_setup_s", "measured_steps", "failure_reason", "error",
        ))
        steps = csv.DictWriter(steps_file, fieldnames=(
            "mode", "seed", "step", "query_s", "solve_nlp_s", "acados_s", "acados_status",
        ))
        trials.writeheader()
        steps.writeheader()

        @wraps(original_trial)
        def timed_trial(run_args, run_config, **kwargs):
            nonlocal initial_setup_s
            initial_setup_s = None
            samples.clear()
            identity = {"mode": cli.mode, "seed": run_args.start_seed}
            print(f"Starting {identity}", flush=True)
            for key in graph_counts:
                graph_counts[key] = 0
            obstacle_counts.clear()
            slots.clear()
            started = perf_counter()
            result = original_trial(run_args, run_config, **kwargs)
            elapsed = perf_counter() - started
            trials.writerow({
                **identity,
                "status": result.get("status"),
                "simulation_s": result.get("final_time"),
                "trial_wall_s": elapsed,
                "initial_setup_s": initial_setup_s,
                "measured_steps": len(samples),
                "failure_reason": result.get("failure_reason"),
                "error": result.get("error"),
            })
            steps.writerows({**identity, **sample} for sample in samples)
            trials_file.flush()
            steps_file.flush()
            with (output_dir / "obstacle_counts.jsonl").open("a") as obstacle_file:
                obstacle_file.write(json.dumps({
                    **identity, "active_obstacles": sorted(obstacle_counts), **slots,
                }) + "\n")
            if use_graph:
                print(f"CUDA Graph {identity}: {graph_counts}", flush=True)
                with (output_dir / "graph_activity.jsonl").open("a") as graph_file:
                    graph_file.write(json.dumps({**identity, **graph_counts}) + "\n")
                if result.get("status") == "success":
                    assert graph_counts["captures"] == 1
                    assert graph_counts["replays"] == graph_counts["queries"] == len(samples)
            print(f"Finished {identity}: {result.get('status')} in {elapsed:.2f} s", flush=True)
            return result

        test_nmpc.run_single_test = timed_trial
        test_nmpc.run_trial_batch(args, config)


if __name__ == "__main__":
    main()
