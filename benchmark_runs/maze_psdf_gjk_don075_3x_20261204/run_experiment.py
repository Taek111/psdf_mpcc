"""Instrument the legacy MPCs for this experiment without editing controller code."""

import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

import casadi
from l4casadi.realtime import RealTimeL4CasADi
import numpy as np
import torch

import test_nmpc
from control.gjk_optimizer import _GJKPoseDistance
from control.psdf_optimizer import PSDFOptimizer, PSDFOptimizerParam


def main():
    args = test_nmpc.build_parser().parse_args([
        "-c", str(RUN_DIR / "experiment.yaml"),
        "--results-dir", str(RUN_DIR / "results"),
    ])
    config = test_nmpc.load_runtime_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("The GPU PSDF experiment requires CUDA")
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    metadata = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "casadi": casadi.__version__, "numpy": np.__version__, "torch": torch.__version__,
        "psdf_device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "gjk_device": "CPU", "torch_threads": torch.get_num_threads(),
        "environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MPLBACKEND",
        )},
        "timing_scope": {
            "trial_wall_s": "run_single_test including setup/codegen, navigation, and cleanup",
            "initial_setup_s": "first optimizer.setup including acados codegen",
            "solve_nlp_s": "entire solve_nlp including distance parameters and acados",
            "query_s": "get_params over N+1 poses, including packing and device transfers",
            "acados_s": "acados solver.solve",
        },
    }
    (RUN_DIR / "measurement.json").write_text(json.dumps(metadata, indent=2) + "\n")

    samples = []
    query_s = initial_setup_s = None
    original_init = PSDFOptimizer.initialize_distance_query
    original_param_init = PSDFOptimizerParam.__init__
    original_setup = PSDFOptimizer.setup
    original_solve = PSDFOptimizer.solve_nlp
    original_trial = test_nmpc.run_single_test

    def initialize_gpu(self, system, obstacles, E_max=100, K_max=20, device="cpu"):
        original_init(self, system, obstacles, E_max=E_max, K_max=K_max, device="cuda")
        assert self.psdf_wrapper.device.type == "cuda"

    def initialize_param(self):
        original_param_init(self)
        self.use_debug = False

    def timed_setup(self, *args, **kwargs):
        nonlocal initial_setup_s
        if self._is_initialized:
            return original_setup(self, *args, **kwargs)
        start = perf_counter()
        try:
            return original_setup(self, *args, **kwargs)
        finally:
            initial_setup_s = perf_counter() - start

    def timed_query(get_params):
        def wrapped(self, poses):
            nonlocal query_s
            start = perf_counter()
            try:
                # NumPy output completes the GPU calculation and device transfer.
                return get_params(self, poses)
            finally:
                query_s = perf_counter() - start
        return wrapped

    def timed_solve(self):
        nonlocal query_s
        query_s = None
        previous_count = len(self.solver_times)
        start = perf_counter()
        try:
            return original_solve(self)
        finally:
            elapsed = perf_counter() - start
            recorded = len(self.solver_times) > previous_count
            samples.append({
                "step": len(samples), "query_s": query_s, "solve_nlp_s": elapsed,
                "acados_s": self.solver_times[-1] if recorded else None,
                "acados_status": int(self.solver.status) if recorded else None,
            })

    PSDFOptimizer.initialize_distance_query = initialize_gpu
    PSDFOptimizerParam.__init__ = initialize_param
    PSDFOptimizer.setup = timed_setup
    PSDFOptimizer.solve_nlp = timed_solve
    RealTimeL4CasADi.get_params = timed_query(RealTimeL4CasADi.get_params)
    _GJKPoseDistance.get_params = timed_query(_GJKPoseDistance.get_params)
    test_nmpc.simulation_mpc._get_current_psdf_for_logging = staticmethod(lambda *_: np.nan)

    with (RUN_DIR / "trial_timing.csv").open("x", newline="") as trials_file, (
        RUN_DIR / "step_timing.csv"
    ).open("x", newline="") as steps_file:
        trial_writer = csv.DictWriter(trials_file, fieldnames=(
            "method", "seed", "status", "simulation_s", "trial_wall_s", "initial_setup_s",
            "measured_steps", "error",
        ))
        step_writer = csv.DictWriter(steps_file, fieldnames=(
            "method", "seed", "step", "query_s", "solve_nlp_s", "acados_s", "acados_status",
        ))
        trial_writer.writeheader()
        step_writer.writeheader()

        def timed_trial(run_args, run_config, **kwargs):
            nonlocal initial_setup_s
            initial_setup_s = None
            samples.clear()
            identity = {"method": run_args.optimizer_type, "seed": run_args.start_seed}
            print(f"Starting {identity}", file=sys.stderr, flush=True)
            start = perf_counter()
            result = original_trial(run_args, run_config, **kwargs)
            elapsed = perf_counter() - start
            trial_writer.writerow({
                **identity, "status": result.get("status"),
                "simulation_s": result.get("final_time"), "trial_wall_s": elapsed,
                "initial_setup_s": initial_setup_s, "measured_steps": len(samples),
                "error": result.get("error"),
            })
            step_writer.writerows({**identity, **sample} for sample in samples)
            trials_file.flush()
            steps_file.flush()
            print(f"Finished {identity} {result.get('status')} in {elapsed:.2f} s",
                  file=sys.stderr, flush=True)
            return result

        test_nmpc.run_single_test = timed_trial
        test_nmpc.run_trial_batch(args, config)


if __name__ == "__main__":
    main()
