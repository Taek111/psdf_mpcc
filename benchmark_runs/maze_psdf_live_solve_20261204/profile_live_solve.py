"""Profile the unmodified PSDF solve flow and replay its actual pose batches."""

import csv
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

from acados_template import AcadosOcpSolver
import l4casadi.realtime.realtime_l4casadi as realtime
import numpy as np
import torch

import test_nmpc
from control.psdf_optimizer import PSDFOptimizer, PSDFOptimizerParam


def summarize_ms(samples):
    values = 1000 * np.asarray(samples, dtype=float)
    return {"mean_ms": float(values.mean()), "p50_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def replay_queries(backend, pose_batches):
    samples = {}
    names = ("one_pose_forward", "horizon_forward", "one_pose_get_params", "horizon_get_params")
    for rep in range(48):
        poses = pose_batches[10 + (rep * 7) % (len(pose_batches) - 10)]
        pose_gpu = torch.as_tensor(poses, dtype=torch.float32, device="cuda")
        cases = {
            "one_pose_forward": lambda: backend.model(pose_gpu[:1]),
            "horizon_forward": lambda: backend.model(pose_gpu),
            "one_pose_get_params": lambda: backend.get_params(poses[:1]),
            "horizon_get_params": lambda: backend.get_params(poses),
        }
        for i in range(len(names)):
            name = names[(i + rep) % len(names)]
            torch.cuda.synchronize()
            with torch.no_grad():
                start = perf_counter()
                cases[name]()
                returned = perf_counter()
                torch.cuda.synchronize()
                finished = perf_counter()
            if rep >= 4:
                samples.setdefault(name, []).append((returned - start, finished - start))
    return {name: {"host_return": summarize_ms([s[0] for s in times]),
                   "synchronized": summarize_ms([s[1] for s in times])}
            for name, times in samples.items()}


def main():
    config_file = RUN_DIR.with_name("maze_psdf_gjk_don075_3x_20261204") / "experiment.yaml"
    args = test_nmpc.build_parser().parse_args([
        "-c", str(config_file), "--results-dir", str(RUN_DIR / "results"), "--trials", "1",
    ])
    config = test_nmpc.load_runtime_config(args.config)
    config["test_configs"] = [c for c in config["test_configs"] if c["optimizer_type"] == "psdf"]
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    samples = []
    pose_batches = []
    active = None
    pending = {}
    backend = None
    query_start = jacobian_end = inner_end = forward_start = 0.0
    original_init = PSDFOptimizer.initialize_distance_query
    original_param_init = PSDFOptimizerParam.__init__
    original_solve_nlp = PSDFOptimizer.solve_nlp
    native_stats = ("time_tot", "time_lin", "time_qp", "time_qp_solver_call")

    def forward_entry(module, inputs):
        nonlocal forward_start
        if active is not None:
            forward_start = perf_counter()
            active["forward_calls"] = active.get("forward_calls", 0) + 1
            active["forward_logical_shape"] = str(tuple(inputs[0].shape))

    def forward_exit(module, inputs, result):
        if active is not None:
            active["forward_host_s"] = perf_counter() - forward_start

    def initialize_gpu(self, system, obstacles, E_max=100, K_max=20, device="cpu"):
        nonlocal backend
        original_init(self, system, obstacles, E_max=E_max, K_max=K_max, device="cuda")
        assert self.psdf_wrapper.device.type == "cuda"
        backend = self.ped_model
        self.psdf_wrapper.register_forward_pre_hook(forward_entry)
        self.psdf_wrapper.register_forward_hook(forward_exit)

    def initialize_param(self):
        original_param_init(self)
        self.use_debug = False

    def measure_pending(fn, key):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            pending[key] = pending.get(key, 0.0) + perf_counter() - start
            return result
        return wrapped

    def time_acados_get(fn):
        def wrapped(self, stage, field):
            target = active if field == "x" else None
            if active is None and field == "u" and samples:
                target = samples[-1]
            if target is None:
                return fn(self, stage, field)
            key = "get_state" if field == "x" else "get_control_after_solve"
            start = perf_counter()
            result = fn(self, stage, field)
            elapsed = perf_counter() - start
            target[key + "_s"] = target.get(key + "_s", 0.0) + elapsed
            target[key + "_calls"] = target.get(key + "_calls", 0) + 1
            return result
        return wrapped

    def time_acados_set(fn):
        def wrapped(self, stage, field, value):
            if active is None:
                return fn(self, stage, field, value)
            key = "set_parameters" if field == "p" else "set_initial_bounds"
            start = perf_counter()
            result = fn(self, stage, field, value)
            elapsed = perf_counter() - start
            active[key + "_s"] = active.get(key + "_s", 0.0) + elapsed
            active[key + "_calls"] = active.get(key + "_calls", 0) + 1
            return result
        return wrapped

    def time_acados_solve(fn):
        def wrapped(self):
            start = perf_counter()
            status = fn(self)
            if active is not None:
                active["acados_solve_s"] = perf_counter() - start
                active["status"] = int(status)
            return status
        return wrapped

    def time_params(fn):
        def wrapped(self, poses):
            nonlocal query_start
            if active is None:
                return fn(self, poses)
            active["query_calls"] = active.get("query_calls", 0) + 1
            active["horizon_poses"] = len(poses)
            query_start = perf_counter()
            result = fn(self, poses)
            end = perf_counter()
            active["get_params_s"] = end - query_start
            active["pack_numpy_s"] = end - inner_end
            pose_batches.append(poses.copy())
            return result
        return wrapped

    def time_inner(fn):
        def wrapped(self, poses):
            nonlocal inner_end
            if active is None:
                return fn(self, poses)
            active["input_tensor_and_upload_s"] = perf_counter() - query_start
            result = fn(self, poses)
            inner_end = perf_counter()
            active["download_and_pending_gpu_s"] = inner_end - jacobian_end
            return result
        return wrapped

    def time_jacobian(fn):
        def wrapped(*args, **kwargs):
            nonlocal jacobian_end
            if active is None:
                return fn(*args, **kwargs)
            start = perf_counter()
            result = fn(*args, **kwargs)
            jacobian_end = perf_counter()
            active["batched_jacobian_host_s"] = jacobian_end - start
            return result
        return wrapped

    def time_solve_nlp(self):
        nonlocal active
        active = {"step": len(samples), **pending}
        pending.clear()
        start = perf_counter()
        try:
            return original_solve_nlp(self)
        finally:
            active["solve_nlp_s"] = perf_counter() - start
            if "status" in active:
                for field in native_stats:
                    active[f"acados_{field}_s"] = float(self.solver.get_stats(field))
                # This SQP_RTI build accumulates integration time across calls.
                cumulative = float(self.solver.get_stats("time_sim"))
                previous = samples[-1].get("acados_time_sim_cumulative_s", 0.0) if samples else 0.0
                active["acados_time_sim_cumulative_s"] = cumulative
                active["acados_time_sim_delta_s"] = cumulative - previous
            samples.append(active)
            active = None

    def time_diagnostic(fn):
        def wrapped(optimizer, pose):
            start = perf_counter()
            result = fn(optimizer, pose)
            if samples:
                samples[-1]["psdf_diagnostic_after_solve_s"] = perf_counter() - start
            return result
        return wrapped

    PSDFOptimizer.initialize_distance_query = initialize_gpu
    PSDFOptimizerParam.__init__ = initialize_param
    PSDFOptimizer.setup = measure_pending(PSDFOptimizer.setup, "setup_before_solve_s")
    PSDFOptimizer.update_obstacles = measure_pending(PSDFOptimizer.update_obstacles, "obstacle_update_before_solve_s")
    PSDFOptimizer.solve_nlp = time_solve_nlp
    AcadosOcpSolver.get = time_acados_get(AcadosOcpSolver.get)
    AcadosOcpSolver.set = time_acados_set(AcadosOcpSolver.set)
    AcadosOcpSolver.solve = time_acados_solve(AcadosOcpSolver.solve)
    realtime.RealTimeL4CasADi.get_params = time_params(realtime.RealTimeL4CasADi.get_params)
    realtime.RealTimeL4CasADi._get_params = time_inner(realtime.RealTimeL4CasADi._get_params)
    realtime.batched_jacobian = time_jacobian(realtime.batched_jacobian)
    sim = test_nmpc.simulation_mpc
    sim._get_current_psdf_for_logging = staticmethod(time_diagnostic(sim._get_current_psdf_for_logging))

    outcomes = test_nmpc.run_trial_batch(args, config)
    columns = list(dict.fromkeys(key for row in samples for key in row))
    with (RUN_DIR / "live_solve_components.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(samples)
    assert backend is not None and len(pose_batches) > 10 and len(samples) == len(pose_batches)
    steady = [row for row in samples[1:] if row["status"] == 0]
    assert all(row["forward_calls"] == 1 and row["query_calls"] == 1 for row in steady)
    phase_summary = {key: summarize_ms([row[key] for row in steady])
                     for key in columns if key.endswith("_s") and not key.endswith("_cumulative_s")}
    report = {
        "status": outcomes[0]["status"], "simulation_s": outcomes[0]["final_time"],
        "gpu": torch.cuda.get_device_name(), "measured_steps": len(samples),
        "steady_successful_steps": len(steady), "first_step": samples[0],
        "steady_components": phase_summary,
        "replay": replay_queries(backend, pose_batches),
    }
    (RUN_DIR / "live_solve_profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
