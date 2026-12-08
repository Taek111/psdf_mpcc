#!/usr/bin/env python3
"""Run the five-controller maze protocol in docs/maze_controller_benchmark.md."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
METHODS = {
    "obca": ("obca", None),
    "dcbf": ("dcbf", None),
    "psdf_gpu": ("psdf", "cuda"),
    "psdf_cpu": ("psdf", "cpu"),
    "gjk": ("gjk", "cpu"),
}
DT = 0.1
SIMULATION_TIME = 60.0
ASTAR_MARGIN = 0.03
CONFIG = {
    "rectangle_geometry": {"length": 0.150, "width": 0.075},
    "localization_error": {"enabled": False},
    "trial_failure_criteria": {
        "enabled": True,
        "movement_window_sec": 4.0,
        "movement_threshold": 0.03,
        "max_consecutive_solver_failures": 20,
    },
}
START_PERTURBATION = {
    "enabled": True,
    "position_std": 0.05,
    "heading_std_deg": float(np.rad2deg(0.10)),
    "max_sigma": 3.0,
    "min_clearance": 0.010,
    "max_attempts": 1000,
}
MILLISECONDS_FIELDS = ("computation_mean_ms", "computation_p95_ms")
TRIAL_FIELDS = (
    "method", "seed", "status", "failure_reason", "final_time_s",
    "start_x_m", "start_y_m", "start_theta_rad", "start_pose_matches",
    "reference_path_matches", "pose_samples", "tracking_rmse_m",
    "minimum_clearance_m", "first_control_ms", "timed_successful_steps",
    *MILLISECONDS_FIELDS, "query_device", "cuda_graph_captured", "backend_verified",
)
STEP_FIELDS = (
    "method", "seed", "step", "simulation_time_s", "elapsed_ms", "first_call",
    "input_returned", "raw_status", "status_code", "success", "solver_called",
)
SUMMARY_FIELDS = (
    "method", "expected_trials", "recorded_trials", "completed_trials",
    "missing_seeds", "duplicate_seeds", "success", "failure", "timeout", "error",
    "interrupted", "success_rate", "tracking_rmse_mean_m", "rmse_trials",
    "minimum_clearance_m", "clearance_trials", "timed_successful_steps",
    *MILLISECONDS_FIELDS, "trials_with_timing", "pose_path_verified_trials",
    "pose_path_mismatches", "backend_verified_trials", "backend_mismatches",
)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_scenario(output_dir, seeds):
    from models.dd import (
        DifferentialDriveDynamics,
        DifferentialDriveMultipleGeometry,
        DifferentialDriveRectangleGeometry,
        DifferentialDriveStates,
        DifferentialDriveSystem,
    )
    from planning.path_generator.search_path_generator import AstarLoSPathGenerator
    from sim.simulation_mpc import simulation_mpc
    from sim.start_perturbation import sample_start_pose

    nominal, goal, grid, obstacles = simulation_mpc().create_env("maze")
    geometry = DifferentialDriveMultipleGeometry()
    geometry.add_geometry(DifferentialDriveRectangleGeometry(
        **CONFIG["rectangle_geometry"], rear_dist=0.0,
    ))
    system = DifferentialDriveSystem(
        DifferentialDriveStates(nominal.copy()), geometry, DifferentialDriveDynamics(), dt=DT,
    )
    planner = AstarLoSPathGenerator(grid, quad=False, margin=ASTAR_MARGIN)
    path = planner.generate_path(system, obstacles, goal)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Maze planner did not produce a finite XY polyline")

    def pose_fields(prefix, pose):
        return dict(zip(
            (f"{prefix}_x_m", f"{prefix}_y_m", f"{prefix}_theta_rad"), pose,
        ))

    starts = {}
    rows = []
    for seed in seeds:
        pose, info = sample_start_pose(
            nominal, geometry, obstacles, grid[0], {**START_PERTURBATION, "seed": seed},
        )
        starts[seed] = pose
        rows.append({
            "seed": seed,
            **pose_fields("nominal", info["nominal_pose"]),
            **pose_fields("start", pose),
            **pose_fields("delta", info["delta_pose"]),
            "initial_clearance_m": info["initial_clearance"],
            "attempts": info["attempts"],
        })
    write_csv(output_dir / "start_poses.csv", rows[0], rows)
    write_csv(output_dir / "reference_path.csv", ("x_m", "y_m"), (
        {"x_m": x, "y_m": y} for x, y in path
    ))
    polygons = [region.get_ccw_vertices() for region in geometry.equiv_rep()]
    walls = [obstacle.get_ccw_vertices() for obstacle in obstacles]
    return starts, path, (polygons, walls, grid[0])


def tracking_rmse(poses, path):
    segments = np.diff(path, axis=0)
    squared_lengths = np.sum(segments ** 2, axis=1)
    offsets = poses[:, None, :2] - path[None, :-1, :]
    fraction = np.divide(
        np.sum(offsets * segments, axis=2), squared_lengths,
        out=np.zeros(offsets.shape[:2]), where=squared_lengths > 0,
    )
    residuals = offsets - np.clip(fraction, 0, 1)[..., None] * segments
    return float(np.sqrt(np.min(np.sum(residuals ** 2, axis=2), axis=1).mean()))


def time_statistics(samples):
    if not len(samples):
        return dict.fromkeys(MILLISECONDS_FIELDS)
    return {
        "computation_mean_ms": float(np.mean(samples)),
        "computation_p95_ms": float(np.percentile(samples, 95)),
    }


def inspect_backend(controller, optimizer_type, device, has_control_input):
    if device is None or controller is None:
        return {}
    optimizer = controller._optimizer
    if optimizer_type == "gjk":
        if optimizer.ped_model is None:
            return {}
        return {"query_device": "cpu", "cuda_graph_captured": False, "backend_verified": True}

    wrapper = optimizer.psdf_wrapper
    if wrapper is None:
        return {}
    captured = wrapper._graph is not None
    matches_device = wrapper.device.type == device
    if device == "cuda":
        verified = matches_device and captured
        if matches_device and not captured and not has_control_input:
            verified = None
    else:
        verified = matches_device and wrapper._graph_batch_size is None and not captured
    return {
        "query_device": str(wrapper.device),
        "cuda_graph_captured": captured,
        "backend_verified": verified,
    }


def navigate(test_sim, optimizer_type, config, start, path):
    from test_nmpc import failed_trial_result

    interrupt_requested = False

    def handle_sigint(signum, frame):
        nonlocal interrupt_requested
        interrupt_requested = True
        raise KeyboardInterrupt

    previous_sigint = signal.signal(signal.SIGINT, handle_sigint)
    try:
        try:
            test_sim.mpc_test(
                "maze", "rectangle", optimizer_type=optimizer_type,
                simulation_time=SIMULATION_TIME, config=config,
                initial_pose=start, reference_path=path, record_control_steps=True,
            )
            outcome = test_sim.last_run_outcome
        except KeyboardInterrupt:
            interrupt_requested = True
        except Exception as exc:
            if not interrupt_requested:
                outcome = failed_trial_result(test_sim, exc)
        if interrupt_requested:
            return {"status": "interrupted", "failure_reason": "keyboard_interrupt"}
        return outcome
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


def run_trial(method, seed, start, path, geometry):
    from sim.simulation_mpc import simulation_mpc
    from sim.start_perturbation import pose_clearance
    from test_nmpc import cleanup_simulation
    from utils.benchmark_trace import collect_true_poses

    optimizer_type, device = METHODS[method]
    params = {"use_debug": False}
    if device is not None:
        params.update(device=device, use_cuda_graph=device == "cuda")
    config = {**CONFIG, optimizer_type: params}
    test_sim = simulation_mpc()
    try:
        outcome = navigate(test_sim, optimizer_type, config, start, path)
        robot = test_sim.robot
        controller = getattr(robot, "_controller", None)
        steps = getattr(robot, "control_steps", None) or []
        step_rows = []
        for index, step in enumerate(steps):
            step_rows.append({
                "method": method, "seed": seed, "step": index,
                "first_call": index == 0,
                **{key: step.get(key) for key in (
                    "simulation_time_s", "input_returned", "raw_status", "status_code",
                    "success", "solver_called",
                )},
                "elapsed_ms": step["elapsed_s"] * 1000,
            })
        times = [step["elapsed_ms"] for step in step_rows[1:] if step["success"] is True]
        poses = collect_true_poses(test_sim)
        observed_path = getattr(robot, "_global_path", None)
        # An unavailable observation is distinct from a measured mismatch.
        has_start = len(poses) > 0
        has_control_input = any(step["input_returned"] for step in step_rows)
        row = {
            "method": method, "seed": seed, "status": outcome["status"],
            "failure_reason": outcome.get("failure_reason"),
            "final_time_s": outcome.get("final_time", robot._system._time if robot else None),
            "start_x_m": poses[0, 0] if has_start else None,
            "start_y_m": poses[0, 1] if has_start else None,
            "start_theta_rad": poses[0, 2] if has_start else None,
            "start_pose_matches": bool(np.array_equal(poses[0], start)) if has_start else None,
            "reference_path_matches": (
                bool(np.array_equal(observed_path, path)) if observed_path is not None else None
            ),
            "pose_samples": len(poses),
            "first_control_ms": step_rows[0]["elapsed_ms"] if step_rows else None,
            "timed_successful_steps": len(times),
            **time_statistics(times),
            **inspect_backend(controller, optimizer_type, device, has_control_input),
        }
        xy_poses = poses[np.isfinite(poses[:, :2]).all(axis=1)]
        finite_poses = poses[np.isfinite(poses).all(axis=1)]
        if len(xy_poses):
            row["tracking_rmse_m"] = tracking_rmse(xy_poses, path)
        if len(finite_poses):
            row["minimum_clearance_m"] = min(pose_clearance(pose, *geometry) for pose in finite_poses)
        parameters = vars(controller._param) if controller is not None else None
        return row, step_rows, times, parameters
    finally:
        cleanup_simulation(test_sim)


def summarize(method, rows, times, seeds):
    completed = [row for row in rows if row["status"] != "interrupted"]
    counts = Counter(row["status"] for row in rows)
    seed_counts = Counter(row["seed"] for row in completed)
    rmse = [row["tracking_rmse_m"] for row in completed if "tracking_rmse_m" in row]
    clearance = [row["minimum_clearance_m"] for row in completed if "minimum_clearance_m" in row]
    pose_path_fields = ("start_pose_matches", "reference_path_matches")
    return {
        "method": method, "expected_trials": len(seeds), "recorded_trials": len(rows),
        "completed_trials": len(completed),
        "missing_seeds": len(set(seeds) - seed_counts.keys()),
        "duplicate_seeds": sum(count - 1 for count in seed_counts.values()),
        **{status: counts[status] for status in ("success", "failure", "timeout", "error", "interrupted")},
        "success_rate": counts["success"] / len(completed) if completed else None,
        "tracking_rmse_mean_m": float(np.mean(rmse)) if rmse else None,
        "rmse_trials": len(rmse),
        "minimum_clearance_m": min(clearance, default=None),
        "clearance_trials": len(clearance),
        "timed_successful_steps": len(times),
        "trials_with_timing": sum(row["timed_successful_steps"] > 0 for row in completed),
        **time_statistics(times),
        "pose_path_verified_trials": sum(all(row[key] is True for key in pose_path_fields) for row in completed),
        "pose_path_mismatches": sum(any(row[key] is False for key in pose_path_fields) for row in completed),
        "backend_verified_trials": sum(row.get("backend_verified") is True for row in completed),
        "backend_mismatches": sum(row.get("backend_verified") is False for row in completed),
    }


def git_output(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def make_manifest(seeds):
    import casadi
    import torch
    from acados_template import AcadosOcpSolver

    if not torch.cuda.is_available():
        raise RuntimeError("The five-controller benchmark requires CUDA for psdf_gpu.")
    index = torch.cuda.current_device()
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "commit": git_output("rev-parse", "HEAD"),
            "working_tree_status": git_output(
                "status", "--short", "--", Path(__file__).name, "docs/maze_controller_benchmark.md",
                "test_nmpc.py", "control", "models", "planning", "sim", "utils",
            ),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "environment": {
            "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
            "torch": str(torch.__version__), "casadi": casadi.__version__,
            "acados_template_path": sys.modules[AcadosOcpSolver.__module__].__file__,
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "cuda_build": torch.version.cuda, "cuda_device": f"cuda:{index}",
            "gpu_name": torch.cuda.get_device_name(index),
            "variables": {key: os.environ.get(key) for key in (
                "ACADOS_SOURCE_DIR", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            )},
        },
        "scenario": {
            **CONFIG,
            "environment": "maze", "dynamics": "differential_drive", "footprint": "rectangle",
            "corridor_width_m": 0.150, "don": 0.50, "dt_s": DT, "simulation_time_s": SIMULATION_TIME,
            "global_planner": "A* + Line of Sight from nominal start", "astar_margin_m": ASTAR_MARGIN,
            "goal_position_tolerance_l1_m": 0.02, "plot": False, "animation": False,
            "seeds": list(seeds), "start_perturbation": START_PERTURBATION,
        },
        "controllers": {
            method: {
                "optimizer_type": optimizer_type, "requested_query_device": device,
                "use_cuda_graph": device == "cuda",
                "solver": "CasADi/IPOPT" if device is None else "acados SQP-RTI",
                "solver_device": "cpu", "parameters": None,
            }
            for method, (optimizer_type, device) in METHODS.items()
        },
        "timing": {
            "clock": "time.perf_counter", "unit": "ms",
            "scope": "generate_control_input, including obstacle update, setup, solve and first input",
            "excludes": "global/local planning, diagnostics, plant integration and result writes",
            "first_call": "recorded separately per trial, including lazy initialization and GPU graph capture",
            "summary": "pooled successful control steps after the first call from completed trials",
        },
    }


def run_benchmark(output_dir, seeds):
    import yaml

    if output_dir.exists():
        raise FileExistsError(f"Choose a new results directory: {output_dir}")
    manifest = make_manifest(seeds)
    output_dir.mkdir(parents=True)
    starts, path, geometry = prepare_scenario(output_dir, seeds)
    for name in ("start_poses.csv", "reference_path.csv"):
        manifest[name] = hashlib.sha256((output_dir / name).read_bytes()).hexdigest()

    trial_rows = {method: [] for method in METHODS}
    pooled_times = {method: [] for method in METHODS}
    interrupted = False
    try:
        with (output_dir / "trial_results.csv").open("x", encoding="utf-8", newline="") as trial_file, (
            output_dir / "control_steps.csv"
        ).open("x", encoding="utf-8", newline="") as step_file:
            trial_writer = csv.DictWriter(trial_file, fieldnames=TRIAL_FIELDS)
            step_writer = csv.DictWriter(step_file, fieldnames=STEP_FIELDS)
            trial_writer.writeheader()
            step_writer.writeheader()
            for method in METHODS:
                for seed in seeds:
                    print(f"\n{method}, seed {seed}", flush=True)
                    row, steps, times, params = run_trial(method, seed, starts[seed], path, geometry)
                    trial_writer.writerow(row)
                    step_writer.writerows(steps)
                    trial_file.flush()
                    step_file.flush()
                    trial_rows[method].append(row)
                    if row["status"] == "interrupted":
                        interrupted = True
                        break
                    pooled_times[method].extend(times)
                    if params is not None:
                        # Parameter ndarrays become plain arrays in the manifest.
                        manifest["controllers"][method]["parameters"] = {
                            key: val.tolist() if isinstance(val, np.ndarray) else val
                            for key, val in params.items()
                        }
                if interrupted:
                    break
    except KeyboardInterrupt:
        interrupted = True

    summary = [
        summarize(method, trial_rows[method], pooled_times[method], seeds)
        for method in METHODS
    ]
    write_csv(output_dir / "summary.csv", SUMMARY_FIELDS, summary)
    for method, rows in trial_rows.items():
        backend = manifest["controllers"][method]
        backend["observed_query_devices"] = sorted({
            row["query_device"] for row in rows if "query_device" in row
        })
        backend["cuda_graph_captured_trials"] = sum(
            row.get("cuda_graph_captured") is True for row in rows
        )

    ocp_params = []
    for method in ("psdf_cpu", "psdf_gpu", "gjk"):
        params = manifest["controllers"][method]["parameters"] or {}
        ocp_params.append({
            key: value for key, value in params.items() if key not in ("device", "use_cuda_graph")
        })
    ocp_params_match = bool(ocp_params[0]) and ocp_params[0] == ocp_params[1] == ocp_params[2]

    coverage_complete = all(row["missing_seeds"] == row["duplicate_seeds"] == 0 for row in summary)
    shared_inputs_verified = all(
        row["pose_path_verified_trials"] == row["completed_trials"] for row in summary
    )
    backends_verified = all(
        row["backend_mismatches"] == 0 and row["backend_verified_trials"] > 0
        for row in summary if METHODS[row["method"]][1] is not None
    )
    manifest["verification"] = {
        "interrupted": interrupted, "seed_coverage_complete": coverage_complete,
        "shared_inputs_verified": shared_inputs_verified, "distance_backends_verified": backends_verified,
        "psdf_and_gjk_ocp_parameters_match": ocp_params_match,
        "by_method": summary,
    }
    with (output_dir / "run_manifest.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(manifest, stream, allow_unicode=True, sort_keys=False)

    print(f"Results: {output_dir}")
    if interrupted:
        return 130
    if not (coverage_complete and shared_inputs_verified and backends_verified and ocp_params_match):
        print("Benchmark verification failed. See summary.csv and run_manifest.yaml.", file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, help="Trials per method, using seeds 0 through N-1.")
    parser.add_argument("--results-dir", type=Path, help="New directory for this run.")
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("--trials must be between 1 and 100")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.results_dir or ROOT / "benchmark_runs" / f"maze_navigation_{timestamp}"
    try:
        return run_benchmark(output_dir.resolve(), range(args.trials))
    except (FileExistsError, ImportError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
