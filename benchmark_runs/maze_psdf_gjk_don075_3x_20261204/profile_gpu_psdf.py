"""Measure the original PSDF query on the same 17 maze rectangles and 16 poses."""

import argparse
import cProfile
import csv
import io
import json
from pathlib import Path
import pstats
import sys
from time import perf_counter

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

import casadi as ca
from l4casadi.realtime import RealTimeL4CasADi
from l4casadi.realtime.sensitivities import batched_jacobian
import numpy as np
import torch

from models.dd import DifferentialDriveRectangleGeometry
from benchmark_runs.maze_psdf_v2_graph_20261205.legacy_psdf_wrapper import psdfWrapper
from sim.simulation_mpc import simulation_mpc


def time_call(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1000.0


def time_first_query(query, device, timing_log):
    was_imported = "torch._dynamo" in sys.modules
    profiler = cProfile.Profile()
    profiler.enable()
    result, elapsed = time_call(query, device)
    profiler.disable()
    report = io.StringIO()
    pstats.Stats(profiler, stream=report).sort_stats("cumulative").print_stats(45)
    timing_log.write_text(report.getvalue(), encoding="utf-8")
    return result, {
        "elapsed_ms": elapsed,
        "torch_dynamo_before": was_imported,
        "torch_dynamo_after": "torch._dynamo" in sys.modules,
    }


def summarize(samples):
    return {"mean_ms": float(np.mean(samples)), "p50_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95))}


def measure_dispatch(model, poses, repeat):
    inputs = torch.as_tensor(poses, dtype=torch.float32, device="cuda")

    def differentiate():
        return batched_jacobian(model, inputs, return_func_output=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(5):
            reference = differentiate()
    torch.cuda.synchronize()
    results = {"eager": summarize([time_call(differentiate, "cuda")[1] for _ in range(repeat)])}
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = differentiate()
        graph.replay()
        torch.cuda.synchronize()
        for expected, actual in zip(reference, captured):
            torch.testing.assert_close(expected, actual)
        results["cuda_graph"] = summarize([time_call(graph.replay, "cuda")[1] for _ in range(repeat)])
    except RuntimeError as error:
        results["cuda_graph_error"] = str(error)

    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profile:
            differentiate()
            torch.cuda.synchronize()
        events = profile.events()
        gpu_events = [e for e in events if e.device_type.name == "CUDA"]
        results["trace"] = {
            "gpu_events": len(gpu_events),
            "gpu_event_total_ms": sum(e.device_time_total for e in gpu_events) / 1000.0,
            "cuda_launch_kernel_calls": sum(e.name == "cudaLaunchKernel" for e in events),
        }
    except RuntimeError as error:
        results["trace_error"] = str(error)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--dispatch-only", action="store_true")
    args = parser.parse_args()
    previous_dir = RUN_DIR.with_name("maze_psdf_gjk_3x_20261204")
    with (previous_dir / "results" / "trial_results.csv").open(newline="") as f:
        first_trial = next(csv.DictReader(f))
    pose = [float(first_trial[key]) for key in ("initial_x", "initial_y", "initial_theta")]
    poses = np.repeat(np.asarray(pose)[None, :], 16, axis=0)
    _, _, _, regions = simulation_mpc().create_env("maze", {})
    obstacles = [torch.as_tensor(region.get_ccw_vertices(), dtype=torch.float32)
                 for region in regions]
    others = [p.roll(-1, dims=0) for p in obstacles]
    footprint = DifferentialDriveRectangleGeometry(length=0.15, width=0.127, rear_dist=0.0)
    vertices = footprint._region.get_ccw_vertices()
    start = perf_counter()
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    report = {
        "obstacles": len(obstacles), "edges_per_obstacle": [len(p) for p in obstacles],
        "horizon_poses": len(poses), "footprint_width_m": 0.127,
        "input_pose": pose, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda_first_tensor_ms": 1000.0 * (perf_counter() - start), "cases": {},
    }

    reference = None
    cases = [("cuda", 100), ("cuda", 4)]
    if not args.dispatch_only:
        cases += [("cpu", 100), ("cpu", 4)]
    for device, edges in cases:
        key = f"{device}_E{edges}"
        model = psdfWrapper(torch.as_tensor(vertices, dtype=torch.float32, device=device),
                           K_max=20, E_max=edges, device=device)
        model.update_edge_clusters(obstacles, others)
        if args.dispatch_only:
            report["cases"][key] = measure_dispatch(model, poses, args.repeat)
            print(key, json.dumps(report["cases"][key]), flush=True)
            continue
        backend = RealTimeL4CasADi(model, approximation_order=1, device=device)
        _, build_ms = time_call(lambda: backend(ca.MX.sym("pose", 3)), device)
        query = lambda: backend.get_params(poses)
        if reference is None:
            reference, first = time_first_query(query, device, RUN_DIR / "gpu_first_query_profile.txt")
        else:
            output, elapsed = time_call(query, device)
            np.testing.assert_allclose(output, reference, rtol=1e-5, atol=1e-6)
            first = {"elapsed_ms": elapsed, "max_parameter_delta": float(np.max(np.abs(output - reference)))}

        inputs = torch.as_tensor(poses, dtype=torch.float32, device=device)
        def forward():
            with torch.no_grad():
                return model(inputs)

        def differentiate():
            return batched_jacobian(model, inputs, return_func_output=True)

        functions = {
            "forward_only": forward,
            "value_and_jacobian_on_device": differentiate,
            "get_params": query,
        }
        for fn in functions.values():
            for _ in range(3):
                time_call(fn, device)
        stats = {name: summarize([time_call(fn, device)[1] for _ in range(args.repeat)])
                 for name, fn in functions.items()}
        report["cases"][key] = {"first_symbolic_setup_ms": build_ms, "first_query_ms": first,
                                "steady": stats}
        print(key, json.dumps(report["cases"][key]), flush=True)
    filename = "gpu_psdf_dispatch.json" if args.dispatch_only else "gpu_psdf_profile.json"
    (RUN_DIR / filename).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
