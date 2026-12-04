"""Compare host-to-host collision parameter queries on identical maze inputs."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2]))

import numpy as np
import torch

from control import gjk_optimizer
from control.analytic_psdf_casadi import AnalyticPSDFCasADi
from models.dd import DifferentialDriveRectangleGeometry
from models.geometry_utils import polygon_to_edges
from models.psdf_wrapper import PSDFV2Wrapper
from sim.simulation_mpc import simulation_mpc


K_MAX = 20
E_MAX = 100
GJK = "gjk_cpu"
GRAPH = "v2_cuda_graph"
WARMUP_CALLS = 16


def make_queries(vertices, obstacles, batch_size, gjk):
    wrapper = PSDFV2Wrapper(
        torch.as_tensor(vertices, dtype=torch.float32), K_MAX, E_MAX, device="cuda",
        use_cuda_graph=True, graph_batch_size=batch_size,
    )
    starts, ends = zip(*(polygon_to_edges(obstacle) for obstacle in obstacles))
    wrapper.update_edge_clusters(list(starts), list(ends))
    bridge = AnalyticPSDFCasADi(wrapper, device="cuda")
    if wrapper.active_clusters != len(gjk._polygons):
        raise RuntimeError("The two queries received different obstacle counts")
    return {GJK: gjk.get_params, GRAPH: bridge.get_params}, wrapper


def measure(queries, wrapper, batches, rounds, seed, batch_size):
    samples = []
    graph = None
    for round_index in range(rounds):
        order = (GJK, GRAPH) if round_index % 2 == 0 else (GRAPH, GJK)
        for mode in order:
            query = queries[mode]
            for index in range(WARMUP_CALLS):
                warmup = query(batches[index % len(batches)])
            if warmup.shape != (batch_size, 7) or not np.isfinite(warmup).all():
                raise RuntimeError(f"Unexpected output from {mode}")
            if mode == GRAPH and graph is None:
                graph = wrapper._graph
                if graph is None:
                    raise RuntimeError("CUDA Graph was not captured during warmup")

            for step, pose_batch in enumerate(batches, start=1):
                started = perf_counter_ns()
                params = query(pose_batch)
                elapsed_ms = (perf_counter_ns() - started) / 1e6
                samples.append({
                    "batch_size": batch_size, "round": round_index + 1,
                    "mode": mode, "seed": seed, "nmpc_step": step, "latency_ms": elapsed_ms,
                })
            if params.shape != (batch_size, 7) or not np.isfinite(params).all():
                raise RuntimeError(f"Unexpected output from {mode}")
            if mode == GRAPH and wrapper._graph is not graph:
                raise RuntimeError("The benchmark expected one graph reused for every replay")
    return samples


def narrow_phase_counts(gjk, horizons):
    counts = np.zeros(horizons.shape[:2], dtype=int)
    current_count = 0
    original = gjk_optimizer.signed_distance

    def count(*args, **kwargs):
        nonlocal current_count
        current_count += 1
        return original(*args, **kwargs)

    gjk_optimizer.signed_distance = count
    try:
        for step, batch in enumerate(horizons):
            for stage, pose in enumerate(batch):
                current_count = 0
                gjk.query(pose)
                counts[step, stage] = current_count
    finally:
        gjk_optimizer.signed_distance = original
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, default=RUN_DIR / "poses.npz")
    parser.add_argument("--output-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    torch.set_num_threads(1)
    with np.load(args.poses) as trace:
        horizons = trace["poses"]
        seed = int(trace["seed"].item())
        length, width = trace["length"].item(), trace["width"].item()
    if horizons.ndim != 3 or horizons.shape[1:] != (16, 3) or not len(horizons):
        raise ValueError("Expected saved NMPC inputs of shape (steps, 16, 3)")
    vertices = DifferentialDriveRectangleGeometry(
        length=length, width=width, rear_dist=0.0,
    )._region.get_ccw_vertices()
    _, _, _, all_obstacles = simulation_mpc().create_env("maze", {})
    obstacles = all_obstacles[:K_MAX]
    gjk = gjk_optimizer._GJKPoseDistance(np.asarray(vertices), E_MAX, K_MAX)
    gjk.update_obstacles(obstacles)

    samples = []
    for batch_size in (1, 16):
        batches = np.ascontiguousarray(horizons[:, :batch_size])
        queries, wrapper = make_queries(vertices, obstacles, batch_size, gjk)
        samples.extend(measure(queries, wrapper, batches, args.rounds, seed, batch_size))
        print(f"Measured B={batch_size} with one reused CUDA Graph", flush=True)

    counts = narrow_phase_counts(gjk, horizons)
    results = {}
    for batch_size in (1, 16):
        results[batch_size] = mode_results = {}
        for mode in (GJK, GRAPH):
            latency = np.array([
                row["latency_ms"] for row in samples
                if row["batch_size"] == batch_size and row["mode"] == mode
            ])
            mode_results[mode] = {
                "samples": len(latency), "mean_ms": float(latency.mean()),
                "median_ms": float(np.median(latency)), "p95_ms": float(np.percentile(latency, 95)),
            }
        mode_results["gjk_narrow_phase_per_pose"] = {
            "min": int(counts[:, :batch_size].min()),
            "mean": float(counts[:, :batch_size].mean()),
            "max": int(counts[:, :batch_size].max()),
        }

    summary = {
        "timing_scope": (
            "NumPy poses to NumPy (B,7) collision linearization parameters, including transfers; "
            "scene setup, warmups, capture, and acados excluded"
        ),
        "pose_source": str(args.poses.resolve().relative_to(RUN_DIR.parents[2])),
        "seed": seed, "distinct_horizon_batches": len(horizons), "rounds": args.rounds,
        "rectangle_m": {"length": length, "width": width},
        "obstacles": len(obstacles), "map_obstacles": len(all_obstacles),
        "psdf_padding": {"clusters": K_MAX, "edges_per_cluster": E_MAX},
        "numeric_precision": {GJK: "float64", GRAPH: "float32"},
        "graph": "one captured graph reused per batch size; B=1 explicitly captured",
        "platform": platform.platform(), "numpy": np.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(), "torch_threads": torch.get_num_threads(),
        "environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )},
        "results": results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "latency_samples.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    with (args.output_dir / "summary.json").open("x") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
