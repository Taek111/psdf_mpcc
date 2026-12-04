"""Replay saved maze MPC horizons through the production GPU bridge and CPU GJK/EPA."""

import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))
sys.path.insert(0, str(RUN_DIR.with_name("psdf_v2_gjk_sweep_20261204")))

from benchmark_psdf_v2_gjk import ExhaustiveGJKPoseDistance, cpu_name
from control.analytic_psdf_casadi import AnalyticPSDFCasADi
from models import gjk_epa
from models.dd import DifferentialDriveRectangleGeometry
from models.geometry_utils import polygon_to_edges
from models.psdf_wrapper import PSDFV2Wrapper
from sim.simulation_mpc import simulation_mpc


POSE_SOURCE = RUN_DIR.with_name("maze_gjk_vs_psdf_v2_20261205") / "query" / "poses.npz"
ROUNDS = 2
WARMUPS = 16
NS_TO_MS = 1e-6
CPU = "gjk_epa_cpu_exhaustive"
PRODUCTION = "psdf_v2_cuda_graph_K20_E100"
COMPACT = "psdf_v2_cuda_graph_K17_E4"


def make_graph(robot, obstacles, cluster_slots, edge_slots):
    wrapper = PSDFV2Wrapper(
        torch.as_tensor(robot, dtype=torch.float32),
        cluster_slots, edge_slots, device="cuda", use_cuda_graph=True, graph_batch_size=16,
    )
    starts, ends = zip(*(polygon_to_edges(obs) for obs in obstacles))
    wrapper.update_edge_clusters(list(starts), list(ends))
    assert wrapper.active_clusters == 17
    return wrapper, AnalyticPSDFCasADi(wrapper, device="cuda")


def measure_queries(queries, wrappers, horizons):
    rows = []
    graphs = {}
    order = tuple(queries)
    for round_index in range(ROUNDS):
        for method in (order if round_index % 2 == 0 else tuple(reversed(order))):
            print(f"Measuring {method}, round {round_index + 1}", flush=True)
            query = queries[method]
            for poses in horizons[:WARMUPS]:
                query(poses)
            if method in wrappers:
                graph = wrappers[method]._graph
                assert graph is not None
                assert graphs.setdefault(method, graph) is graph
            for batch, poses in enumerate(horizons):
                start = perf_counter_ns()
                result = query(poses)
                elapsed = (perf_counter_ns() - start) * NS_TO_MS
                assert result.shape == (16, 7) and np.isfinite(result).all()
                rows.append({"method": method, "round": round_index + 1,
                             "batch": batch, "host_to_host_ms": elapsed})
            if method in wrappers:
                assert wrappers[method]._graph is graphs[method]
    return rows


def measure_graph_phases(wrapper, query, horizons):
    samples = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    stamps = {}

    def enter(*_):
        stamps["enter"] = perf_counter_ns()

    def leave(*_):
        stamps["leave"] = perf_counter_ns()

    with wrapper.register_forward_pre_hook(enter), wrapper.register_forward_hook(leave):
        for poses in horizons:
            start = perf_counter_ns()
            result = query(poses)
            end = perf_counter_ns()
            wrapper._static_poses.copy_(torch.as_tensor(poses, dtype=wrapper.A.dtype, device="cuda"))
            start_event.record()
            wrapper._graph.replay()
            end_event.record()
            end_event.synchronize()
            gpu_distance, gpu_gradient = wrapper._graph_output
            expected = torch.cat((gpu_distance[:, None], gpu_gradient), dim=1).cpu().numpy()
            np.testing.assert_array_equal(expected, result[:, 3:])
            samples.append({
                "python_input_and_upload_ms": (stamps["enter"] - start) * NS_TO_MS,
                "wrapper_submit_ms": (stamps["leave"] - stamps["enter"]) * NS_TO_MS,
                "validation_pack_download_and_wait_ms": (end - stamps["leave"]) * NS_TO_MS,
                "resident_replay_ms": start_event.elapsed_time(end_event),
            })
    return {key: stats([sample[key] for sample in samples]) for key in samples[0]}


def count_epa_calls(query, horizons):
    original = gjk_epa._epa
    count = 0

    def count_then_call(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    with patch.object(gjk_epa, "_epa", count_then_call):
        for poses in horizons:
            query(poses)
    return count


def stats(values):
    return {"samples": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95))}


@torch.no_grad()
def main():
    with np.load(POSE_SOURCE) as trace:
        horizons = np.ascontiguousarray(trace["poses"])
        seed = int(trace["seed"].item())
        length, width = float(trace["length"].item()), float(trace["width"].item())
    assert horizons.shape[1:] == (16, 3) and len(horizons) >= WARMUPS
    _, _, _, obstacles = simulation_mpc().create_env("maze", {})
    assert len(obstacles) == 17
    robot = DifferentialDriveRectangleGeometry(length=length, width=width, rear_dist=0.0)
    vertices = robot._region.get_ccw_vertices()
    exhaustive = ExhaustiveGJKPoseDistance(np.asarray(vertices), max_edges=4, max_obstacles=17)
    exhaustive.update_obstacles(obstacles)
    assert len(exhaustive._polygons) == 17
    production, production_bridge = make_graph(vertices, obstacles, 20, 100)
    compact, compact_bridge = make_graph(vertices, obstacles, 17, 4)
    wrappers = {PRODUCTION: production, COMPACT: compact}
    queries = {PRODUCTION: production_bridge.get_params, COMPACT: compact_bridge.get_params,
               CPU: exhaustive.get_params}
    rows = measure_queries(queries, wrappers, horizons)
    report = {
        "scenario": "maze", "seed": seed, "length_m": length, "width_m": width,
        "cpu": cpu_name(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(), "obstacles": 17, "batch": 16,
        "distinct_horizons": len(horizons), "rounds": ROUNDS, "warmups_per_block": WARMUPS,
        "pose_source": str(POSE_SOURCE.relative_to(RUN_DIR.parents[1])),
        "scope": "NumPy (16,3) to NumPy (16,7). Setup, capture and acados excluded.",
        "gjk_pair_calls_per_batch": 16 * len(obstacles),
        "epa_calls_in_separate_count_pass": count_epa_calls(exhaustive.get_params, horizons),
        "host_to_host_ms": {name: stats([row["host_to_host_ms"] for row in rows if row["method"] == name])
                            for name in queries},
        "phase_ms_separate_pass": {name: measure_graph_phases(wrapper, queries[name], horizons)
                                  for name, wrapper in wrappers.items()},
    }
    with (RUN_DIR / "latency_samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RUN_DIR / "latency_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
