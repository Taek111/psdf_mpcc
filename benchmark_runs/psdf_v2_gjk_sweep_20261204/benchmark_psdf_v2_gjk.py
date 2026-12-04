"""Compare CPU GJK/EPA and GPU PSDF v2 on common signed pose-distance queries."""

from __future__ import annotations

import argparse
import csv
import json
from math import cos, sin
import platform
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

from control import gjk_optimizer
from control.gjk_optimizer import _GJKPoseDistance
from models.dd import DifferentialDriveRectangleGeometry
from models.geometry_utils import RectangleRegion
from models.gjk_epa import signed_distance
from models.psdf_v2 import PSDF


BATCH_SIZE = 16
OBSTACLE_COUNTS = (1, 10, 100, 1000)
REPEATS = 10
WARMUPS = 5
SEED = 20261204
GRID_SPACING_M = 0.22
SCENE_LABEL = "Nested rectangular grids at 0.22 m spacing"
METHOD_LABELS = {
    "gjk_cpu": "GJK/EPA · CPU (AABB pruning)",
    "gjk_cpu_exhaustive": "GJK/EPA · CPU (no pruning)",
    "psdf_v2_cuda": "PSDF v2 · GPU eager",
    "psdf_v2_cuda_graph": "PSDF v2 · GPU CUDA Graph",
}


class ExhaustiveGJKPoseDistance(_GJKPoseDistance):
    """Use the same pairwise GJK/EPA kernel while scanning every obstacle."""

    def query(self, pose: np.ndarray) -> tuple[float, np.ndarray]:
        if not self._polygons:
            return self._EMPTY_DISTANCE, np.zeros(3)
        origin = pose[:2]
        c, s = cos(pose[2]), sin(pose[2])
        world_vertices = self._robot_vertices @ np.array([[c, s], [-s, c]]) + origin
        closest_distance = float("inf")
        for obstacle in self._polygons:
            distance, normal, witness = signed_distance(world_vertices, obstacle)
            # Scanning in input order selects the same first obstacle on a tie.
            if distance < closest_distance:
                closest_distance, closest_normal, closest_witness = distance, normal, witness
        offset = closest_witness - origin
        yaw = closest_normal[1] * offset[0] - closest_normal[0] * offset[1]
        return closest_distance, np.array([closest_normal[0], closest_normal[1], yaw])


def count_pruned_queries(query, batches):
    counts = []
    calls = 0

    def count_call(robot, obstacle):
        nonlocal calls
        calls += 1
        return signed_distance(robot, obstacle)

    with patch.object(gjk_optimizer, "signed_distance", count_call):
        for poses in batches:
            calls = 0
            query(poses)
            counts.append(calls)
    return counts


def make_inputs():
    """Use nested grids and the same input poses for each method and count."""
    rng = np.random.default_rng(SEED)
    grid = [(x, y) for x in range(-16, 17) for y in range(-16, 17)]
    grid.sort(key=lambda point: (point[0] ** 2 + point[1] ** 2, point))
    centers = GRID_SPACING_M * np.asarray(grid[:max(OBSTACLE_COUNTS)], dtype=float)
    half_sizes = rng.uniform(0.035, 0.065, size=centers.shape)
    regions = [RectangleRegion(x - hx, x + hx, y - hy, y + hy)
               for (x, y), (hx, hy) in zip(centers, half_sizes)]
    polygons = np.asarray([region.get_ccw_vertices() for region in regions], dtype=np.float32)
    # These rounded vertices are shared exactly by the GPU and CPU backends.
    regions = [RectangleRegion(float(poly[0, 0]), float(poly[1, 0]),
                               float(poly[0, 1]), float(poly[2, 1]))
               for poly in polygons]
    poses = np.empty((REPEATS, BATCH_SIZE, 3), dtype=np.float32)
    poses[..., :2] = rng.uniform(-0.16, 0.16, size=poses.shape[:-1] + (2,))
    poses[..., 2] = rng.uniform(-np.pi, np.pi, size=poses.shape[:-1])
    robot = DifferentialDriveRectangleGeometry(length=0.15, width=0.1125, rear_dist=0.0)
    robot_vertices = np.asarray(robot._region.get_ccw_vertices(), dtype=np.float32)
    return regions, polygons, poses, robot_vertices


def setup_queries(regions, polygons, robot_vertices, initial_poses, include_unpruned=False):
    count = len(regions)
    gjk = _GJKPoseDistance(robot_vertices.astype(float), max_edges=4, max_obstacles=count)
    gjk.update_obstacles(regions)
    assert len(gjk._polygons) == count

    psdf = PSDF(torch.as_tensor(robot_vertices, device="cuda"))
    edges_a = torch.as_tensor(polygons, device="cuda")
    edges_b = torch.roll(edges_a, shifts=-1, dims=1)
    valid_edges = torch.ones((count, 4), dtype=torch.bool, device="cuda")

    def signed_distance_gradient_gpu(poses):
        phi, gradient = psdf(edges_a, edges_b, valid_edges, poses)
        return torch.cat((phi.unsqueeze(-1), gradient), dim=-1)

    def gjk_cpu(poses):
        return gjk.get_params(poses)[:, 3:]

    def psdf_eager(poses):
        return signed_distance_gradient_gpu(torch.as_tensor(poses, device="cuda")).cpu().numpy()

    methods = {"gjk_cpu": gjk_cpu, "psdf_v2_cuda": psdf_eager}
    if include_unpruned:
        exhaustive = ExhaustiveGJKPoseDistance(
            robot_vertices.astype(float), max_edges=4, max_obstacles=count,
        )
        exhaustive.update_obstacles(regions)
        assert len(exhaustive._polygons) == count
        methods["gjk_cpu_exhaustive"] = lambda poses: exhaustive.get_params(poses)[:, 3:]
    capture_error = None
    try:
        static_poses = torch.as_tensor(initial_poses, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(WARMUPS):
                signed_distance_gradient_gpu(static_poses)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_output = signed_distance_gradient_gpu(static_poses)

        def psdf_graph(poses):
            static_poses.copy_(torch.from_numpy(poses))
            graph.replay()
            return static_output.cpu().numpy()

        methods["psdf_v2_cuda_graph"] = psdf_graph
    except RuntimeError as error:
        capture_error = str(error)

    return methods, capture_error


def summarize(rows):
    summary = []
    for count in OBSTACLE_COUNTS:
        for name in METHOD_LABELS:
            times = [row["latency_ms"] for row in rows
                     if row["obstacles"] == count and row["method"] == name]
            if times:
                assert len(times) == REPEATS
                summary.append({
                    "obstacles": count,
                    "method": name,
                    "samples": len(times),
                    "mean_ms": float(np.mean(times)),
                    "median_ms": float(np.median(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                })
    return summary


def plot_latency(summary, filename):
    fig, ax = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    colors = ("#9a5424", "#9f3344", "#365b94", "#10766c")
    for (name, label), color in zip(METHOD_LABELS.items(), colors):
        rows = [row for row in summary if row["method"] == name]
        if rows:
            counts = [row["obstacles"] for row in rows]
            median = [row["median_ms"] for row in rows]
            p95 = [row["p95_ms"] for row in rows]
            ax.plot(counts, median, color=color, linewidth=2.2, marker="o", label=label)
            ax.fill_between(counts, median, p95, facecolor=color, alpha=0.13)
    ax.set(xscale="log", yscale="log", xlabel="Obstacles, M", ylabel="Latency per batch (ms)")
    ax.set_xticks(OBSTACLE_COUNTS, [f"{count:,}" for count in OBSTACLE_COUNTS])
    ax.grid(axis="y", alpha=0.2, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("Signed distance and pose gradient", fontsize=16, fontweight="bold", x=0.03, ha="left")
    ax.set_title("16 poses · 10 runs per point · median with median-to-p95 band",
                 loc="left", fontsize=9, color="#465669")
    fig.savefig(filename, dpi=180, facecolor="white")
    plt.close(fig)


def cpu_name():
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-unpruned", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA for PSDF v2")
    regions, polygons, batches, robot_vertices = make_inputs()
    samples = []
    graph_capture_errors = {}
    gjk_pair_counts = {}
    gjk_max_output_error = {}

    for count in OBSTACLE_COUNTS:
        print(f"Measuring M={count}", file=sys.stderr, flush=True)
        methods, capture_error = setup_queries(
            regions[:count], polygons[:count], robot_vertices, batches[0], args.include_unpruned,
        )
        if capture_error is not None:
            graph_capture_errors[count] = capture_error
        for query in methods.values():
            for pose_batch in batches[:WARMUPS]:
                output = query(pose_batch)
                assert output.shape == (BATCH_SIZE, 4) and np.isfinite(output).all()
        if "psdf_v2_cuda_graph" in methods:
            for pose_batch in batches:
                np.testing.assert_allclose(methods["psdf_v2_cuda_graph"](pose_batch),
                                           methods["psdf_v2_cuda"](pose_batch), rtol=1e-5, atol=2e-6)

        names = tuple(methods)
        max_error = 0.0
        for i, poses in enumerate(batches):
            results = {}
            for offset in range(len(names)):
                name = names[(i + offset) % len(names)]
                start = perf_counter_ns()
                output = methods[name](poses)
                latency_ms = (perf_counter_ns() - start) * 1e-6
                results[name] = output
                samples.append({"obstacles": count, "run": i + 1, "method": name,
                                "latency_ms": latency_ms})
            if args.include_unpruned:
                pruned, exhaustive = results["gjk_cpu"], results["gjk_cpu_exhaustive"]
                np.testing.assert_array_equal(exhaustive, pruned)
                max_error = max(max_error, float(np.abs(exhaustive - pruned).max()))
        if args.include_unpruned:
            gjk_max_output_error[count] = max_error
            gjk_pair_counts[count] = {
                "pruned_per_batch": count_pruned_queries(methods["gjk_cpu"], batches),
                "exhaustive_per_batch": BATCH_SIZE * count,
            }

    summary = summarize(samples)
    measured_methods = {row["method"] for row in summary}
    with (args.output_dir / "latency_samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("obstacles", "run", "method", "latency_ms"))
        writer.writeheader()
        writer.writerows(samples)
    report = {
        "cpu": cpu_name(),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "repeats_per_method_and_count": REPEATS,
        "warmups": WARMUPS,
        "obstacle_geometry": SCENE_LABEL,
        "obstacle_edges": 4,
        "robot_size_m": [0.15, 0.1125],
        "scope": "CPU poses to CPU signed distance and pose gradient (x, y, heading); GPU copies included; geometry and capture excluded",
        "methods": {name: label for name, label in METHOD_LABELS.items() if name in measured_methods},
        "dtypes": {name: "float64" if name.startswith("gjk_") else "float32" for name in measured_methods},
        "graph_capture_errors": graph_capture_errors,
        "timings": summary,
    }
    if args.include_unpruned:
        report["gjk_pair_counts"] = gjk_pair_counts
        report["gjk_pruned_vs_exhaustive_max_output_error"] = gjk_max_output_error
    summary_path = args.output_dir / "latency_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_latency(summary, args.output_dir / "psdf_v2_gjk_latency.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
