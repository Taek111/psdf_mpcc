"""Measure PSDF v2 without CPU GJK interleaving and extend the same grid."""

import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.with_name("psdf_v2_gjk_sweep_20261204")))

import numpy as np
import torch

from benchmark_psdf_v2_gjk import (
    ExhaustiveGJKPoseDistance, GRID_SPACING_M, PSDF, RectangleRegion,
    _GJKPoseDistance, count_pruned_queries, cpu_name, make_inputs,
)


COUNTS = (10, 100, 1000, 2000, 4000, 8000)


def extend_grid(regions, polygons, count):
    def near_first(points):
        return sorted(points, key=lambda point: (point[0] ** 2 + point[1] ** 2, point))

    original = set(near_first((x, y) for x in range(-16, 17) for y in range(-16, 17))[:len(regions)])
    grid = near_first((x, y) for x in range(-48, 49) for y in range(-48, 49) if (x, y) not in original)
    centers = GRID_SPACING_M * np.asarray(grid[:count - len(regions)], dtype=float)
    half_sizes = np.random.default_rng(20261205).uniform(0.035, 0.065, size=centers.shape)
    new = np.array([RectangleRegion(x - hx, x + hx, y - hy, y + hy).get_ccw_vertices()
                    for (x, y), (hx, hy) in zip(centers, half_sizes)], dtype=np.float32)
    regions.extend(RectangleRegion(float(p[0, 0]), float(p[1, 0]), float(p[0, 1]), float(p[2, 1]))
                   for p in new)
    return regions, np.concatenate((polygons, new))


def setup_gpu(polygons, robot, poses):
    model = PSDF(torch.as_tensor(robot, device="cuda"))
    a = torch.as_tensor(polygons, device="cuda")
    b = a.roll(-1, dims=1)
    mask = torch.ones(a.shape[:2], dtype=torch.bool, device="cuda")
    fixed = torch.as_tensor(poses, device="cuda")

    def eager():
        distance, gradient = model(a, b, mask, fixed)
        return torch.cat((distance[:, None], gradient), dim=1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8):
            eager()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = eager()

    def replay():
        graph.replay()
        return output

    def copy_query(fn):
        def run(poses):
            # Match the upload, output packing, and download between GPU modes.
            fixed.copy_(torch.from_numpy(poses))
            return fn().cpu().numpy()
        return run

    device = {"gpu_eager": eager, "gpu_graph": replay}
    return device, {name: copy_query(fn) for name, fn in device.items()}


def summary(values):
    return {"n": len(values), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def wall_time(fn, *args):
    start = perf_counter_ns()
    output = fn(*args)
    return (perf_counter_ns() - start) / 1e6, output


@torch.no_grad()
def main():
    regions, polygons, batches, robot = make_inputs()
    regions, polygons = extend_grid(regions, polygons, max(COUNTS))
    rows = []
    mm = {}
    for count in COUNTS:
        print(f"Measuring M={count}", flush=True)
        device, full = setup_gpu(polygons[:count], robot, batches[0])
        for poses in batches:
            np.testing.assert_allclose(full["gpu_graph"](poses), full["gpu_eager"](poses), rtol=1e-5, atol=2e-6)
        names = tuple(full)
        for trial in range(44):
            poses = batches[trial % len(batches)]
            for offset in range(len(names)):
                name = names[(trial + offset) % len(names)]
                ms, _ = wall_time(full[name], poses)
                if trial >= 4:
                    rows.append((count, "gpu_only_wall", name, trial - 3, ms))

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for trial in range(24):
            for offset in range(len(names)):
                name = names[(trial + offset) % len(names)]
                start.record()
                device[name]()
                end.record()
                end.synchronize()
                if trial >= 4:
                    rows.append((count, "input_resident_cuda_stream_span", name, trial - 3, start.elapsed_time(end)))

        pruned = _GJKPoseDistance(robot.astype(float), max_edges=4, max_obstacles=count)
        exhaustive = ExhaustiveGJKPoseDistance(robot.astype(float), max_edges=4, max_obstacles=count)
        for model in (pruned, exhaustive):
            model.update_obstacles(regions[:count])
        for trial in range(20):
            elapsed, _ = wall_time(pruned.get_params, batches[trial % len(batches)])
            rows.append((count, "cpu_wall", "gjk_aabb", trial + 1, elapsed))
        for trial in range(8 if count == 1000 else 3):
            poses = batches[trial]
            elapsed, result = wall_time(exhaustive.get_params, poses)
            rows.append((count, "cpu_wall", "gjk_exhaustive", trial + 1, elapsed))
            if count == 1000:
                name = names[trial % len(names)]
                ms, _ = wall_time(full[name], poses)
                rows.append((count, "gpu_wall_after_exhaustive_cpu", name, trial // 2 + 1, ms))
            np.testing.assert_array_equal(result, pruned.get_params(poses))
        mm[count] = count_pruned_queries(pruned.get_params, batches)

    records = {}
    for count, scope, name, _, latency in rows:
        records.setdefault((count, scope, name), []).append(latency)
    report = {
        "cpu": cpu_name(), "gpu": torch.cuda.get_device_name(), "batch": len(batches[0]),
        "prior_inputs": "Original grid prefix and pose batches; new obstacles extend the grid outward",
        "gpu_wall_scope": "CPU pose upload, distance+gradient, CPU output; capture and geometry excluded",
        "cuda_stream_span_scope": "GPU-resident inputs; CUDA events can include stream idle between kernels",
        "pair_queries_aabb": mm,
        "timings": [{"obstacles": m, "scope": scope, "method": name, **summary(values)}
                    for (m, scope, name), values in records.items()],
    }
    with (RUN_DIR / "latency_samples.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("obstacles", "scope", "method", "repeat", "latency_ms"))
        writer.writerows(rows)
    (RUN_DIR / "latency_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for result in report["timings"]:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
