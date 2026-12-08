"""Compare PSDF distance/gradient paths without changing either controller."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

from l4casadi.realtime import RealTimeL4CasADi
from l4casadi.realtime.sensitivities import batched_jacobian
import numpy as np
import torch

from control.analytic_psdf_casadi import AnalyticPSDFCasADi
from models.augmented_psdf_wrapper import AugmentedPSDFWrapper
from models.dd import DifferentialDriveRectangleGeometry
from benchmark_runs.maze_psdf_v2_graph_20261205.legacy_psdf_wrapper import psdfWrapper
from sim.simulation_mpc import simulation_mpc


def capture_to_numpy(core, initial):
    static_poses = torch.as_tensor(initial, dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            core(static_poses)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static_output = core(static_poses)

    def run(poses):
        static_poses.copy_(torch.as_tensor(poses, dtype=torch.float32))
        graph.replay()
        return static_output.cpu().numpy()

    return run


def summarize(samples):
    ms = np.asarray(samples) * 1000
    return {"mean_ms": float(ms.mean()), "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95))}


def error_stats(lhs, rhs):
    distance_error = np.abs(lhs[:, 3] - rhs[:, 3])
    gradient_error = np.max(np.abs(lhs[:, 4:] - rhs[:, 4:]), axis=1)
    return {
        "samples": len(lhs),
        "distance_max_error_m": float(distance_error.max()),
        "distance_error_above_10um": int((distance_error > 1e-5).sum()),
        "gradient_max_abs_component_error": float(gradient_error.max()),
        "gradient_component_error_above_0_001": int((gradient_error > 1e-3).sum()),
    }


def main():
    _, _, grid, obstacles = simulation_mpc().create_env("maze", {})
    footprint = DifferentialDriveRectangleGeometry(length=0.15, width=0.1125, rear_dist=0.0)
    vertices = torch.as_tensor(footprint._region.get_ccw_vertices(), dtype=torch.float32)
    cluster_a = [torch.as_tensor(o.get_ccw_vertices(), dtype=torch.float32) for o in obstacles]
    cluster_b = [edges.roll(-1, dims=0) for edges in cluster_a]
    legacy = psdfWrapper(vertices, K_max=20, E_max=100, device="cuda")
    analytic = AugmentedPSDFWrapper(vertices, K_max=20, E_max=100, device="cuda")
    for model in (legacy, analytic):
        model.update_edge_clusters(cluster_a, cluster_b)
    legacy_bridge = RealTimeL4CasADi(legacy, approximation_order=1, device="cuda")
    analytic_bridge = AnalyticPSDFCasADi(analytic, device="cuda")

    def legacy_tensor(poses):
        gradient, value = batched_jacobian(legacy, poses, return_func_output=True)
        return torch.cat((poses, value.reshape(-1, 1), gradient.reshape(-1, 3)), dim=1)

    def analytic_tensor(poses):
        k = analytic.active_clusters
        value, gradient = analytic.psdf(analytic.A[:k], analytic.B[:k], analytic.mask[:k], poses)
        return torch.cat((poses, value.unsqueeze(1), gradient), dim=1)

    rng = np.random.default_rng(0)
    lower, upper = grid[0]
    sampled_xy = rng.uniform(lower, upper, size=(256, 2))
    random = np.column_stack((sampled_xy, rng.uniform(-np.pi, np.pi, len(sampled_xy))))
    # Aligned poses in the first corridor, including projected wall contact.
    aligned = np.column_stack((
        np.tile([0.05625, 0.057, 0.075, 0.092, 0.09375, 0.065, 0.085, 0.08], 2),
        np.repeat([0.78, 0.81], 8), np.full(16, -np.pi / 2),
    ))
    poses = np.vstack((random, aligned)).astype(np.float32)
    batches = np.split(poses, len(poses) // 16)
    queries = {
        "legacy_get_params": legacy_bridge.get_params,
        "legacy_cuda_graph": capture_to_numpy(legacy_tensor, batches[0]),
        "analytic_get_params": analytic_bridge.get_params,
        "analytic_cuda_graph": capture_to_numpy(analytic_tensor, batches[0]),
    }
    outputs = {name: np.concatenate([query(batch) for batch in batches])
               for name, query in queries.items()}
    legacy_output = outputs["legacy_get_params"]
    analytic_output = outputs["analytic_get_params"]
    for name, expected in (("legacy_cuda_graph", legacy_output), ("analytic_cuda_graph", analytic_output)):
        np.testing.assert_allclose(outputs[name], expected, atol=2e-6, rtol=1e-5)

    inside = np.zeros(len(random), dtype=bool)
    for o in obstacles:
        inside |= ((sampled_xy[:, 0] > o.left) & (sampled_xy[:, 0] < o.right)
                   & (sampled_xy[:, 1] > o.down) & (sampled_xy[:, 1] < o.up))
    random_length = len(random)
    validation = {
        "random_center_outside": error_stats(legacy_output[:random_length][~inside],
                                             analytic_output[:random_length][~inside]),
        "random_center_inside": error_stats(legacy_output[:random_length][inside],
                                            analytic_output[:random_length][inside]),
        "aligned_corridor": error_stats(legacy_output[random_length:], analytic_output[random_length:]),
        "legacy_cuda_graph_vs_eager": error_stats(legacy_output, outputs["legacy_cuda_graph"]),
        "analytic_cuda_graph_vs_eager": error_stats(analytic_output, outputs["analytic_cuda_graph"]),
    }

    samples = defaultdict(list)
    names = tuple(queries)
    for i in range(60):
        for offset in range(len(names)):
            name = names[(i + offset) % len(names)]
            torch.cuda.synchronize()
            start = perf_counter()
            queries[name](batches[i % len(batches)])
            elapsed = perf_counter() - start
            if i >= 4:
                samples[name].append(elapsed)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "width_m": 0.1125, "active_obstacles": len(obstacles), "max_edges": 100,
        "horizon_poses": len(batches[0]), "timed_calls_per_method": 56,
        "timing_scope": "CPU poses to CPU Taylor parameters including transfers, no acados",
        "parameter_validation": validation,
        "steady": {name: summarize(times) for name, times in samples.items()},
    }
    (RUN_DIR / "gradient_options.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
