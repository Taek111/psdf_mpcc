"""Check PSDF v2 against the legacy autograd and plot errors and GPU latency."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[1]))

from benchmark_runs.rectangle_analysis_20261105_current_sf.rectangle_don_100_20261105_current_sf.source_snapshot.models.psdf import (
    PSDF as LegacyPSDF,
)
from benchmark_runs.exact_psdf_20261206.previous_analytic_psdf import (
    PSDF as AnalyticPSDF,
    _tie_weights,
)


def rectangle(left, right, bottom, top):
    return np.array([[left, bottom], [right, bottom], [right, top], [left, top]])


@dataclass
class Fixture:
    name: str
    robot: np.ndarray
    obstacles: list[np.ndarray]
    poses: np.ndarray
    edge_slots: int = 8


def maze_geometry():
    from models.dd import DifferentialDriveRectangleGeometry
    from sim.simulation_mpc import simulation_mpc

    _, _, grid, obstacles = simulation_mpc().create_env("maze", {})
    footprint = DifferentialDriveRectangleGeometry(length=0.15, width=0.1125, rear_dist=0.0)
    robot = footprint._region.get_ccw_vertices()
    return robot, [o.get_ccw_vertices() for o in obstacles], grid[0]


def fixtures():
    robot = rectangle(-0.125, 0.125, -0.0625, 0.0625)
    wall = rectangle(0.25, 0.625, -0.5, 0.5)
    left_wall = rectangle(-0.625, -0.25, -0.5, 0.5)
    far_inside = rectangle(-0.375, 0.625, -0.5, 0.5)
    nested_wall = rectangle(0.25, 0.625, -2.0, 0.0625)
    rng = np.random.default_rng(840)
    separated = rng.uniform([-0.5, -0.25, -1.3], [-0.05, 0.25, 1.3], (48, 3))
    partial_overlap = rng.uniform([0.145, -0.25, -0.2], [0.22, 0.25, 0.2], (48, 3))
    inside = rng.uniform([-0.1, -0.2, -1.3], [0.4, 0.2, 1.3], (48, 3))
    contact_x = 0.125 + np.array([-2e-5, -2e-6, -8e-7, 0.0, 8e-7, 2e-6, 2e-5])
    contact = np.column_stack((contact_x, np.zeros((len(contact_x), 2))))
    wall_tie_x = np.linspace(-0.012, 0.012, 49)
    wall_tie = np.column_stack((wall_tie_x, np.zeros((len(wall_tie_x), 2))))
    nested = np.array([[0.0, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, -1e-6, 0.0]])
    pentagon = 0.145 * np.column_stack((
        np.cos(np.arange(5) * 2 * np.pi / 5), np.sin(np.arange(5) * 2 * np.pi / 5),
    ))
    triangle = np.array([[0.19, -0.37], [0.62, 0.03], [0.21, 0.31]])
    mixed_poses = rng.uniform([-0.36, -0.4, -3.0], [0.72, 0.4, 3.0], (64, 3))
    all_masked = np.zeros((0, 2))
    maze_robot, maze_obstacles, (lower, upper) = maze_geometry()
    maze_poses = np.column_stack((rng.uniform(lower, upper, (96, 2)), rng.uniform(-np.pi, np.pi, 96)))
    maze_poses[0] = (-0.045, 0.75, -np.pi / 2)
    maze_poses[1] = (0.25, -0.045, 0.0)
    return [
        Fixture("Separated and rotated", robot, [wall], separated),
        Fixture("Partial overlap", robot, [wall], partial_overlap),
        Fixture("Center inside obstacle", robot, [far_inside], inside),
        Fixture("Contact and SAT tolerance", robot, [wall], contact),
        Fixture("Equal-distance walls", robot, [left_wall, wall], wall_tie),
        Fixture("Nested feature ties", robot, [nested_wall], nested),
        Fixture("Mixed polygons and padding", pentagon, [triangle, wall, all_masked], mixed_poses),
        Fixture("Maze with 100 edge slots", maze_robot, maze_obstacles, maze_poses, 100),
    ]


def target_tensors(case, device, dtype):
    starts = np.zeros((len(case.obstacles), case.edge_slots, 2))
    ends = np.zeros_like(starts)
    mask = np.zeros(starts.shape[:2], dtype=bool)
    for i, vertices in enumerate(case.obstacles):
        count = len(vertices)
        starts[i, :count] = vertices
        ends[i, :count] = np.roll(vertices, -1, axis=0)
        mask[i, :count] = True
    return (torch.as_tensor(starts, device=device, dtype=dtype),
            torch.as_tensor(ends, device=device, dtype=dtype),
            torch.as_tensor(mask, device=device))


def pair_outputs(legacy, analytic, obstacles, poses):
    query = poses.detach().requires_grad_(True)
    expected_phi = legacy(*obstacles, query)
    expected_gradient, = torch.autograd.grad(expected_phi.sum(), query)
    with torch.no_grad():
        actual_phi, actual_gradient = analytic(*obstacles, poses)
    assert expected_phi.shape == actual_phi.shape == (len(poses),)
    assert expected_gradient.shape == actual_gradient.shape == poses.shape
    return (torch.cat((expected_phi[:, None], expected_gradient), dim=1).detach().cpu().numpy(),
            torch.cat((actual_phi[:, None], actual_gradient), dim=1).detach().cpu().numpy())


def evaluate_case(case, device, dtype):
    obstacles = target_tensors(case, device, dtype)
    robot = torch.as_tensor(case.robot, device=device, dtype=dtype)
    legacy, analytic = LegacyPSDF(robot), AnalyticPSDF(robot)
    poses = torch.as_tensor(case.poses, device=device, dtype=dtype)
    outputs = [pair_outputs(legacy, analytic, obstacles, part) for part in poses.split(16)]
    expected = np.concatenate([item[0] for item in outputs])
    actual = np.concatenate([item[1] for item in outputs])
    if dtype == torch.float64:
        atol = np.array([1e-11, 2e-8, 2e-8, 2e-8])
        rtol = 1e-8
    else:
        atol = np.array([5e-7, 2e-5, 2e-5, 2e-5])
        rtol = 2e-5
    errors = np.abs(expected.astype(float) - actual.astype(float))
    passed = np.isfinite(expected) & np.isfinite(actual) & (errors <= atol + rtol * np.abs(expected))
    worst_pose = int(np.argmax(np.max(np.where(passed, 0.0, errors), axis=1)))
    summary = {
        "case": case.name, "device": str(device), "dtype": str(dtype).removeprefix("torch."),
        "poses": len(poses), "passing_poses": int(passed.all(axis=1).sum()),
        "bitwise_equal_distances": int((
            expected[:, 0].view(f"u{expected.dtype.itemsize}")
            == actual[:, 0].view(f"u{actual.dtype.itemsize}")
        ).sum()),
        "max_abs_error": errors.max(axis=0).tolist(),
        "atol": atol.tolist(), "rtol": rtol,
    }
    if not passed.all():
        summary["example_mismatch"] = {"pose": case.poses[worst_pose].tolist(),
                                       "expected": expected[worst_pose].tolist(),
                                       "actual": actual[worst_pose].tolist()}
    return summary, expected, actual


def check_nested_fixture(case):
    starts, ends, _ = target_tensors(case, "cpu", torch.float64)
    vertices = torch.as_tensor(case.robot, dtype=torch.float64)
    vector = ends - starts
    lengths_sq = vector.square().sum(-1, keepdim=True) + 1e-8
    feature_sq = LegacyPSDF._p2seg_sq(vertices[None, None], starts[..., None, :],
                                    vector[..., None, :], lengths_sq[..., None, :])[0, :4]
    group_min = feature_sq.amin(dim=0)
    nested_tie_counts = (feature_sq == group_min).sum(dim=0)[group_min == group_min.min()].tolist()
    assert sorted(nested_tie_counts) == [1, 2], f"Unbalanced nested tie missing: {nested_tie_counts}"
    synthetic = torch.tensor([[1.0, 1.0], [1.0, 2.0]])
    child_min = synthetic.amin(1)
    weights = _tie_weights(synthetic, child_min, 1) * _tie_weights(child_min, child_min.min(), 0)[:, None]
    torch.testing.assert_close(weights, torch.tensor([[0.25, 0.25], [0.5, 0.0]]), atol=0, rtol=0)
    return nested_tie_counts, weights.tolist()


def capture(core, initial):
    fixed = torch.tensor(initial, device="cuda")
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        for _ in range(5):
            core(fixed)
    torch.cuda.current_stream().wait_stream(warm_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warm_stream):
        packed = core(fixed)

    def query(poses):
        fixed.copy_(torch.from_numpy(poses))
        graph.replay()
        return packed.cpu().numpy()

    return query


def time_queries(maze, edge_slots):
    from l4casadi.realtime.sensitivities import batched_jacobian

    fixture = Fixture(maze.name, maze.robot, maze.obstacles, maze.poses, edge_slots)
    obstacles = target_tensors(fixture, "cuda", torch.float32)
    robot = torch.as_tensor(fixture.robot, dtype=torch.float32, device="cuda")
    legacy, analytic = LegacyPSDF(robot), AnalyticPSDF(robot)

    def legacy_scalar(poses):
        return legacy(*obstacles, poses).unsqueeze(1)

    def legacy_core(poses):
        gradient, phi = batched_jacobian(legacy_scalar, poses, return_func_output=True)
        return torch.cat((poses, phi.reshape(-1, 1), gradient.reshape(-1, 3)), dim=1)

    @torch.no_grad()
    def analytic_core(poses):
        phi, gradient = analytic(*obstacles, poses)
        return torch.cat((poses, phi[:, None], gradient), dim=1)

    def eager(core):
        return lambda poses: core(torch.tensor(poses, device="cuda")).cpu().numpy()

    batches = np.split(fixture.poses.astype(np.float32), len(fixture.poses) // 16)
    queries = {
        "Legacy eager": eager(legacy_core), "Legacy graph": capture(legacy_core, batches[0]),
        "V2 eager": eager(analytic_core), "V2 graph": capture(analytic_core, batches[0]),
    }
    graph_errors = {}
    for graph_name, eager_name in (("Legacy graph", "Legacy eager"), ("V2 graph", "V2 eager")):
        graph_errors[graph_name] = 0.0
        for batch in batches:
            expected, actual = queries[eager_name](batch), queries[graph_name](batch)
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
            graph_errors[graph_name] = max(graph_errors[graph_name], float(np.abs(actual - expected).max()))
    for batch in batches:
        expected, actual = queries["Legacy eager"](batch), queries["V2 eager"](batch)
        np.testing.assert_allclose(actual[:, 3], expected[:, 3], atol=5e-7, rtol=2e-5)
        np.testing.assert_allclose(actual[:, 4:], expected[:, 4:], atol=2e-5, rtol=2e-5)

    samples = defaultdict(list)
    names = list(queries)
    for repeat in range(64):
        for offset in range(len(names)):
            name = names[(offset + repeat) % len(names)]
            torch.cuda.synchronize()
            start = perf_counter()
            queries[name](batches[repeat % len(batches)])
            elapsed = 1000 * (perf_counter() - start)
            if repeat >= 8:
                samples[name].append(elapsed)
    return {
        "edge_slots": edge_slots, "calls_per_method": 56,
        "equivalence_max_abs_error": graph_errors,
        "latency_ms": {name: {"mean": float(np.mean(times)), "median": float(np.median(times)),
                              "p95": float(np.percentile(times, 95))}
                       for name, times in samples.items()},
    }


def render_image(report, wall_poses, wall_expected, wall_actual, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ink, muted, blue, teal = "#14283f", "#4d6076", "#3766a0", "#00796e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
                         "axes.labelcolor": muted, "axes.edgecolor": "#d6e0e9",
                         "xtick.color": muted, "ytick.color": muted})
    figure = plt.figure(figsize=(13.2, 8.5), facecolor="white", layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=[1.26, 1], height_ratios=[1.05, 1])
    figure.suptitle("PSDF v2 · Analytic gradient verification", x=0.02, ha="left",
                    fontweight="bold", fontsize=22)

    axis = figure.add_subplot(grid[0, :])
    axis.set_axis_off()
    axis.set_title("Agreement with legacy PyTorch autograd", loc="left", fontweight="bold")
    groups = defaultdict(list)
    for row in report["validation"]:
        groups[row["case"]].append(row)
    rows = []
    for name, records in groups.items():
        err = np.max([record["max_abs_error"] for record in records], axis=0)
        checked = sum(record["poses"] for record in records)
        passed = sum(record["passing_poses"] for record in records)
        rows.append([name, f"{passed:,} / {checked:,}", f"{err[0]:.2e}",
                     f"{max(err[1:3]):.2e}", f"{err[3]:.2e}"])
    table = axis.table(cellText=rows,
                       colLabels=["Geometry case", "Poses passed", "Max |Δ distance| (m)",
                                  "Max |Δ ∂x, ∂y|", "Max |Δ ∂θ| (m/rad)"],
                       cellLoc="center", colLoc="center", bbox=[0, 0.09, 1, 0.87],
                       colWidths=[0.28, 0.14, 0.21, 0.16, 0.21])
    table.set_fontsize(10.5)
    table.auto_set_font_size(False)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e1edf8" if not row else ("#f0f6fb" if row % 2 else "#f9fbfd"))
        if row == 0:
            cell.set_text_props(weight="bold")
        if column == 0:
            cell.set_text_props(ha="left")
    configurations = sorted({f"{row['device'].upper()} {row['dtype']}" for row in report["validation"]})
    axis.text(0, 0.02, "  ·  ".join(configurations), transform=axis.transAxes,
              ha="left", va="bottom", color=muted, fontsize=10)

    tie_axis = figure.add_subplot(grid[1, 0])
    tie_axis.set_title("Gradient at an exact wall-distance tie", loc="left", fontweight="bold")
    wall_mm = wall_poses[:, 0] * 1000
    tie_axis.plot(wall_mm, wall_expected[:, 1], linestyle="none", marker="o", color=blue,
                  markersize=5, label="Legacy autograd")
    tie_axis.plot(wall_mm, wall_actual[:, 1], linestyle="none", marker="x",
                  color=teal, markersize=6, markeredgewidth=1.7, label="V2 analytic")
    tie_axis.axvline(0, color="#94a4b7", linewidth=1.0, linestyle=":")
    tie_axis.set(xlabel="Robot offset from corridor center (mm)", ylabel="Distance derivative ∂φ/∂x",
                 ylim=(-1.22, 1.22))
    tie_axis.grid(alpha=0.20)
    tie_axis.legend(loc="upper right", frameon=False, fontsize=9)

    speed = figure.add_subplot(grid[1, 1])
    speed.set_title("Steady GPU query time", loc="left", fontweight="bold")
    if report["timing"]:
        timings = report["timing"][-1]
        methods = list(timings["latency_ms"])
        y = np.arange(len(methods))
        for i, name in enumerate(methods):
            sample = timings["latency_ms"][name]
            color = teal if name.startswith("V2") else blue
            speed.barh(i, sample["median"], color=color, alpha=0.88, height=0.56)
            speed.plot([sample["median"], sample["p95"]], [i, i], color=color, linewidth=1.6)
            speed.scatter(sample["p95"], i, marker="|", color=color, linewidth=1.7, s=85)
            speed.annotate(f"{sample['median']:.2f} / {sample['p95']:.2f}",
                           (sample["p95"], i), xytext=(5, 0), textcoords="offset points",
                           va="center", fontsize=9, color=ink)
        largest = max(value["p95"] for value in timings["latency_ms"].values())
        speed.set_xlim(0, largest * 1.34)
        speed.set_yticks(y, methods)
        speed.invert_yaxis()
        speed.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        speed.set_xlabel("Median / p95 in ms · 16 poses · 17 obstacles · E=100")
        speed.grid(axis="x", alpha=0.20)
        speed.set_axisbelow(True)
    else:
        speed.set_axis_off()
        speed.text(0, 0.88, "GPU timing omitted for this run", transform=speed.transAxes)
    figure.savefig(path, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = fixtures()
    nested = next(case for case in cases if case.name == "Nested feature ties")
    nested_counts, nested_weights = check_nested_fixture(nested)
    configs = [("cpu", torch.float64), ("cpu", torch.float32)]
    if not args.cpu_only and torch.cuda.is_available():
        configs.append(("cuda", torch.float32))
    report = {"torch": torch.__version__, "validation": [], "timing": [],
              "nested_tie_child_counts": nested_counts, "nested_tie_test_weights": nested_weights}
    wall_data = None
    for device, dtype in configs:
        for case in cases:
            result, expected, actual = evaluate_case(case, device, dtype)
            print(json.dumps(result), flush=True)
            report["validation"].append(result)
            if dtype == torch.float64 and case.name == "Equal-distance walls":
                wall_data = (case.poses, expected, actual)
    passed = all(row["poses"] == row["passing_poses"] for row in report["validation"])
    if passed and not args.correctness_only and ("cuda", torch.float32) in configs:
        report["gpu"] = torch.cuda.get_device_name()
        maze = cases[-1]
        for edge_slots in (4, 100):
            result = time_queries(maze, edge_slots)
            print(json.dumps(result), flush=True)
            report["timing"].append(result)
    report["status"] = "pass" if passed else "fail"
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_image(report, *wall_data, args.output_dir / "psdf_v2_validation.png")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
