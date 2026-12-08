"""Compare planar signed distance and pose gradients on 30 single-pair queries."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import cos, hypot, isfinite, sin
import platform
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_runs.rectangle_analysis_20261105_current_sf.rectangle_don_100_20261105_current_sf.source_snapshot.models.psdf import (
    PSDF as LegacyPSDF,
)
from models.gjk_epa import signed_distance as gjk_signed_distance
from models.psdf import PSDF

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Pose = tuple[float, float, float]
PHASES = ("separation", "near_contact", "penetration")


@dataclass(frozen=True)
class Case:
    name: str
    phase: str
    robot: Polygon
    obstacle: Polygon
    pose: Pose


def rotate(vertices: Polygon, theta: float) -> Polygon:
    c, s = cos(theta), sin(theta)
    return tuple((c * x - s * y, s * x + c * y) for x, y in vertices)


def rectangle(left: float, right: float, bottom: float, top: float) -> Polygon:
    return ((left, bottom), (right, bottom), (right, top), (left, top))


def side(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def minkowski_hull(robot: Polygon, obstacle: Polygon, theta: float) -> Polygon:
    """Construct the C-obstacle from every vertex difference and a planar hull."""
    vertices = sorted({(ox - rx, oy - ry) for ox, oy in obstacle
                       for rx, ry in rotate(robot, theta)})

    def half(points) -> list[Point]:
        chain = []
        for point in points:
            while len(chain) >= 2 and side(chain[-2], chain[-1], point) <= 0.0:
                chain.pop()
            chain.append(point)
        return chain

    return tuple(half(vertices)[:-1] + half(reversed(vertices))[:-1])


def reference_distance(robot: Polygon, obstacle: Polygon, pose: Pose) -> float:
    hull = minkowski_hull(robot, obstacle, pose[2])
    px, py = pose[:2]
    inside = True
    minimum = float("inf")
    for i, b in enumerate(hull):
        a = hull[i - 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length_sq = dx * dx + dy * dy
        t = ((px - a[0]) * dx + (py - a[1]) * dy) / length_sq
        t = min(1.0, max(0.0, t))
        minimum = min(minimum, hypot(px - (a[0] + t * dx), py - (a[1] + t * dy)))
        inside &= side(a, b, (px, py)) >= 0.0
    return -minimum if inside else minimum


def reference_gradient(case: Case, h: float) -> np.ndarray:
    gradient = []
    for axis in range(3):
        plus, minus = list(case.pose), list(case.pose)
        plus[axis] += h
        minus[axis] -= h
        dplus = reference_distance(case.robot, case.obstacle, tuple(plus))
        dminus = reference_distance(case.robot, case.obstacle, tuple(minus))
        gradient.append((dplus - dminus) / (plus[axis] - minus[axis]))
    return np.array(gradient)


def reference_gradient_checks(case: Case, truth: float):
    coarse = reference_gradient(case, 2e-6)
    fine = reference_gradient(case, 1e-6)
    refinement = np.abs(coarse - fine)
    # A stable centered difference can still average different one-sided slopes.
    one_sided_delta = []
    for axis in range(3):
        plus, minus = list(case.pose), list(case.pose)
        plus[axis] += 1e-6
        minus[axis] -= 1e-6
        right = (reference_distance(case.robot, case.obstacle, tuple(plus)) - truth)
        left = (truth - reference_distance(case.robot, case.obstacle, tuple(minus)))
        one_sided_delta.append(abs(right / (plus[axis] - case.pose[axis])
                                   - left / (case.pose[axis] - minus[axis])))
    one_sided_delta = np.array(one_sided_delta)
    scored = (refinement < 5e-6) & (one_sided_delta < 2e-4)
    return fine, refinement, one_sided_delta, scored


def outer_normal(a: Point, b: Point) -> Point:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    return dy / length, -dx / length


def facet_pose(
    robot: Polygon, obstacle: Polygon, theta: float, offset: float, i: int,
    *, corner: bool = False,
) -> Pose:
    hull = minkowski_hull(robot, obstacle, theta)
    i = (2 * i + 1) % len(hull)
    a, b = hull[i - 1], hull[i]
    nx, ny = outer_normal(a, b)
    if corner:
        mx, my = outer_normal(b, hull[(i + 1) % len(hull)])
        length = hypot(nx + mx, ny + my)
        x, y = b
        nx, ny = (nx + mx) / length, (ny + my) / length
    else:
        x, y = 0.41 * a[0] + 0.59 * b[0], 0.41 * a[1] + 0.59 * b[1]
    return x + offset * nx, y + offset * ny, theta


def benchmark_cases() -> list[Case]:
    cases = []
    for i in range(10):
        robot = rectangle(-0.071, 0.079 + 0.001 * i, -0.053, 0.059)
        obstacle = rotate(rectangle(-0.24, 0.21, -0.13, 0.17), 0.19 - 0.026 * i)
        theta = -0.49 + 0.095 * i
        separation = facet_pose(robot, obstacle, theta, 0.025 + 0.012 * i, i, corner=i >= 5)
        cases.append(Case(f"separated_{i + 1:02d}", "separation", robot, obstacle, separation))
        gap = (2e-8, 8e-8, 2.5e-7, 7.5e-7, 2e-5)[i % 5] * (1 if i < 5 else -1)
        near = facet_pose(robot, obstacle, theta, gap, i)
        cases.append(Case(f"near_contact_{i + 1:02d}", "near_contact", robot, obstacle, near))

        if i < 5:
            pose = facet_pose(robot, obstacle, theta, -0.009 - 0.003 * i, i)
        elif i < 9:
            pose = (0.045 + 0.008 * (i - 5), -0.011 - 0.004 * (i - 5), theta)
        else:
            robot = rectangle(-1.0, 1.0, -1.0, 1.0)
            obstacle = rectangle(-0.25, 1.25, -2.0, 2.0)
            pose = (0.0, 0.0, 0.0)
        cases.append(Case(f"penetration_{i + 1:02d}", "penetration", robot, obstacle, pose))
    return sorted(cases, key=lambda case: (PHASES.index(case.phase), case.name))


def torch_inputs(case: Case, dtype: torch.dtype, device: str = "cpu"):
    robot = torch.tensor(case.robot, dtype=dtype, device=device)
    obstacle = torch.tensor(case.obstacle, dtype=dtype, device=device)
    pose = torch.tensor([case.pose], dtype=dtype, device=device)
    mask = torch.ones((1, len(case.obstacle)), dtype=torch.bool, device=device)
    return robot, (obstacle[None], obstacle.roll(-1, 0)[None], mask), pose


def build_queries(case: Case, previous_analytic):
    robot, obstacle = np.asarray(case.robot), np.asarray(case.obstacle)
    px, py, theta = case.pose
    robot_tensor, edges, pose = torch_inputs(case, torch.float64)
    legacy_model, exact_model = LegacyPSDF(robot_tensor), PSDF(robot_tensor)
    legacy_pose = pose.clone().requires_grad_(True)

    def gjk():
        c, s = cos(theta), sin(theta)
        world = robot @ np.array(((c, s), (-s, c))) + (px, py)
        distance, normal, witness = gjk_signed_distance(world, obstacle)
        rx, ry = witness - (px, py)
        yaw = rx * normal[1] - ry * normal[0]
        return distance, np.array((normal[0], normal[1], yaw))

    def legacy():
        value = legacy_model(*edges, legacy_pose)
        gradient, = torch.autograd.grad(value.sum(), legacy_pose)
        return value[0].detach(), gradient[0]

    def exact():
        value, gradient = exact_model(*edges, pose)
        return value[0], gradient[0]

    queries = {"gjk_epa": gjk, "legacy_psdf": legacy, "exact_psdf": exact}
    if previous_analytic is not None:
        previous_model = previous_analytic(robot_tensor)

        def previous():
            value, gradient = previous_model(*edges, pose)
            return value[0], gradient[0]

        queries["previous_analytic_psdf"] = previous
    return queries


def time_queries(queries, repeats: int, warmup: int) -> dict[str, list[float]]:
    ordered = list(queries)
    times = {name: [] for name in ordered}
    for repeat in range(warmup + repeats):
        for offset in range(len(ordered)):
            name = ordered[(repeat + offset) % len(ordered)]
            query = queries[name]
            start = perf_counter_ns()
            query()
            elapsed_us = (perf_counter_ns() - start) / 1000.0
            if repeat >= warmup:
                times[name].append(elapsed_us)
    return times


def timing_summary(times: list[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return {"p50_us": float(p50), "p95_us": float(p95), "p99_us": float(p99)}


def measure_cases(cases, previous_analytic, repeats: int, warmup: int):
    rows = []
    samples = defaultdict(list)
    for case in cases:
        truth = reference_distance(case.robot, case.obstacle, case.pose)
        expected_phase = "near_contact" if abs(truth) <= 1e-4 else (
            "separation" if truth > 0 else "penetration"
        )
        if case.phase != expected_phase:
            raise ValueError(f"{case.name}: expected {case.phase}, observed d={truth}")
        fine, refinement, one_sided_delta, scored = reference_gradient_checks(case, truth)
        row = {**asdict(case), "reference_sd_m": truth, "reference_gradient": fine.tolist(),
               "fd_refinement_delta": refinement.tolist(),
               "fd_one_sided_delta": one_sided_delta.tolist(),
               "gradient_axes_scored": scored.tolist(), "methods": {}}
        queries = build_queries(case, previous_analytic)
        times = time_queries(queries, repeats, warmup)
        for name, query in queries.items():
            samples[case.phase, name].extend(times[name])
            result = timing_summary(times[name])
            if name != "previous_analytic_psdf":
                value, gradient = query()
                value, gradient = float(value), np.asarray(gradient)
                finite = bool(np.isfinite(value) and np.isfinite(gradient).all())
                result.update({
                    "sd_m": value, "gradient": gradient.tolist(), "finite": finite,
                    "abs_sd_error_m": abs(value - truth),
                    "xy_gradient_error_l2": (
                        float(np.linalg.norm(gradient[:2] - fine[:2])) if scored[:2].all() else None
                    ),
                    "yaw_gradient_abs_error_m_per_rad": (
                        abs(float(gradient[2] - fine[2])) if scored[2] else None
                    ),
                })
            row["methods"][name] = result
        rows.append(row)
    return rows, samples


def aggregate(rows, samples):
    summary = {}
    for (phase, name), timings in samples.items():
        members = [row["methods"][name] for row in rows if row["phase"] == phase]
        stats = {"cases": len(members), "calls": len(timings), **timing_summary(timings)}
        for key in ("abs_sd_error_m", "xy_gradient_error_l2", "yaw_gradient_abs_error_m_per_rad"):
            valid = [
                member[key] for member in members
                if member.get(key) is not None and isfinite(member[key])
            ]
            if valid:
                stats[f"mae_{key}"] = float(np.mean(valid))
                stats[f"max_{key}"] = max(valid)
                stats[f"count_{key}"] = len(valid)
        summary.setdefault(phase, {})[name] = stats
    return summary


def evaluate_exact(case: Case, dtype: torch.dtype, device: str = "cpu") -> tuple[float, np.ndarray, float]:
    robot, edges, pose = torch_inputs(case, dtype, device)
    value, gradient = PSDF(robot)(*edges, pose)
    rounded_reference = reference_distance(
        tuple(map(tuple, robot.tolist())), tuple(map(tuple, edges[0][0].tolist())),
        tuple(pose[0].tolist()),
    )
    return float(value[0]), gradient[0].cpu().numpy(), rounded_reference


def stability_checks(device: str = "cpu"):
    robot = rectangle(-0.125, 0.125, -0.0625, 0.0625)
    wall = rectangle(0.125, 0.625, -0.5, 0.5)
    # Axis-aligned face contact has a yaw tie. The x-gradient here is unique.
    gaps = (2e-4, 2e-6, 5e-7, 1e-8, 1e-9, 1e-12, 1e-15)
    report = {}
    for dtype in (torch.float64, torch.float32):
        rows = []
        for shift in (0.0, 1e4):
            moved_wall = tuple((x + shift, y) for x, y in wall)
            shifts = (0.0, 1e-2, -1e-2, 1e-4, -1e-4) if shift else (
                0.0, *gaps, *(-gap for gap in gaps),
            )
            for gap in shifts:
                case = Case("wall_sweep", "near_contact", robot, moved_wall,
                            (shift - gap, 0.0, 0.0))
                sd, grad, rounded_reference = evaluate_exact(case, dtype, device)
                rows.append({
                    "world_shift_m": shift, "intended_gap_m": gap,
                    "rounded_input_reference_m": rounded_reference, "sd_m": sd,
                    "gradient_x": float(grad[0]), "finite": bool(
                        np.isfinite(sd) and np.isfinite(grad).all()
                    ),
                })

        wall_rotated = rotate(wall, 0.19)
        smooth = Case("smooth_contact", "near_contact", robot, wall_rotated,
                      facet_pose(robot, wall_rotated, 0.31, 0.0, 1))
        sd, grad, truth = evaluate_exact(smooth, dtype, device)
        contact_gradient = reference_gradient(smooth, 1e-6)
        offset_rows = []
        for offset in (-1e-5, -1e-6, -1e-7, -1e-8, 1e-8, 1e-7, 1e-6, 1e-5):
            case = Case("smooth_offset", "near_contact", robot, wall_rotated,
                        facet_pose(robot, wall_rotated, 0.31, offset, 1))
            d, g, ref = evaluate_exact(case, dtype, device)
            fd = reference_gradient(case, 1e-6)
            offset_rows.append({
                "target_sd_m": offset, "rounded_input_reference_m": ref, "sd_m": d,
                "xy_gradient_error_l2": float(np.linalg.norm(g[:2] - fd[:2])),
                "yaw_gradient_abs_error_m_per_rad": abs(float(g[2] - fd[2])),
                "finite": bool(np.isfinite(d) and np.isfinite(g).all()),
            })

        case = Case("duplicate_and_short_edges", "penetration", robot, wall, (0.145, 0.019, 0.1))
        clean_value, clean_grad, _ = evaluate_exact(case, dtype, device)
        first, second, *remaining = wall
        short = (first[0] + 1e-10, first[1])
        duplicate_wall = (first, first, short, second, *remaining)
        padded = Case(case.name, case.phase, robot, duplicate_wall, case.pose)
        robot_tensor, (a, b, mask), pose = torch_inputs(padded, dtype, device)
        padding = torch.full((1, 3, 2), float("nan"), dtype=dtype, device=device)
        a, b = torch.cat((a, padding), 1), torch.cat((b, padding), 1)
        mask = torch.cat((mask, torch.zeros((1, 3), dtype=torch.bool, device=device)), 1)
        a, b = torch.cat((a, torch.zeros_like(a))), torch.cat((b, torch.zeros_like(b)))
        mask = torch.cat((mask, torch.zeros_like(mask)))
        value, gradient = PSDF(robot_tensor)(
            a, b, mask, pose, cluster_mask=torch.tensor((True, False), device=device)
        )
        zero_edge = {
            "abs_sd_delta_m": abs(float(value[0]) - clean_value),
            "gradient_delta_linf": float(np.abs(gradient[0].cpu().numpy() - clean_grad).max()),
            "finite": bool(torch.isfinite(value).all() and torch.isfinite(gradient).all()),
        }
        empty_value, empty_gradient = PSDF(robot_tensor)(
            a, b, torch.zeros_like(mask), pose
        )
        report[str(dtype).removeprefix("torch.")] = {
            "wall_sweep": rows, "smooth_contact": {
                "sd_m": sd, "rounded_input_reference_m": truth, "gradient": grad.tolist(),
                "reference_gradient": contact_gradient.tolist(),
            },
            "smooth_offset_sweep": offset_rows, "duplicate_short_edge_and_padding": zero_edge,
            "fully_masked": {"sd_m": float(empty_value[0]),
                             "gradient": empty_gradient[0].tolist()},
        }
    return report



def measure_cuda(previous_analytic, repeats: int, warmup: int) -> dict:
    """Time the MPC-sized pose batch through eager and CUDA Graph wrappers."""
    from models.psdf_wrapper import PSDFWrapper

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA timing requires a CUDA-enabled PyTorch and GPU")
    fixture = benchmark_cases()[0]
    robot, obstacle = fixture.robot, fixture.obstacle
    batch_size, cluster_slots, edge_slots = 16, 20, 100
    offsets = (0.12, 0.05, 0.03, 0.01, 0.003, 5e-7, 2e-8, 0.0,
               -2e-8, -5e-7, -0.003, -0.006, -0.009, -0.014, -0.02, -0.028)
    poses = torch.tensor([
        facet_pose(robot, obstacle, 0.11 + 0.03 * i, offset, i)
        for i, offset in enumerate(offsets)
    ], dtype=torch.float32)
    cluster_polygons = [obstacle] + [
        tuple((x + 2.0 + 0.65 * (i % 4), y + 0.65 * (i // 4)) for x, y in obstacle)
        for i in range(16)
    ]
    starts = [torch.tensor(poly, dtype=poses.dtype, device="cuda") for poly in cluster_polygons]
    ends = [poly.roll(-1, 0) for poly in starts]
    footprint = torch.tensor(robot, dtype=poses.dtype, device="cuda")

    wrappers = {}
    kernels = {"exact": PSDF}
    if previous_analytic is not None:
        kernels["previous_analytic"] = previous_analytic
    for label, kernel in kernels.items():
        for use_graph, backend in ((False, "eager"), (True, "graph")):
            wrapper = PSDFWrapper(
                footprint, K_max=cluster_slots, E_max=edge_slots, device="cuda",
                use_cuda_graph=use_graph, graph_batch_size=batch_size,
            )
            wrapper.psdf = kernel(footprint)
            wrapper.update_edge_clusters(starts, ends)
            wrapper(poses)
            wrappers[f"{label}_{backend}"] = wrapper
    torch.cuda.synchronize()

    def make_query(wrapper):
        def query():
            device_poses = poses.to(device=wrapper.device)
            sd, gradient = wrapper(device_poses)
            # Use the same seven-column layout as the affine CasADi inputs.
            return torch.cat((device_poses, sd[:, None], gradient), dim=1).cpu()
        return query

    queries = {name: make_query(wrapper) for name, wrapper in wrappers.items()}
    timings = time_queries(queries, repeats, warmup)

    def parity() -> dict:
        eager = queries["exact_eager"]()[:, 3:]
        graph = queries["exact_graph"]()[:, 3:]
        delta = (eager - graph).abs()
        return {
            "both_finite": bool(torch.isfinite(eager).all() and torch.isfinite(graph).all()),
            "max_abs_sd_delta_m": float(delta[:, 0].max()),
            "max_abs_gradient_component_delta": float(delta[:, 1:].max()),
        }

    initial = parity()
    graph_before_update = wrappers["exact_graph"]._graph
    new_starts = [starts[0] + starts[0].new_tensor((0.004, -0.002)), *starts[1:3]]
    new_ends = [polygon.roll(-1, 0) for polygon in new_starts]
    for name in ("exact_eager", "exact_graph"):
        wrappers[name].update_edge_clusters(new_starts, new_ends)
    updated = parity()
    updated["reuse_same_capture"] = wrappers["exact_graph"]._graph is graph_before_update
    return {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "dtype": "float32",
        "batch_size": batch_size,
        "active_obstacle_count": len(starts),
        "cluster_slots": cluster_slots,
        "edge_slots": edge_slots,
        "timed_calls_per_method": repeats,
        "warmup_calls_per_method": warmup,
        "timing_scope": (
            "H2D pose copy, PSDF wrapper, pack distance/gradient with pose, "
            "blocking D2H copy; graph capture, ROI updates and solver excluded"
        ),
        "timing": {name: timing_summary(times) for name, times in timings.items()},
        "eager_graph_parity": initial,
        "eager_graph_parity_after_roi_update": updated,
        "stability": stability_checks("cuda"),
    }


def load_previous(path: Path | None):
    if path is None:
        return None
    spec = spec_from_file_location("psdf_before_exact", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load the previous analytic implementation: {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PSDF


def json_finite(value):
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous-analytic-source", type=Path)
    parser.add_argument("--cuda-only", action="store_true", help="Time the MPC-sized GPU batch")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup nonnegative")
    torch.set_num_threads(1)
    previous = load_previous(args.previous_analytic_source)
    if args.cuda_only:
        report = measure_cuda(previous, args.repeats, args.warmup)
    else:
        cases, samples = measure_cases(benchmark_cases(), previous, args.repeats, args.warmup)
        report = {
            "device": "cpu", "dtype": "float64", "platform": platform.platform(),
            "processor": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
            "batch_size": 1, "polygon_pairs_per_query": 1, "timed_calls_per_case": args.repeats,
            "warmup_calls_per_case": args.warmup,
            "timing_scope": (
                "Single-pose value and full gradient; includes query execution and GJK pose transform; "
                "excludes model initialization, input packing, and result conversion"
            ),
            "reference": "Exhaustive Minkowski hull SDF and 1e-6 central differences",
            "summary": aggregate(cases, samples), "cases": cases, "stability": stability_checks(),
        }
    content = json.dumps(json_finite(report), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()

