"""Validate matched starts and summarize successful-step and trial timings."""

import csv
import json
from pathlib import Path
from statistics import fmean, median

RUN_DIR = Path(__file__).resolve().parent
MODES = ("gjk_exhaustive_cpu", "v2_cuda_graph")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def summarize(values):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = 0.95 * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    p95 = ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])
    return {"mean": fmean(ordered), "median": median(ordered), "p95": p95}


def main():
    report = {}
    initial_poses = None
    for mode in MODES:
        directory = RUN_DIR / mode
        if not (directory / "trial_timing.csv").is_file():
            continue
        trials = read_csv(directory / "trial_timing.csv")
        if len(trials) != 3:
            continue
        outcomes = read_csv(directory / "results" / "trial_results.csv")
        poses = {
            row["start_seed"]: [float(row[key]) for key in (
                "initial_x", "initial_y", "initial_theta",
            )] for row in outcomes
        }
        if initial_poses is None:
            initial_poses = poses
        else:
            assert initial_poses == poses, f"Starting poses differ for {mode}"

        steps = read_csv(directory / "step_timing.csv")
        successful_steps = [step for step in steps if step["acados_status"] == "0"]
        assert len(successful_steps) == sum(int(row["successful_solver_steps"]) for row in outcomes)
        step_times = {
            key[:-2] + "_ms": summarize([
                1000 * float(step[key]) for step in successful_steps
            ]) for key in ("query_s", "solve_nlp_s", "acados_s")
        }
        first_steps = [step for step in successful_steps if step["step"] == "1"]
        report[mode] = {
            "seeds": [int(row["seed"]) for row in trials],
            "statuses": [row["status"] for row in trials],
            "simulation_s": [float(row["simulation_s"]) for row in trials if row["simulation_s"]],
            "trial_wall_s": [float(row["trial_wall_s"]) for row in trials],
            "trial_wall_summary_s": summarize([float(row["trial_wall_s"]) for row in trials]),
            "initial_setup_s": [float(row["initial_setup_s"]) for row in trials if row["initial_setup_s"]],
            "successful_steps": len(successful_steps),
            "first_query_ms": [1000 * float(step["query_s"]) for step in first_steps],
            **step_times,
        }
        graph_path = directory / "graph_activity.jsonl"
        if graph_path.is_file():
            report[mode]["graph_runs"] = [
                json.loads(line) for line in graph_path.read_text().splitlines()
            ]
        report[mode]["obstacle_counts"] = [
            json.loads(line) for line in (directory / "obstacle_counts.jsonl").read_text().splitlines()
        ]
        assert len(report[mode]["obstacle_counts"]) == len(trials)
        assert all(row["active_obstacles"] == [17] for row in report[mode]["obstacle_counts"])
    output = {"paired_initial_poses": initial_poses, "modes": report}
    serialized = json.dumps(output, indent=2) + "\n"
    (RUN_DIR / "summary.json").write_text(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
