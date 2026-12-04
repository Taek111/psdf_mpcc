"""Offline SF/MF outcome comparison; no controller or simulator is imported."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SUITE = ROOT / "benchmark_runs/rectangle_don_sweep_50_20261105_current_sf"
PRIOR = ROOT / "benchmark_runs/rectangle_analysis_20261105_current_sf"


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    half = z/denom*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return center-half, center+half


def main():
    manifest_path = SUITE / "suite_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs = [manifest_path, PRIOR / "offline_clearance/clearance_trials.csv"]
    frames = []
    for width in manifest["widths"]:
        path = SUITE / width["results_dir"] / "trial_results.csv"
        inputs.append(path)
        frame = pd.read_csv(path)
        frame = frame[frame.optimizer_type.isin(["cc_sf", "cc_mf"])].copy()
        frame["don_id"] = round(100*width["nominal_don"])
        frame["width_id"] = width["width_id"]
        frame["source_trial_csv"] = str(path.relative_to(ROOT)).replace("\\", "/")
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    clearance = pd.read_csv(inputs[1])
    clearance = clearance[(clearance.experiment == "don_sweep") &
                          clearance.optimizer_type.isin(["cc_sf", "cc_mf"])].copy()
    clearance["don_id"] = (100*clearance.nominal_don).round().astype(int)
    keys = ["don_id", "optimizer_type", "start_seed"]
    fields = ["status", "available", "clearance_min_mm", "zero_clearance_samples",
              "negative_boundary_samples", "raw_trace_path"]
    data = raw.merge(clearance[keys+fields], on=keys, how="left",
                     suffixes=("", "_clearance"), validate="one_to_one", indicator=True)
    assert len(data) == 1800 and (data._merge == "both").all()
    assert (data.status == data.status_clearance).all()
    assert (data.available == 1).all()
    assert (data.raw_trace_path == data.raw_trace_path_clearance).all()
    assert data.status.isin(["success", "failure"]).all()
    data["nonpositive"] = data.clearance_min_mm <= 0
    data["stage0_terminal"] = data.failure_reason.fillna("").str.contains("safe_stop_stage0")
    data["stagnation_terminal"] = data.failure_reason.fillna("").str.startswith("stuck_")
    data["outcome_class"] = np.select(
        [data.nonpositive, data.status.eq("success"), data.stage0_terminal,
         data.stagnation_terminal],
        ["nonpositive_failure", "success", "positive_guard_failure", "stagnation"],
        default="other_failure")
    assert not (data.nonpositive & data.status.eq("success")).any()
    assert not data.outcome_class.eq("other_failure").any()
    classes = ["success", "nonpositive_failure", "positive_guard_failure", "stagnation"]
    summary = (data.groupby(["don_id", "optimizer_type", "outcome_class"])
               .size().unstack(fill_value=0).reindex(columns=classes, fill_value=0).reset_index())
    summary["n"] = summary[classes].sum(axis=1)
    assert (summary.n == 50).all()
    summary["success_rate"] = summary.success / summary.n
    summary["nonpositive_rate"] = summary.nonpositive_failure / summary.n
    for stem, column in [("success", "success"), ("nonpositive", "nonpositive_failure")]:
        intervals = [wilson(k, n) for k, n in zip(summary[column], summary.n)]
        summary[stem+"_wilson_low"] = [x[0] for x in intervals]
        summary[stem+"_wilson_high"] = [x[1] for x in intervals]
    pairs = []
    for don, group in data.groupby("don_id"):
        sf = group[group.optimizer_type.eq("cc_sf")].set_index("start_seed").sort_index()
        mf = group[group.optimizer_type.eq("cc_mf")].set_index("start_seed").sort_index()
        assert sf.index.equals(mf.index)
        assert np.allclose(sf[["initial_x", "initial_y", "initial_theta"]],
                           mf[["initial_x", "initial_y", "initial_theta"]], atol=1e-12, rtol=0)
        a, b = sf.success.eq(1), mf.success.eq(1)
        pairs.append(dict(don_id=don, n=len(sf), both_success=int((a & b).sum()),
                          both_failure=int((~a & ~b).sum()), sf_only_success=int((a & ~b).sum()),
                          mf_only_success=int((~a & b).sum()),
                          success_difference_pp=100*float((b.astype(int)-a.astype(int)).mean())))
    paired = pd.DataFrame(pairs)
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    summary.to_csv(OUT / "tables/outcomes_by_don.csv", index=False)
    paired.to_csv(OUT / "tables/paired_outcomes_by_don.csv", index=False)
    data.drop(columns="_merge").to_csv(OUT / "tables/trial_outcome_evidence.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.1), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, .85]})
    colors = ["#38699A", "#CB6236", "#D4B04C", "#6D7176"]
    labels = ["Goal reached; no nonpositive sample", "Nonpositive clearance + failure",
              "Positive clearance + guard failure", "Stagnation"]
    for ax, method, panel in zip(axes[:2], ["cc_sf", "cc_mf"], ["(a) CC-SF", "(b) CC-MF"]):
        group = summary[summary.optimizer_type.eq(method)].set_index("don_id").sort_index()
        bottom = np.zeros(len(group))
        for col, color, label in zip(classes, colors, labels):
            ax.bar(group.index, group[col], bottom=bottom, color=color, label=label,
                   width=.74, edgecolor="white", linewidth=.35,
                   hatch="///" if col == "positive_guard_failure" else None)
            bottom += group[col].to_numpy()
        ax.set_ylim(0, 52)
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.set_ylabel("Trials (n = 50)")
        ax.set_title(panel, loc="left", fontweight="bold", pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E7E7E7", linewidth=.6)
        for don in [84, 85, 86]:
            value = int(group.loc[don, "success"])
            ax.text(don, max(value/2, 2), str(value), color="white", ha="center", va="center",
                    fontweight="bold", fontsize=10)
    ax = axes[2]
    ax.bar(paired.don_id-.19, paired.mf_only_success, width=.36, color="#38699A", label="MF only success")
    ax.bar(paired.don_id+.19, -paired.sf_only_success, width=.36, color="#CB6236", label="SF only success")
    ax.axhline(0, color="#444444", linewidth=.8)
    ax.set_ylim(-11, 26)
    ax.set_yticks([-10, 0, 10, 20])
    ax.set_ylabel("Discordant pairs\n(signed count)")
    ax.set_title("(c) Matched initial pose and seed", loc="left", fontweight="bold", pad=8)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax.set_xticks(np.arange(70, 88), [f"{d/100:.2f}" for d in range(70, 88)])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Degree of Narrowness (DoN)")
    for axis in axes:
        axis.set_xlim(69.4, 87.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.52, .987), fontsize=9)
    fig.subplots_adjust(top=.90, bottom=.11, left=.09, right=.985, hspace=.34)
    fig.text(.09, .025, "Observed outcomes, not causal failure mechanisms. Nonpositive clearance: contact/overlap or map-boundary violation.\n"
             "Discrete poses at dt = 0.1 s; 50 paired seeds at each DoN. Blue-bar numbers denote successful trials.", fontsize=9,
             color="#444444", va="bottom")
    for suffix in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"figures/mf_sf_outcomes_by_don.{suffix}", dpi=220)
    plt.close(fig)
    evidence = {"scope": "B sweep only; SF and MF; existing data; no new driving experiments",
                "trial_count": len(data), "paired_pose_tolerance": 1e-12,
                "clearance_source": "previous strict offline audit, matched to original CSV by identity/path/status",
                "don_key": "round(nominal_don*100), avoiding float equality joins",
                "nonpositive_threshold_mm": 0.0,
                "inputs": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs]}
    (OUT / "outcome_analysis_manifest.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
