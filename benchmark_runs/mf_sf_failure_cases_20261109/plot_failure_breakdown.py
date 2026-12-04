"""Paired stacked failure-incidence bars from recorded B sweep trials only."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SUITE = ROOT / "benchmark_runs/rectangle_don_sweep_50_20261105_current_sf"
STEM = "failure_breakdown_by_don_20261110"
CATEGORIES = ["Progress stagnation", "Feature-persistent failures",
              "Feature-switching failures", "Other failures"]
MAP = {"stagnation": CATEGORIES[0], "old_only": CATEGORIES[1],
       "other_only": CATEGORIES[2], "old_and_other": CATEGORIES[3]}
STYLE = {
    CATEGORIES[0]: dict(facecolor="#F4F0E5", edgecolor="#8794A1", hatch="////"),
    CATEGORIES[1]: dict(facecolor="#8796A3", edgecolor="#7D8D9A", hatch=None),
    CATEGORIES[2]: dict(facecolor="#D88768", edgecolor="#A88C7E", hatch=None),
    CATEGORIES[3]: dict(facecolor="#D4DAE0", edgecolor="#9CA9B6", hatch=".."),
}


def main():
    identity_path = OUT / "violation_identity_trials.csv"
    identities = pd.read_csv(identity_path)
    assert identities.violation_class.isin(MAP).all()
    identities["failure_case"] = identities.violation_class.map(MAP)
    keys = ["don_id", "method", "seed"]
    assert not identities.duplicated(keys).any()
    manifest_path = SUITE / "suite_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = [manifest_path, identity_path, OUT / "violation_identity_method.json"]
    frames = []
    for width in manifest["widths"]:
        path = SUITE / width["results_dir"] / "trial_results.csv"
        sources.append(path)
        frame = pd.read_csv(path)
        frame = frame[frame.optimizer_type.isin(["cc_sf", "cc_mf"])].copy()
        frame["don_id"] = round(100*width["nominal_don"])
        frame = frame.rename(columns={"optimizer_type": "method", "start_seed": "seed"})
        frames.append(frame[keys+["status", "initial_x", "initial_y", "initial_theta"]])
    trials = pd.concat(frames, ignore_index=True)
    assert len(trials) == 1800 and not trials.duplicated(keys).any()
    trials = trials.merge(identities[keys+["failure_case", "outcome_class"]], on=keys,
                          how="left", validate="one_to_one")
    assert trials.status.isin(["success", "failure"]).all()
    assert trials.status.eq("failure").equals(trials.failure_case.notna())
    records = []
    for (don, method), group in trials.groupby(["don_id", "method"]):
        n = len(group)
        counts = group.failure_case.value_counts()
        row = dict(don=don/100, don_id=don, method=method,
                   completed_trials=n, successful_trials=int(group.status.eq("success").sum()),
                   failure_trials=int(group.status.eq("failure").sum()))
        for category in CATEGORIES:
            row[category+"_count"] = int(counts.get(category, 0))
            row[category+"_pct"] = 100*row[category+"_count"]/n
        row["total_failure_pct"] = 100*row["failure_trials"]/n
        assert sum(row[c+"_count"] for c in CATEGORIES) == row["failure_trials"]
        records.append(row)
    data = pd.DataFrame(records).sort_values(["don_id", "method"])
    assert len(data) == 36 and data.completed_trials.eq(50).all()
    assert data.failure_trials.sum() == 245
    data.to_csv(OUT / f"{STEM}.csv", index=False)
    trials.to_csv(OUT / f"{STEM}_trial_membership.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#35475A", "text.color": "#35475A",
                         "xtick.color": "#62758B", "ytick.color": "#62758B",
                         "axes.edgecolor": "#B4C0CC", "axes.linewidth": .8,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "hatch.linewidth": .65})
    fig, ax = plt.subplots(figsize=(14.8, 6.1))
    fig.subplots_adjust(left=.065, right=.987, bottom=.20, top=.76)
    positions = np.arange(18)
    width = .32
    stack_order = [CATEGORIES[2], CATEGORIES[1], CATEGORIES[3], CATEGORIES[0]]
    for method, offset, label, label_color in [
            ("cc_sf", -.18, "SF", "#BA633B"),
            ("cc_mf", .18, "MF", "#2E6D9C")]:
        group = data[data.method.eq(method)].set_index("don_id").reindex(range(70, 88))
        bottoms = np.zeros(18)
        for category in stack_order:
            values = group[category+"_pct"].to_numpy()
            ax.bar(positions+offset, values, width=width, bottom=bottoms,
                   linewidth=.65, zorder=3, **STYLE[category])
            bottoms += values
        assert np.allclose(bottoms, group.total_failure_pct)
        for x, height in zip(positions+offset, bottoms):
            ax.text(x, height+1.25, label, color=label_color, fontsize=8.7,
                    weight="bold", ha="center", va="bottom", zorder=5)

    ax.set_xlim(-.62, 17.62)
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(positions, [f"{i/100:.2f}" for i in range(70,88)])
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E9EF", linewidth=.75, zorder=0)
    ax.set_ylabel("Failure incidence (% of all trials)", labelpad=10)
    ax.set_xlabel("Degree of Narrowness (DoN)", labelpad=12)
    fig.text(.065, .956, "(a) Failure breakdown", fontsize=17, weight="bold", ha="left", va="top")
    # Two rows follow the requested category order when read left to right.
    handles = [Patch(label=category, linewidth=.7, **STYLE[category]) for category in CATEGORIES]
    fig.legend([handles[i] for i in [0,2,1,3]], [CATEGORIES[i] for i in [0,2,1,3]],
               loc="upper left", bbox_to_anchor=(.065,.904), ncol=2, frameon=False,
               fontsize=11, handlelength=1.6, columnspacing=3.1,
               handletextpad=.7, borderaxespad=0, labelspacing=.7)
    fig.text(.987, .822, "50 trials per method at each DoN  |  Left: SF; right: MF",
             ha="right", fontsize=10, color="#62758B")
    fig.text(.065, .071,
             "Failure categories include positive-clearance guard terminations at the 0.05 mm safety threshold. Other failures: 0.",
             fontsize=9.4, ha="left", color="#62758B")
    fig.text(.065, .036,
             "Feature identity is reconstructed at the obstacle / map-boundary level from actual poses; optimizer-internal feature IDs were not logged.",
             fontsize=9.4, ha="left", color="#62758B")
    (OUT / "figures").mkdir(exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"figures/{STEM}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)
    info = dict(
        generated_kst_date="2026-11-10", scope="B sweep; CC-SF and CC-MF; DoN 0.70–0.87",
        denominator="Actual completed trials for each method/DoN; 50 in all 36 groups",
        units="Percent of all completed trials, not percent of failures",
        mapping=MAP, legend=CATEGORIES, stack_order=stack_order,
        method_order=["SF left", "MF right"], total_trials=len(trials), failure_trials=245,
        positive_clearance_guard_failures=int(identities.outcome_class.eq("positive_guard_failure").sum()),
        interpretation="Four failure mechanisms/patterns retained; guard/contact is an outcome tag, not an extra case.",
        uncertainty="Descriptive observed counts; no intervals displayed on stacked bars and no significance claim.",
        sources=[dict(path=str(path.relative_to(ROOT)).replace("\\", "/"),
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sources])
    (OUT / f"{STEM}_manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(data[["don", "method", "completed_trials", "failure_trials", "total_failure_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
