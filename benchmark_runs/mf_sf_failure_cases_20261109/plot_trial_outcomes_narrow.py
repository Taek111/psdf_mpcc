"""Requested 100% success/failure comparison at DoN 0.84--0.87."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_failure_breakdown import CATEGORIES, STYLE

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "failure_breakdown_by_don_20261110.csv"
STEM = "trial_outcomes_don084_087_20261110"
SUCCESS = "Success trials"


def main():
    data = pd.read_csv(SOURCE)
    data = data[data.don_id.between(84, 87)].copy()
    assert len(data) == 8 and data.completed_trials.eq(50).all()
    data[SUCCESS+"_count"] = data.successful_trials
    data[SUCCESS+"_pct"] = 100*data.successful_trials/data.completed_trials
    all_categories = [SUCCESS]+CATEGORIES
    assert np.allclose(data[[c+"_pct" for c in all_categories]].sum(axis=1),100)
    data.to_csv(OUT / f"{STEM}.csv",index=False)
    styles = {**STYLE, SUCCESS: dict(facecolor="#B9D0E1",edgecolor="#8DAABD",hatch=None)}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.labelcolor":"#35475A","text.color":"#35475A",
        "xtick.color":"#62758B","ytick.color":"#62758B",
        "axes.edgecolor":"#B4C0CC","axes.linewidth":.8,
        "pdf.fonttype":42,"svg.fonttype":"none","hatch.linewidth":.65})
    fig,ax=plt.subplots(figsize=(8.6,6.5))
    fig.subplots_adjust(left=.105,right=.985,bottom=.12,top=.70)
    stack_order=[CATEGORIES[2],CATEGORIES[1],CATEGORIES[3],CATEGORIES[0],SUCCESS]
    for method,offset,label,label_color in [
        ("cc_sf",-.18,"SF","#BA633B"),("cc_mf",.18,"MF","#2E6D9C")]:
        group=data[data.method.eq(method)].set_index("don_id").reindex(range(84,88))
        bottom=np.zeros(4)
        positions=np.arange(4)+offset
        for category in stack_order:
            values=group[category+"_pct"].to_numpy()
            ax.bar(positions,values,bottom=bottom,width=.32,linewidth=.7,
                   zorder=3,**styles[category])
            for x,y,base in zip(positions,values,bottom):
                if y >= 6:
                    ax.text(x,base+y/2,f"{y:.0f}%",ha="center",va="center",
                            fontsize=10.7,color="#26384A",zorder=5,
                            weight="bold" if category==SUCCESS else "normal")
            bottom += values
        assert np.allclose(bottom,100)
        for x in positions:
            ax.text(x,102,label,ha="center",va="bottom",fontsize=11,
                    weight="bold",color=label_color)
    ax.set_xlim(-.58,3.58)
    ax.set_ylim(0,110)
    ax.set_yticks(range(0,101,20))
    ax.set_xticks(range(4),[f"{d/100:.2f}" for d in range(84,88)])
    ax.tick_params(axis="x",length=0,pad=9)
    ax.tick_params(axis="y",length=0,pad=7)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E4E9EF",linewidth=.75)
    ax.set_ylabel("Trial outcomes (%)",labelpad=9)
    ax.set_xlabel("Degree of Narrowness (DoN)",labelpad=12)
    fig.text(.105,.957,"(a) Success and failure breakdown",fontsize=16,
             weight="bold",ha="left",va="top")
    handles=[Patch(label=c,linewidth=.7,**styles[c]) for c in all_categories]
    # Row-major visual order: success/stagnation, persistent/switching, other.
    legend_order=[0,2,4,1,3]
    fig.legend([handles[i] for i in legend_order],[all_categories[i] for i in legend_order],
               loc="upper left",bbox_to_anchor=(.105,.891),ncol=2,frameon=False,
               fontsize=10.5,handlelength=1.6,columnspacing=2.1,handletextpad=.7,
               borderaxespad=0,labelspacing=.65)
    # No lower caption and no top-right sample-size/method-order annotation.
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"figures/{STEM}.{ext}",dpi=260,facecolor="white")
    plt.close(fig)
    manifest=dict(scope="DoN 0.84--0.87, SF and MF, 50 completed trials per method/DoN",
        source=SOURCE.name,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        categories=all_categories,stack_order=stack_order,method_order=["SF left","MF right"],
        denominator="All completed trials; success plus four failures sum to 100% in every bar",
        requested_removals=["bottom caption","top-right explanatory annotation"],
        preserved_definition="Includes positive-clearance guard failures; geometric hazard identity, not logged optimizer-internal feature IDs")
    (OUT/f"{STEM}_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(data[["don","method",SUCCESS+"_pct","total_failure_pct"]].to_string(index=False))


if __name__=="__main__":
    main()
