"""Publication-sized rendering; data and classification are unchanged."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "trial_outcomes_don084_087_20261110.csv"
STEM = "trial_outcomes_don084_087_publication"
SUCCESS = "Success trials"
PERSISTENT = "Feature-persistent failures"
SWITCHING = "Feature-switching failures"
STAGNATION = "Progress stagnation"
OTHER = "Other failures"
CATEGORIES = [SUCCESS, PERSISTENT, SWITCHING, STAGNATION, OTHER]
STYLE = {
    SUCCESS: dict(facecolor="#B8D8E8", edgecolor="white", hatch=None),
    PERSISTENT: dict(facecolor="#6B4C78", edgecolor="#F5EFF7", hatch="///"),
    SWITCHING: dict(facecolor="#D78F70", edgecolor="white", hatch=None),
    STAGNATION: dict(facecolor="#E9D69A", edgecolor="#806E47", hatch="xx"),
    OTHER: dict(facecolor="#BEBEBE", edgecolor="#777777", hatch=".."),
}
STACK_ORDER = [SWITCHING, PERSISTENT, OTHER, STAGNATION, SUCCESS]


def gray(color):
    r, g, b = to_rgb(color)
    lightness = .2126*r+.7152*g+.0722*b
    return (lightness,)*3


def make_figure(data, grayscale=False):
    plt.rcParams.update({"font.family":"Arial", "font.size":8.5,
        "axes.spines.top":False, "axes.spines.right":False,
        "axes.labelcolor":"#222222", "text.color":"#222222",
        "xtick.color":"#333333", "ytick.color":"#333333",
        "axes.edgecolor":"#777777", "axes.linewidth":.55,
        "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
        "hatch.linewidth":.4})
    fig, ax = plt.subplots(figsize=(7.16, 4.2))
    fig.subplots_adjust(left=.095, right=.99, bottom=.14, top=.84)
    styles = {name: dict(value) for name, value in STYLE.items()}
    if grayscale:
        for style in styles.values():
            style["facecolor"] = gray(style["facecolor"])
            style["edgecolor"] = gray(style["edgecolor"])
    label_records = []
    for method, offset, label in [("cc_sf",-.18,"SF"),("cc_mf",.18,"MF")]:
        group = data[data.method.eq(method)].set_index("don_id").reindex(range(84,88))
        positions = np.arange(4)+offset
        bottom = np.zeros(4)
        for category in STACK_ORDER:
            values = group[category+"_pct"].to_numpy()
            ax.bar(positions, values, bottom=bottom, width=.32, linewidth=.45,
                   zorder=3, **styles[category])
            for don, x, height, base in zip(range(84,88),positions,values,bottom):
                if height == 0:
                    continue
                midpoint = base+height/2
                if height >= 6:
                    ax.text(x, midpoint, f"{height:.0f}%", ha="center", va="center",
                            fontsize=8.5, color="white" if category==PERSISTENT else "#222222",
                            zorder=6)
                else:
                    # Keep the 2% slivers readable at final print size.
                    if method=="cc_mf":
                        anchor=(x+.16, midpoint)
                        text_xy=(x+.29, max(midpoint,5))
                        align="left"
                    else:
                        anchor=(x-.16, midpoint)
                        text_xy=(x-.29, midpoint)
                        align="right"
                    ax.annotate(f"{height:.0f}%", xy=anchor, xytext=text_xy,
                                fontsize=8, ha=align, va="center", color="#333333",
                                arrowprops=dict(arrowstyle="-",color="#555555",lw=.5,
                                                shrinkA=2,shrinkB=0),zorder=7)
                label_records.append(dict(don=don/100,method=method,category=category,pct=height))
            bottom += values
        assert np.allclose(bottom,100)
        ax.bar(positions, np.full(4,100), width=.32, facecolor="none",
               edgecolor="#808080", linewidth=.45, zorder=4)
        for x in positions:
            ax.text(x,102,"SF" if method=="cc_sf" else "MF",ha="center",va="bottom",
                    fontsize=9,weight="bold",color="#222222")
    ax.set_xlim(-.58,3.58)
    ax.set_ylim(0,109)
    ax.set_xticks(range(4),[f"{don/100:.2f}" for don in range(84,88)])
    ax.set_yticks(range(0,101,20))
    ax.tick_params(axis="x",length=0,pad=6,labelsize=8.5)
    ax.tick_params(axis="y",length=0,pad=5,labelsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E5E5E5",lw=.45)
    ax.set_ylabel("Trial outcomes (%)",fontsize=9,labelpad=7)
    ax.set_xlabel("Degree of Narrowness (DoN)",fontsize=9,labelpad=8)
    # Visually: success / persistent / switching; stagnation / other.
    legend_order=[SUCCESS,STAGNATION,PERSISTENT,OTHER,SWITCHING]
    handles=[Patch(label=cat,linewidth=.45,**styles[cat]) for cat in legend_order]
    fig.legend(handles,legend_order,loc="upper center",bbox_to_anchor=(.54,.993),
               ncol=3,frameon=False,fontsize=8,handlelength=1.5,
               columnspacing=1.5,handletextpad=.55,labelspacing=.65,borderaxespad=0)
    # In-figure title, caption and top-right explanatory text are intentionally absent.
    return fig,label_records


def main():
    data=pd.read_csv(SOURCE)
    assert len(data)==8 and data.completed_trials.eq(50).all()
    assert np.allclose(data[[c+"_pct" for c in CATEGORIES]].sum(axis=1),100)
    fig, labels=make_figure(data)
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"figures/{STEM}.{ext}",dpi=600,facecolor="white")
    plt.close(fig)
    gray_fig,_=make_figure(data,grayscale=True)
    gray_fig.savefig(OUT/f"figures/{STEM}_grayscale_check.png",dpi=220,facecolor="white")
    plt.close(gray_fig)
    settings=dict(source=SOURCE.name,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        figure_inches=[7.16,4.2],figure_mm=[7.16*25.4,4.2*25.4],
        typeface="Arial",font_sizes_pt=dict(axis=9,ticks=8.5,values=8.5,legend=8,small_callouts=8),
        palette={k:v["facecolor"] for k,v in STYLE.items()},hatches={k:v["hatch"] for k,v in STYLE.items()},
        formats=["600 dpi PNG","vector PDF with embedded TrueType fonts","editable-text SVG"],
        title=None,caption=None,top_right_note=None,values_unchanged=True,
        nonzero_label_count=len(labels),labels=labels,
        classification_notes="Original geometric-hazard reconstruction and inclusion of noncontact guard failures are unchanged.")
    (OUT/f"{STEM}_style.json").write_text(json.dumps(settings,indent=2)+"\n",encoding="utf-8")
    print("Saved publication figure (181.9 x 106.7 mm); all eight bars total 100%.")


if __name__=="__main__":
    main()
