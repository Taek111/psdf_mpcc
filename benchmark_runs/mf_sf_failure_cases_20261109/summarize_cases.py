"""Make trial labels and scientific figures from the audited endpoint analysis."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PREVIOUS=ROOT/"benchmark_runs/mf_sf_failure_draft_20261109"
sys.path.insert(0,str(PREVIOUS/"geometry_agent"))
from analyze_geometry_cases import load,hazards

CLASSES=["A_forward","B_reverse","C_rotation","D_mixed","E_stagnation"]
LABELS=["A  Forward approach","B  Reverse approach","C  Rotation clearance loss",
        "D  Translation + rotation","E  Back-and-forth stagnation"]
COLORS=["#C66A36","#386C9C","#83689A","#C7A444","#73777B"]

data=pd.read_csv(OUT/"failure_case_inventory.csv")
data["main_case"]=np.select(
    [data.case.eq("stagnation"),data.case.eq("rotation_only"),
     data.case.isin(["coupled","both_sufficient"]),data.reverse.fillna(False).astype(bool)],
    ["E_stagnation","C_rotation","D_mixed","B_reverse"],default="A_forward")
data["hazard_relation"]=np.select(
    [data.case.eq("stagnation"),~data.hazard_changed.fillna(False).astype(bool),
     data.old_hazard_gain_mm.gt(.000001),data.old_hazard_gain_mm.lt(-.000001)],
    ["not_applicable","same_hazard","old_relief_new_approach","both_worsen"],default="negligible")
data["near_classification_boundary"]=((data.translation_margin_to_threshold_mm.abs()<.01)
                                      |(data.rotation_margin_to_threshold_mm.abs()<.01))
data.to_csv(OUT/"classified_failure_trials.csv",index=False)
index=pd.MultiIndex.from_product([range(70,88),["cc_sf","cc_mf"]],names=["don_id","method"])
summary=(data.groupby(["don_id","method","main_case"]).size().unstack(fill_value=0)
         .reindex(columns=CLASSES,fill_value=0).reindex(index,fill_value=0).reset_index())
summary["all_trials"]=50
summary["failed_trials"]=summary[CLASSES].sum(axis=1)
summary.to_csv(OUT/"case_counts_by_don.csv",index=False)
data.groupby(["method","main_case"]).size().unstack(fill_value=0).reindex(columns=CLASSES).to_csv(OUT/"case_counts_total.csv")
data.groupby(["don_id","method","main_case","hazard_relation"]).size().rename("trials").to_csv(OUT/"case_hazard_relation_counts.csv")

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"svg.fonttype":"none"})
(OUT/"figures").mkdir(exist_ok=True)
fig,axes=plt.subplots(2,1,figsize=(11,6.5),sharex=True,sharey=True)
for ax,method in zip(axes,["cc_sf","cc_mf"]):
    g=summary[summary.method.eq(method)]
    bottom=np.zeros(len(g))
    for cls,label,color,hatch in zip(CLASSES,LABELS,COLORS,[None,"///",None,"..","xx"]):
        ax.bar(g.don_id,g[cls],bottom=bottom,width=.74,label=label,color=color,
               edgecolor="white",linewidth=.35,hatch=hatch)
        bottom+=g[cls].to_numpy()
    ax.set_ylim(0,52)
    ax.set_yticks([0,10,20,30,40,50])
    ax.set_ylabel("Failure trials / 50 attempts")
    ax.set_title("CC-SF" if method=="cc_sf" else "CC-MF",loc="left",fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E4E4E4",lw=.6)
    for don in [84,85,86,87]:
        n=int(g[g.don_id.eq(don)].failed_trials.iloc[0])
        ax.text(don,n+.8,str(n),ha="center",va="bottom",fontsize=9)
axes[-1].set_xticks(range(70,88),[f"{x/100:.2f}" for x in range(70,88)])
axes[-1].tick_params(axis="x",labelsize=9)
axes[-1].set_xlabel("Degree of Narrowness (DoN)")
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc="upper center",bbox_to_anchor=(.53,.985),frameon=False,fontsize=9)
fig.subplots_adjust(top=.84,bottom=.15,left=.09,right=.985,hspace=.32)
fig.text(.09,.035,"Cases describe observed failure motion. Endpoint geometry uses the first 0.05 mm clearance-limit crossing.\n"
         "D includes joint-only crossings and cases where either endpoint component suffices; successful trials are not shown.",fontsize=9,color="#444444")
for ext in ["png","pdf","svg"]:
    fig.savefig(OUT/f"figures/failure_cases_by_don.{ext}",dpi=220)
plt.close(fig)

chosen=[("A_forward","cc_mf",82,2),("B_reverse","cc_sf",84,22),
        ("C_rotation","cc_sf",84,1),("D_joint","cc_sf",86,10),
        ("D_both","cc_sf",85,0),("E_stagnation","cc_mf",75,23)]
selection=[]
for code,method,don,seed in chosen:
    row=data[(data.method==method)&(data.don_id==don)&(data.seed==seed)].iloc[0].to_dict()
    row["gallery_id"]=code
    selection.append(row)
pd.DataFrame(selection).to_csv(OUT/"representative_cases.csv",index=False)
raw=pd.read_csv(PREVIOUS/"tables/trial_outcome_evidence.csv")
fig,axes=plt.subplots(2,3,figsize=(12,8.5),layout="constrained")
titles=["A  Forward approach","B  Reverse approach","C  Rotation clearance loss",
        "D1  Joint movement required","D2  Either component sufficient","E  Back-and-forth stagnation"]
for ax,chosen_item,title in zip(axes.flat,chosen,titles):
    code,method,don,seed=chosen_item
    row=raw[(raw.optimizer_type==method)&(raw.don_id==don)&(raw.start_seed==seed)].iloc[0]
    meta,z=load(row)
    h,w=hazards(z["poses"],meta)
    rec=data[(data.method==method)&(data.don_id==don)&(data.seed==seed)].iloc[0]
    if code=="E_stagnation":
        k=len(z["poses"])-1; start=max(0,k-100)
    else:
        k=int(rec.first_geometry_limit_index); start=max(0,k-15)
    for o in meta["geometry"]["obstacle_polygons"]:
        ax.add_patch(Polygon(o,fc="#E2E2E2",ec="#9C9C9C",lw=.5))
    ax.plot(z["poses"][start:k+1,0],z["poses"][start:k+1,1],color="#313131",lw=1.3)
    for ii,color,ls,alpha in [(start,"#777777","--",.65),(k-1,"#386C9C","-",.85),(k,"#C66A36","-",1)]:
        ax.add_patch(Polygon(w[ii],fill=False,ec=color,lw=1.2,ls=ls,alpha=alpha))
    p=z["poses"][k,:2]
    theta=z["poses"][k,2]
    ax.arrow(*p,.035*np.cos(theta),.035*np.sin(theta),width=.001,head_width=.009,color="#C66A36",length_includes_head=True)
    ax.set_aspect("equal")
    ax.set_xlim(p[0]-.16,p[0]+.16);ax.set_ylim(p[1]-.16,p[1]+.16)
    ax.set_xlabel("x (m)");ax.set_ylabel("y (m)")
    ax.set_title(f"{title}\n{method.replace('cc_','').upper()} | DoN {don/100:.2f} | seed {seed}",fontsize=10)
    if code=="E_stagnation":
        note="Final 10 s: path 122.9 mm; net 27.9 mm\nClearance remains 3.29–9.35 mm"
    else:
        note=(f"v = {rec.v_mps*1000:.2f} mm/s; omega = {rec.omega_radps:.3f} rad/s\n"
              f"Target clearance {rec.previous_target_distance_mm:.3f} → {rec.actual_target_distance_mm:.3f} mm")
    ax.text(.02,.02,note,transform=ax.transAxes,fontsize=8,va="bottom",
            bbox=dict(fc="white",ec="none",alpha=.86,pad=3))
fig.suptitle("Observed failure cases: actual trajectory and robot footprint",fontsize=14)
fig.get_layout_engine().set(rect=(0,.035,1,.965))
fig.text(.5,.008,"Footprints: window start (dashed gray), preceding pose (blue), event/final pose (orange). Arrow: body heading, not travel direction.",
         ha="center",fontsize=9,color="#444444")
for ext in ["png","pdf"]:
    fig.savefig(OUT/f"figures/representative_failure_cases.{ext}",dpi=220)
plt.close(fig)
print(data.groupby(["method","main_case"]).size().to_string())
print("Wrote classifications and two figures.")
