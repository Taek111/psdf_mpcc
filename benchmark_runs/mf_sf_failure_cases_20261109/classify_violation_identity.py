"""Compare the previous nearest hazard against all actually violated hazards."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PREVIOUS=ROOT/"benchmark_runs/mf_sf_failure_draft_20261109"
sys.path.insert(0,str(PREVIOUS/"geometry_agent"))
from analyze_geometry_cases import hazards, load

NAMES=[f"obstacle_{i}" for i in range(13)]+["top_boundary","left_boundary","bottom_boundary","right_boundary"]
raw=pd.read_csv(PREVIOUS/"tables/trial_outcome_evidence.csv")
inventory=pd.read_csv(OUT/"classified_failure_trials.csv")
raw=raw[raw.status.eq("failure")].sort_values(["don_id","optimizer_type","start_seed"])
lookup=inventory.set_index(["don_id","method","seed"])
records=[]
distances=[]
for row in raw.itertuples():
    old=lookup.loc[(row.don_id,row.optimizer_type,row.start_seed)]
    rec=dict(don_id=row.don_id,method=row.optimizer_type,seed=row.start_seed,
             previous_relation=old.hazard_relation,outcome_class=old.outcome_class,
             previous_motion_class=old.main_case,
             in_previous_other_collision=bool(old.outcome_class=="nonpositive_failure"
                 and old.hazard_relation!="old_relief_new_approach"))
    if old.outcome_class=="stagnation":
        rec.update(violation_class="stagnation",contact_class="no_contact")
        records.append(rec)
        continue
    meta,z=load(row)
    k=int(old.first_geometry_limit_index)
    h,_=hazards(z["poses"][[k-1,k]],meta)
    a,b=int(np.argmin(h[0])),int(np.argmin(h[1]))
    assert h[0].min()>.00005
    assert h[1].min()<=.00005+1e-12
    assert NAMES[a]==old.old_hazard and NAMES[b]==old.terminal_hazard
    for j,name in enumerate(NAMES):
        distances.append(dict(don_id=row.don_id,method=row.optimizer_type,seed=row.start_seed,
             hazard=name,d_before_mm=1000*h[0,j],d_after_mm=1000*h[1,j],
             is_previous_nearest=j==a,is_next_nearest=j==b,
             violates_clearance_limit=bool(h[1,j]<=.00005+1e-12),
             nonpositive=bool(h[1,j]<=0)))
    def identify(ids):
        if not len(ids): return "no_contact"
        old_hit=a in ids
        other_hit=any(j!=a for j in ids)
        if old_hit and other_hit: return "old_and_other"
        if old_hit: return "old_only"
        return "other_only"
    violations=np.flatnonzero(h[1]<=.00005+1e-12)
    physical=np.flatnonzero(h[1]<=0)
    rec.update(event_index=k,event_time_s=z["pose_times_s"][k],old_hazard=NAMES[a],next_nearest=NAMES[b],
         old_before_mm=1000*h[0,a],old_after_mm=1000*h[1,a],
         next_before_mm=1000*h[0,b],next_after_mm=1000*h[1,b],
         violated_hazards=";".join(NAMES[j] for j in violations),n_violated=len(violations),
         violation_class=identify(violations),contact_class=identify(physical),
         physical_contact_hazards=";".join(NAMES[j] for j in physical),
         n_physical_contacts=len(physical),
         multi_new_hazards_without_old=bool(a not in violations and len(violations)>1))
    records.append(rec)
result=pd.DataFrame(records)
assert len(result)==245
result.to_csv(OUT/"violation_identity_trials.csv",index=False)
pd.DataFrame(distances).to_csv(OUT/"violation_identity_distances.csv",index=False)
result.groupby(["method","violation_class"]).size().rename("trials").to_csv(OUT/"violation_identity_summary.csv")
result.groupby(["don_id","method","violation_class"]).size().rename("trials").to_csv(OUT/"violation_identity_by_don.csv")
result[result.in_previous_other_collision].groupby(["method","violation_class"]).size().rename("trials").to_csv(OUT/"other_collision_violation_identity.csv")
settings=dict(reference="A = previous actual-pose nearest geometric hazard, not logged optimizer feature",
              event="First stored pose with minimum geometric clearance <=0.05 mm; matches first guard in all 244 cases",
              hazard_set=NAMES,violation_threshold_mm=.05,numerical_tolerance_m=1e-12,
              definition={"old_only":"Only A is below the clearance threshold",
                          "other_only":"A remains above threshold; at least one different hazard violates",
                          "old_and_other":"A and at least one different hazard both violate"},
              physical_contact_definition="Separate flags at <=0 mm, without tolerance, on the same actual event pose",
              limitations="Geometric hard-clearance proxy; no claims about internal candidate-feature IDs or affine/chance-constraint residuals. Previous pose has no violating hazard, so labels compare to the previous nearest hazard, not to an already violated feature.")
(OUT/"violation_identity_method.json").write_text(json.dumps(settings,indent=2)+"\n",encoding="utf-8")
for title,group in [("ALL",result),("PREVIOUS OTHER COLLISION",result[result.in_previous_other_collision]),
                    ("BOTH WORSEN COLLISION",result[result.in_previous_other_collision & result.previous_relation.eq("both_worsen")])]:
    print(title)
    print(group.groupby(["method","violation_class"]).size().to_string())
    print("PHYSICAL:",group.groupby(["method","contact_class"]).size().to_dict())
print("MULTIPLE HAZARDS")
print(result[result.n_violated.gt(1)][["don_id","method","seed","old_hazard","violated_hazards","old_before_mm","old_after_mm","next_after_mm","contact_class"]].to_string(index=False))
