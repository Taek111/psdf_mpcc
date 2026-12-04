"""Symmetric descriptive geometric signature on all B SF/MF failures."""
import json
import numpy as np
import pandas as pd
from analyze_geometry_cases import OLD, OUT, load, first_guard, hazards

df = pd.read_csv(OLD / 'tables/trials_enriched.csv')
df['don_i'] = (df.nominal_don * 100).round().astype(int)
df = df[(df.cohort == 'B') & df.optimizer_type.isin(['cc_sf', 'cc_mf'])]
cl = pd.read_csv(OLD / 'offline_clearance/clearance_trials.csv')
cl['don_i'] = (cl.nominal_don * 100).round().astype(int)
cl = cl[cl.experiment == 'don_sweep']
mins = {(r.don_i, r.optimizer_type, r.start_seed): r.clearance_min_mm for r in cl.itertuples()}
records=[]
for row in df.sort_values(['don_i','optimizer_type','start_seed']).itertuples():
    rec=dict(don_i=row.don_i, don=row.don_i/100, method=row.optimizer_type, seed=row.start_seed, status=row.status,
             terminal_guard=False, direct_transfer_failure=False, transfer_within_1s_failure=False,
             previous_hazard=None, guard_hazard=None, old_increase_mm=None, new_decrease_mm=None,
             min_clearance_mm=mins[(row.don_i,row.optimizer_type,row.start_seed)])
    if row.status=='failure':
        m,z=load(row)
        g=first_guard(m)
        if g is not None:
            assert row.failure_reason=='consecutive_unsuccessful_control_steps(20): safe_stop_stage0'
            h,_=hazards(z['poses'],m)
            assert abs(1000*h.min()-rec['min_clearance_mm'])<1e-9
            a,b=int(np.argmin(h[g-1])),int(np.argmin(h[g]))
            dx,dy=h[g,a]-h[g-1,a],h[g-1,b]-h[g,b]
            witnessed=[]
            for k in range(max(1,g-9),g+1):
                aa,bb=int(np.argmin(h[k-1])),int(np.argmin(h[k]))
                if aa!=bb and h[k,aa]-h[k-1,aa]>.0001 and h[k-1,bb]-h[k,bb]>.0001:
                    witnessed.append(k)
            rec.update(terminal_guard=True,direct_transfer_failure=(a!=b and dx>.0001 and dy>.0001),
                       transfer_within_1s_failure=bool(witnessed),previous_hazard=a,guard_hazard=b,
                       old_increase_mm=1000*dx,new_decrease_mm=1000*dy,guard_t_s=z['pose_times_s'][g])
    records.append(rec)
out=pd.DataFrame(records)
out.to_csv(OUT/'all_terminal_transfer_trials.csv',index=False)
summary=out.groupby(['don','method']).agg(n=('seed','size'),failures=('status',lambda x:(x=='failure').sum()),
    terminal_guard_failures=('terminal_guard','sum'),direct_transfer_failures=('direct_transfer_failure','sum'),
    transfer_within_1s_failures=('transfer_within_1s_failure','sum')).reset_index()
summary['direct_transfer_failure_rate']=summary.direct_transfer_failures/summary.n
summary['transfer_within_1s_failure_rate']=summary.transfer_within_1s_failures/summary.n
summary.to_csv(OUT/'all_terminal_transfer_summary.csv',index=False)
sens=[]
for eps in [.05,.1,.2]:
    flag=(out.terminal_guard & (out.previous_hazard!=out.guard_hazard)
          & (out.old_increase_mm>eps) & (out.new_decrease_mm>eps))
    tmp=out.assign(transfer=flag).groupby(['don','method']).agg(n=('seed','size'),count=('transfer','sum')).reset_index()
    tmp['epsilon_mm']=eps
    sens.append(tmp)
pd.concat(sens,ignore_index=True).to_csv(OUT/'direct_transfer_threshold_sensitivity.csv',index=False)
print(summary.to_string(index=False))
(OUT/'symmetric_scan_method.json').write_text(json.dumps(dict(
    denominator='All 50 completed trials in each B DoN/method group, 1800 rows total.',
    numerator='Failure ending in repeated stage-0 guard, with distinct nearest geometric hazard A->B, clearance to A increasing >0.1 mm and to B decreasing >0.1 mm on immediately preceding applied-input interval (direct); secondary window = last 1.0 s.',
    exclusions='No simulations/solver calls. Successful trajectories are not scanned for benign switches, and their failure-associated indicators are false by definition; these are not total switch incidence rates.',
    feature_scope='13 interior polygons, four signed boundaries; wall duplicates removed. Not optimizer feature identity. Ignores within-obstacle switches.',
    stopped_state='The first safe_stop_stage0 is indexed against the pre-control pose. The triggering input belongs to previous interval.',
    descriptive_only='Post-hoc signature and threshold, not causal classification. SF and MF are current implementations with other formulation differences.',
    threshold_sensitivity='Primary diagnostic threshold 0.1 mm; direct-transfer count sensitivity at 0.05/0.1/0.2 mm saved separately.'
),indent=2),encoding='utf-8')
