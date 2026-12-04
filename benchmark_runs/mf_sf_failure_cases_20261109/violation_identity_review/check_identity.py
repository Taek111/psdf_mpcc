from pathlib import Path
import csv,json,collections,importlib.util,numpy as np
OUT=Path('benchmark_runs/mf_sf_failure_cases_20261109/violation_identity_review')
spec=importlib.util.spec_from_file_location('geometry_helpers',Path('benchmark_runs/mf_sf_failure_draft_20261109/geometry_agent/analyze_geometry_cases.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
R=list(csv.DictReader(open('benchmark_runs/mf_sf_failure_cases_20261109/classified_failure_trials.csv',encoding='utf-8-sig')))

def name(j):return 'obstacle_'+str(j) if j<13 else ['boundary_top','boundary_left','boundary_bottom','boundary_right'][j-13]

def label(a,v):
 others=[x for x in v if x!=a]
 if not len(v):return 'none'
 if a in v:return 'A_only' if not others else 'A_and_other'
 return 'other_only' if len(others)==1 else 'other_multiple'

rows=[]
for x in R:
 if not x['guard_index']:continue
 p=Path(x['metadata_path']);m=json.load(open(p,encoding='utf-8'))
 with np.load(Path(x['trace_path'])) as z:
  k=int(float(x['guard_index']));q=z['poses'][k-1:k+1]
 h,_=g.hazards(q,m);a=int(np.argmin(h[0]));v=np.flatnonzero(h[1]<=.00005+1e-12).tolist();c=np.flatnonzero(h[1]<=0).tolist();prev_ties=np.flatnonzero(h[0]<=h[0,a]+1e-12).tolist()
 rec={key:x[key] for key in ['don','method','seed','outcome_class','hazard_relation','guard_index','first_geometry_limit_index','old_hazard','terminal_hazard','min_clearance_mm']}
 rec.update({'A':name(a),'A_previous_mm':1000*h[0,a],'A_current_mm':1000*h[1,a],'threshold_targets':';'.join(name(j) for j in v),'threshold_target_count':len(v),'threshold_identity':label(a,v),'contact_targets':';'.join(name(j) for j in c),'contact_target_count':len(c),'contact_identity':label(a,c),'previous_nearest_ties':';'.join(name(j) for j in prev_ties),'previous_nearest_tie_count':len(prev_ties),'threshold_distances_mm':json.dumps({name(j):1000*h[1,j] for j in v}),'contact_distances_mm':json.dumps({name(j):1000*h[1,j] for j in c})})
 rows.append(rec)
with open(OUT/'violation_identity_trials.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for title,rr in [('all244',rows),('nonconflict_nonpositive',[x for x in rows if x['hazard_relation']!='old_relief_new_approach' and x['outcome_class']=='nonpositive_failure']),('both_worsen_nonpositive',[x for x in rows if x['hazard_relation']=='both_worsen' and x['outcome_class']=='nonpositive_failure'])]:
 print(title,'n',len(rr))
 print('threshold',collections.Counter((x['method'],x['threshold_identity']) for x in rr))
 print('physical_contact',collections.Counter((x['method'],x['contact_identity']) for x in rr))
print('ties',collections.Counter(x['previous_nearest_tie_count'] for x in rows))
print('subset details')
for x in rows:
 if x['hazard_relation']!='old_relief_new_approach' and x['outcome_class']=='nonpositive_failure':print({k:x[k] for k in ['don','method','seed','hazard_relation','A','A_previous_mm','A_current_mm','threshold_targets','threshold_identity','contact_targets','contact_identity']})
