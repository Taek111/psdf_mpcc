import csv,json,pathlib,importlib.util,numpy as np
out=pathlib.Path('benchmark_runs/mf_sf_failure_cases_20261109/motion_review')
r=list(csv.DictReader(open(out/'motion_windows.csv',encoding='utf-8')))
summ=[]
for win in ['2','3','10']:
 for method in ['cc_sf','cc_mf']:
  rr=[x for x in r if x['window_s']==win and x['optimizer_type']==method]
  for th in ['0.002','0.005','0.01','0.02']:
   summ.append({'window_s':win,'method':method,'v_deadband_mps':th,'minimum_same_sign_steps':2,'failure_trials':len(rr),'at_least_two_v_reversals':sum(int(x[f'v_reversals_{th}'])>=2 for x in rr),'reversals_and_low_progress':sum(int(x[f'v_reversals_{th}'])>=2 and float(x['net_displacement_mm'])<=30 and float(x['net_to_path_ratio'])<.5 for x in rr)})
with open(out/'reversal_sensitivity.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(summ[0]));w.writeheader();w.writerows(summ)
spec=importlib.util.spec_from_file_location('geom',pathlib.Path('benchmark_runs/mf_sf_failure_draft_20261109/geometry_agent/analyze_geometry_cases.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
x=next(x for x in r if x['category']=='stagnation' and x['window_s']=='10')
p=pathlib.Path(x['metadata_path']);m=json.load(open(p,encoding='utf-8'));a=np.load(p.with_name('raw_trace.npz'));d,_=g.hazards(a['poses'][-101:],m)
print('stall last10 clearance min,max mm',d.min()*1000,d.min(1).max()*1000)
