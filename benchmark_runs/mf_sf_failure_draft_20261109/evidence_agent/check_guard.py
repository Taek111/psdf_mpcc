import csv,numpy as np,pathlib,json,collections
p=pathlib.Path('benchmark_runs/mf_sf_failure_draft_20261109/evidence_agent')
r=list(csv.DictReader(open(p/'trial_evidence.csv',encoding='utf-8')))
g=[x for x in r if x['category']=='stage0_guard']
checks=[]
for x in g:
 a=np.load(pathlib.Path(x['metadata_path']).with_name('raw_trace.npz'))
 j=int(x['first_guard_step'])
 checks.append({'don':x['don'],'method':x['optimizer_type'],'seed':x['start_seed'],'first_guard_step':j,'first_guard_time_s':float(a['pose_times_s'][j]),'guard_input_abs_max':float(np.max(np.abs(a['applied_inputs'][j:,:2]))),'guard_pose_change_max':float(np.max(np.abs(a['poses'][j:]-a['poses'][j]))),'previous_input_v':float(a['applied_inputs'][j-1,0]),'previous_input_omega':float(a['applied_inputs'][j-1,1])})
with open(p/'guard_episode_checks.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
print('guard input and pose max',max(x['guard_input_abs_max'] for x in checks),max(x['guard_pose_change_max'] for x in checks))
print('stagnation',[(x['don'],x['optimizer_type'],x['start_seed'],x['final_time'],x['failure_reason']) for x in r if x['category']=='stagnation'])
