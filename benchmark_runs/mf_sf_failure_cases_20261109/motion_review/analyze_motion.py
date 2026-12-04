from pathlib import Path
import csv,json,numpy as np,collections
OUT=Path('benchmark_runs/mf_sf_failure_cases_20261109/motion_review')
R=list(csv.DictReader(open('benchmark_runs/mf_sf_failure_draft_20261109/evidence_agent/trial_evidence.csv',encoding='utf-8')))

def reversals(values,threshold,min_run=2):
    sign=np.where(values>threshold,1,np.where(values < -threshold,-1,0))
    runs=[]
    for i,v in enumerate(sign):
        if runs and v==runs[-1][0]:runs[-1][2]=i+1
        else:runs.append([int(v),i,i+1])
    accepted=[(s,a,b) for s,a,b in runs if s and b-a>=min_run]
    return sum(accepted[i][0]!=accepted[i-1][0] for i in range(1,len(accepted))),accepted
rows=[]
for x in R:
    if x['status']=='success':continue
    p=Path(x['metadata_path']);a=np.load(p.with_name('raw_trace.npz'))
    meta=json.load(open(p,encoding='utf-8'))
    n=int(x['first_guard_step']) if x['first_guard_step'] else len(a['applied_inputs'])
    q=a['poses'][:n+1];t=a['pose_times_s'][:n+1];u=a['applied_inputs'][:n]
    for window in [2,3,10,1000]:
        start=max(0,n-int(round(window/0.1)))
        qq=q[start:];tt=t[start:];uu=u[start:];theta=np.unwrap(qq[:,2]);dtheta=np.diff(theta)
        dist=np.linalg.norm(np.diff(qq[:,:2],axis=0),axis=1)
        net=np.linalg.norm(qq[-1,:2]-qq[0,:2]);travel=sum(dist)
        out={k:x[k] for k in ['don','optimizer_type','start_seed','category','contact','clearance_min_mm','metadata_path']}
        out.update({'window_s':window if window!=1000 else 'full','t_start_s':tt[0],'t_end_s':tt[-1],'n_inputs':len(uu),'net_displacement_mm':net*1000,'path_length_mm':travel*1000,'net_to_path_ratio':net/travel if travel else 0,'heading_net_rad':theta[-1]-theta[0],'heading_range_rad':np.ptp(theta),'heading_total_variation_rad':sum(abs(dtheta)),'reverse_distance_mm':sum(dist[uu[:,0]<0])*1000,'reverse_duration_s':sum(uu[:,0]<-.005)*.1,'v_min_mps':min(uu[:,0]),'v_max_mps':max(uu[:,0]),'omega_min_radps':min(uu[:,1]),'omega_max_radps':max(uu[:,1]),'omega_saturation_steps':sum(abs(uu[:,1])>=.99),'v_saturation_steps':sum(abs(uu[:,0])>=.99)})
        for threshold in [.002,.005,.01,.02]:out[f'v_reversals_{threshold}']=reversals(uu[:,0],threshold)[0]
        for threshold in [.025,.05,.1,.2]:out[f'omega_reversals_{threshold}']=reversals(uu[:,1],threshold)[0]
        rows.append(out)
with open(OUT/'motion_windows.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('stall')
for x in rows:
 if x['category']=='stagnation':print(x)
print('last3 v >=2 .005 rev')
for x in rows:
 if x['window_s']==3 and x['v_reversals_0.005']>=2:print({k:x[k] for k in ['don','optimizer_type','start_seed','net_displacement_mm','path_length_mm','heading_range_rad','v_reversals_0.005','v_reversals_0.01','omega_reversals_0.05','omega_reversals_0.1']})
print('last3 angular >=2 .1 rev')
for x in rows:
 if x['window_s']==3 and x['omega_reversals_0.1']>=2:print({k:x[k] for k in ['don','optimizer_type','start_seed','net_displacement_mm','path_length_mm','heading_range_rad','v_reversals_0.005','v_reversals_0.01','omega_reversals_0.05','omega_reversals_0.1']})
