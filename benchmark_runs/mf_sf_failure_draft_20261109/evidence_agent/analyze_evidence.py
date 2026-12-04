import csv,json,pathlib,collections
root=pathlib.Path('benchmark_runs/rectangle_don_sweep_50_20261105_current_sf')
manifest=json.load(open(root/'suite_manifest.json',encoding='utf-8'))
cl=list(csv.DictReader(open('benchmark_runs/rectangle_analysis_20261105_current_sf/offline_clearance/clearance_trials.csv',encoding='utf-8')))
cl={(round(float(x['nominal_don']),2),x['optimizer_type'],int(x['start_seed'])):x for x in cl if x['experiment']=='don_sweep'}
rows=[]; statuses=collections.Counter(); mismatches=[]; keys=collections.Counter()
for w in manifest['widths']:
 wr=root/w['results_dir']
 rr=list(csv.DictReader(open(wr/'trial_results.csv',encoding='utf-8')))
 for r in rr:
  if r['optimizer_type'] not in ['cc_sf','cc_mf']:continue
  p=wr/'runs'/r['configuration_id']/f"trial_{int(r['trial_number']):04d}"/'data/raw_trace_metadata.json'
  m=json.load(open(p,encoding='utf-8')); info=m['solver_status_infos']; keys.update(tuple(sorted(x)) for x in info)
  statuses.update((r['optimizer_type'],str(x.get('raw_status'))) for x in info)
  runtime=m['outcome']['optimizer_runtime_stats']; c=cl[(round(w['nominal_don'],2),r['optimizer_type'],int(r['start_seed']))]
  reason=r['failure_reason']
  cat='success' if r['status']=='success' else 'stage0_guard' if 'safe_stop_stage0' in reason else 'stagnation' if 'movement' in reason or 'stagnation' in reason or 'stuck_for_' in reason else 'solver_failure' if 'consecutive_unsuccessful' in reason else r['status']
  events=[]; current=None
  for i,x in enumerate(info):
   st=x.get('raw_status')
   if st!=current:
    if current is not None:events[-1]['end']=i-1
    events.append({'status':st,'start':i,'end':i});current=st
   else:events[-1]['end']=i
  guards=[e for e in events if e['status']=='safe_stop_stage0']
  if r['status']!=m['outcome']['status'] or (r['failure_reason'] or '')!=(m['outcome']['failure_reason'] or ''):mismatches.append(str(p))
  row={**{k:r[k] for k in ['optimizer_type','start_seed','trial_number','status','failure_reason','final_time','safe_stop_count','last_solve_mode']},'don':w['nominal_don'],'width_id':w['width_id'],'category':cat,'contact':int(float(c['zero_clearance_samples'])+float(c['negative_boundary_samples'])>0),'clearance_min_mm':c['clearance_min_mm'],'zero_clearance_samples':c['zero_clearance_samples'],'negative_boundary_samples':c['negative_boundary_samples'],'metadata_path':str(p),'info_steps':len(info),'pose_count':m['array_counts']['poses'],'input_count':m['array_counts']['applied_inputs'],'first_guard_step':guards[0]['start'] if guards else '', 'guard_episodes':len(guards),'longest_guard_run':max((e['end']-e['start']+1 for e in guards),default=0),'guard_steps_from_info':sum(e['end']-e['start']+1 for e in guards)}
  row.update({'runtime_'+k:v for k,v in runtime.items()})
  rows.append(row)
 groups=[]
 for method in ['cc_sf','cc_mf']:
  a=[r for r in rows if r['width_id']==w['width_id'] and r['optimizer_type']==method]
  cc=collections.Counter(r['category'] for r in a)
  groups.append({'don':w['nominal_don'],'method':method,'n':len(a),**dict(cc),'contact_trials':sum(r['contact'] for r in a),'contact_failure_trials':sum(r['contact'] and r['status']!='success' for r in a),'contact_success_trials':sum(r['contact'] and r['status']=='success' for r in a)})
 print(groups,flush=True)
out=pathlib.Path('benchmark_runs/mf_sf_failure_draft_20261109/evidence_agent')
cols=sorted(set().union(*(x.keys() for x in rows)))
with open(out/'trial_evidence.csv','w',newline='',encoding='utf-8') as f:
 writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
print('status counts',statuses)
print('info schemas',keys)
print('mismatch_count',len(mismatches))
print('reason counts',collections.Counter((r['optimizer_type'],r['failure_reason'].split('(')[0]) for r in rows))
json.dump({'per_step_statuses':[(list(k),v) for k,v in statuses.items()],'info_schemas':[(list(k),v) for k,v in keys.items()],'outcome_mismatches':mismatches},open(out/'audit.json','w',encoding='utf-8'),indent=2)
