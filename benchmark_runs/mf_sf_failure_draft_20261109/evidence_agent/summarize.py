import csv,collections,pathlib
p=pathlib.Path('benchmark_runs/mf_sf_failure_draft_20261109/evidence_agent')
r=list(csv.DictReader(open(p/'trial_evidence.csv',encoding='utf-8')))
groups=[];paired=[]
for don in sorted(set(float(x['don']) for x in r)):
 pairs={}
 for method in ['cc_sf','cc_mf']:
  rr=[x for x in r if float(x['don'])==don and x['optimizer_type']==method]
  for x in rr:pairs.setdefault(x['start_seed'],{})[method]=x
  out={'don':don,'method':method,'n':len(rr),'success':sum(x['status']=='success' for x in rr),'contact_or_boundary_failure':sum(x['contact']=='1' and x['status']!='success' for x in rr),'positive_guard_failure':sum(x['category']=='stage0_guard' and x['contact']=='0' for x in rr),'stagnation_failure':sum(x['failure_reason'].startswith('stuck_for_') for x in rr),'obstacle_zero_trials':sum(int(x['zero_clearance_samples'])>0 for x in rr),'boundary_negative_trials':sum(int(x['negative_boundary_samples'])>0 for x in rr),'guard_trials':sum(x['category']=='stage0_guard' for x in rr)}
  assert out['n']==out['success']+out['contact_or_boundary_failure']+out['positive_guard_failure']+out['stagnation_failure']
  groups.append(out)
 out={'don':don,'paired_n':len(pairs)}
 for metric,test in [('success',lambda x:x['status']=='success'),('contact_or_boundary',lambda x:x['contact']=='1')]:
  c=collections.Counter((test(a['cc_sf']),test(a['cc_mf'])) for a in pairs.values())
  out.update({metric+'_'+k:c[coords] for k,coords in [('both',(True,True)),('neither',(False,False)),('sf_only',(True,False)),('mf_only',(False,True))]})
 paired.append(out)
for filename,rr in [('don_summary.csv',groups),('paired_summary.csv',paired)]:
 with open(p/filename,'w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=list(rr[0]));writer.writeheader();writer.writerows(rr)
print('paired narrow',paired[-4:])
