"""Independent visual review of diverse existing failures; offline only."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'benchmark_runs/mf_sf_failure_draft_20261109/geometry_agent'))
from analyze_geometry_cases import OLD,load,first_guard,hazards,vertices
D=pd.read_csv(OLD/'tables/trials_enriched.csv')
D['don_i']=(D.nominal_don*100).round().astype(int)
D=D[(D.cohort=='B') & D.optimizer_type.isin(['cc_sf','cc_mf']) & (D.status=='failure')]
R=[]
for r in D.itertuples():
 m,z=load(r);g=first_guard(m);k=g if g is not None else len(z['poses'])-1
 h,w=hazards(z['poses'][max(0,k-20):k+1],m)
 u=z['applied_inputs'];p=z['poses'];b=max(0,k-20)
 R.append(dict(don_i=r.don_i,don=r.don_i/100,method=r.optimizer_type,seed=r.start_seed,guard_index=g,
  event_t=z['pose_times_s'][k],x=p[k,0],y=p[k,1],theta=p[k,2],v=u[k-1,0],omega=u[k-1,1],
  end_clearance_mm=1000*h[-1].min(),target=int(h[-1].argmin()),previous_nearest=int(h[-2].argmin()),
  last2s_distance_m=np.linalg.norm(np.diff(p[b:k+1,:2],axis=0),axis=1).sum(),
  last2s_heading_change=np.unwrap(p[b:k+1,2])[-1]-np.unwrap(p[b:k+1,2])[0],
  last2s_v_reversals=int(np.sum(u[b:k-1,0]*u[b+1:k,0]<0)),
  failure_reason=r.failure_reason))
pd.DataFrame(R).to_csv(OUT/'failure_motion_inventory.csv',index=False)

# Chosen to span method, width, reverse/forward, feature-switch/no-switch,
# location, boundary/contact/positive clearance and the unique stagnation case.
CASES=[
 (75,'cc_mf',23),(82,'cc_mf',2),(82,'cc_mf',36),(82,'cc_sf',15),(84,'cc_mf',37),
 (84,'cc_sf',1),(84,'cc_sf',9),(84,'cc_sf',22),(85,'cc_sf',16),(85,'cc_mf',5),
 (86,'cc_sf',3),(86,'cc_sf',7),(86,'cc_mf',0),(86,'cc_mf',16),(86,'cc_mf',23),
 (87,'cc_sf',0),(87,'cc_sf',14),(87,'cc_mf',3),(87,'cc_mf',14),(87,'cc_mf',0)]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
chosen=[]
for page in range(4):
 fig,axes=plt.subplots(3,5,figsize=(18,10.5),layout='constrained')
 for j,(di,meth,seed) in enumerate(CASES[page*5:(page+1)*5]):
  r=D[(D.don_i==di)&(D.optimizer_type==meth)&(D.start_seed==seed)].iloc[0]
  m,z=load(r);g=first_guard(m);k=g if g is not None else len(z['poses'])-1
  start=max(0,k-(110 if g is None else 20));p=z['poses'];u=z['applied_inputs'];t=z['pose_times_s']
  h,w=hazards(p[start:k+1],m)
  q=next(x for x in R if x['don_i']==di and x['method']==meth and x['seed']==seed);chosen.append(q)
  ax=axes[0,j]
  for idx,o in enumerate(m['geometry']['obstacle_polygons']):
   ax.add_patch(Polygon(o,facecolor='#e0e0e0',edgecolor='#999999',lw=.5))
  ax.plot(p[:k+1,0],p[:k+1,1],color='#3c779c',alpha=.45,lw=1)
  ax.plot(p[start:k+1,0],p[start:k+1,1],color='#b75921',lw=1.5)
  for ii in sorted(set([0,len(w)//2,len(w)-2,len(w)-1])):
   ax.add_patch(Polygon(w[ii],fill=False,edgecolor=('#b75921' if ii==len(w)-1 else '#bd977e'),lw=(1.4 if ii==len(w)-1 else .7),alpha=.9))
  ax.scatter(p[k,0],p[k,1],marker='x',c='#b75921',s=25)
  ax.set(xlim=(p[k,0]-.22,p[k,0]+.22),ylim=(p[k,1]-.22,p[k,1]+.22),aspect='equal',xlabel='x (m)',ylabel='y (m)')
  ax.set_title(f'{meth[3:].upper()} DoN {di/100:.2f}, seed {seed}\nt={t[k]:.1f}s, c={1000*h[-1].min():.3f}mm')
  ax=axes[1,j]
  chosen_ids=sorted(set(np.argsort(h[-1])[:2].tolist()+[int(h[-2].argmin())]))
  for f in chosen_ids:
   lab=f'O{f}' if f<13 else {13:'top',14:'left',15:'bottom',16:'right'}[f]
   ax.plot(t[start:k+1]-t[k],1000*h[:,f],marker='.',ms=3,label=lab)
  ax.axhline(0,c='#555555',lw=.7);ax.set(xlabel='Time before event (s)',ylabel='Fixed hazard clearance (mm)');ax.legend(fontsize=7)
  ax=axes[2,j]
  ax.plot(t[start:k]-t[k],u[start:k,0]*1000,c='#246fa3',label='v (mm/s)')
  ax.set(xlabel='Time before event (s)',ylabel='v (mm/s)');ax.axhline(0,c='#777777',lw=.5)
  ay=ax.twinx();ay.plot(t[start:k]-t[k],u[start:k,1],c='#b75921',ls='--',label='omega (rad/s)');ay.set_ylabel('omega (rad/s)',color='#b75921')
  ax.set_title(f'Last input v={u[k-1,0]*1000:.2f}mm/s, w={u[k-1,1]:.3f}rad/s',fontsize=9)
 fig.suptitle(f'Failure visual review {page+1}/4 — actual poses and applied inputs; event = first guard or terminal stagnation',fontsize=13)
 fig.savefig(OUT/f'review_grid_{page+1}.png',dpi=160)
 plt.close(fig)
pd.DataFrame(chosen).to_csv(OUT/'reviewed_cases.csv',index=False)
print(pd.DataFrame(chosen).to_string(index=False))
