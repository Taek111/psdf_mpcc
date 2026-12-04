from pathlib import Path
import csv,json,numpy as np,importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
from matplotlib.collections import LineCollection
ROOT=Path.cwd();OUT=Path('benchmark_runs/mf_sf_failure_cases_20261109/motion_review')
spec=importlib.util.spec_from_file_location('geom',ROOT/'benchmark_runs/mf_sf_failure_draft_20261109/geometry_agent/analyze_geometry_cases.py')
geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)
r=list(csv.DictReader(open('benchmark_runs/mf_sf_failure_draft_20261109/evidence_agent/trial_evidence.csv',encoding='utf-8')))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','figure.dpi':150})

def load(method,don,seed):
 x=next(x for x in r if x['optimizer_type']==method and float(x['don'])==don and int(x['start_seed'])==seed)
 p=Path(x['metadata_path']);m=json.load(open(p,encoding='utf-8'))
 with np.load(p.with_name('raw_trace.npz')) as z:a={k:z[k] for k in z.files}
 return x,m,a

def mapdraw(ax,m):
 for poly in m['geometry']['obstacle_polygons']:
  ax.add_patch(Polygon(poly,facecolor='#eeeeee',edgecolor='#888888',linewidth=.6))
 ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')

def control(ax,t,u,title,unit):
 ax.step(t,np.r_[u,u[-1]],where='post',color='#315d91',lw=1.4);ax.axhline(0,color='#777777',lw=.7);ax.grid(alpha=.2);ax.set_xlabel('Time (s)');ax.set_ylabel(unit);ax.set_title(title,loc='left',fontweight='bold')

x,m,a=load('cc_mf',.75,23);sx,sm,sa=load('cc_sf',.75,23)
q=a['poses'];t=a['pose_times_s'];u=a['applied_inputs'];j=len(u)-100;d,w=geom.hazards(q,m)
fig,ax=plt.subplots(2,2,figsize=(11.5,8.4),gridspec_kw={'height_ratios':[1.3,1]})
mapdraw(ax[0,0],m)
ax[0,0].plot(sa['poses'][:,0],sa['poses'][:,1],color='#167c80',lw=1.5,label=f"SF: success ({sa['pose_times_s'][-1]:.1f} s)")
ax[0,0].plot(q[:,0],q[:,1],color='#d07923',lw=1.5,label='MF: stagnation (32.1 s)')
ax[0,0].plot(q[j:,0],q[j:,1],color='#b33653',lw=2.5,label='MF final 10 s')
ax[0,0].scatter(*q[-1,:2],s=45,marker='x',color='#b33653',zorder=5)
ax[0,0].set_xlim(-.02,1.97);ax[0,0].set_ylim(-.02,.92);ax[0,0].legend(loc='lower right',fontsize=8,framealpha=.95)
ax[0,0].set_title('(a) Paired route, DoN 0.75, seed 23',loc='left',fontweight='bold')
mapdraw(ax[0,1],m)
cm=plt.get_cmap('viridis');ids=np.linspace(j,len(q)-1,5,dtype=int)
for k in ids:
 color=cm((t[k]-t[j])/10)
 ax[0,1].add_patch(Polygon(w[k],fill=False,edgecolor=color,lw=1.1,alpha=.9))
seg=np.stack([q[j:-1,:2],q[j+1:,:2]],axis=1)
lc=LineCollection(seg,cmap='viridis',norm=plt.Normalize(t[j],t[-1]),linewidth=2.3);lc.set_array(t[j:-1]);ax[0,1].add_collection(lc)
ax[0,1].scatter(*q[j,:2],marker='o',color=cm(0),s=25,zorder=4)
ax[0,1].scatter(*q[-1,:2],marker='x',color='#b33653',s=45,zorder=4)
ax[0,1].set_xlim(1.035,1.25);ax[0,1].set_ylim(.49,.735)
cb=fig.colorbar(lc,ax=ax[0,1],fraction=.045,pad=.02);cb.set_label('Time (s)')
ax[0,1].set_title('(b) MF final 10 s: repeated local maneuvers',loc='left',fontweight='bold')
control(ax[1,0],t[j:],u[j:,0]*1000,'(c) Forward / reverse command','v (mm/s)')
ax[1,0].axhspan(-5,5,color='#aaa',alpha=.15,label='±5 mm/s deadband');ax[1,0].legend(loc='upper right',fontsize=8)
control(ax[1,1],t[j:],u[j:,1],'(d) Alternating turn command',r'$\omega$ (rad/s)')
fig.suptitle('A contact-free stagnation case in MF',fontsize=15,fontweight='bold',y=1.015)
fig.text(.5,.012,'Final 10 s: net displacement 27.94 mm; traveled 122.90 mm; reverse travel 47.45 mm.\nAll 321 solver calls succeed; no guard stop; trial minimum clearance 0.275 mm.',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.065,1,1]);fig.savefig(OUT/'mf_stall_seed23.png');fig.savefig(OUT/'mf_stall_seed23.pdf');plt.close(fig)

fig,ax=plt.subplots(4,1,figsize=(11,8),sharex=True)
control(ax[0],t,u[:,0]*1000,'(a) Translational command, full trial','v (mm/s)')
control(ax[1],t,u[:,1],'(b) Angular command, full trial',r'$\omega$ (rad/s)')
ax[2].plot(t,np.rad2deg(np.unwrap(q[:,2])),lw=1.3);ax[2].set_ylabel('Heading (deg)');ax[2].grid(alpha=.2)
ax[3].plot(t,d.min(1)*1000,lw=1.3);ax[3].set_ylabel('Clearance (mm)');ax[3].set_xlabel('Time (s)');ax[3].grid(alpha=.2)
for aa in ax:aa.axvspan(t[j],t[-1],color='#efcf9b',alpha=.35);aa.set_xlim(0,t[-1])
fig.suptitle('MF DoN 0.75, seed 23 — full recorded motion',fontsize=14,fontweight='bold');fig.tight_layout();fig.savefig(OUT/'mf_stall_full_timeline.png');plt.close(fig)

x,m,a=load('cc_sf',.87,13);end=int(x['first_guard_step']);j=end-30
q=a['poses'];t=a['pose_times_s'];u=a['applied_inputs'];d,w=geom.hazards(q[:end+1],m)
fig,ax=plt.subplots(2,2,figsize=(11,8))
mapdraw(ax[0,0],m)
for k in [j,j+10,j+20,end]:ax[0,0].add_patch(Polygon(w[k],fill=False,edgecolor=cm((k-j)/30),lw=1.2))
ax[0,0].plot(q[j:end+1,0],q[j:end+1,1],color='#315d91',lw=1.8)
ax[0,0].scatter(*q[end,:2],marker='x',color='#b33653',s=60)
center=q[j:end+1,:2].mean(0);ax[0,0].set_xlim(center[0]-.15,center[0]+.15);ax[0,0].set_ylim(center[1]-.15,center[1]+.15)
ax[0,0].set_title('(a) Last 3 s before the guard',loc='left',fontweight='bold')
control(ax[0,1],t[j:end+1],u[j:end,0]*1000,'(b) Forward / reverse motion','v (mm/s)')
control(ax[1,0],t[j:end+1],u[j:end,1],'(c) Angular command',r'$\omega$ (rad/s)')
ax[1,1].plot(t[j:end+1],d[j:end+1].min(1)*1000,lw=1.5);ax[1,1].axhline(0,color='#b33653',lw=.8);ax[1,1].set_xlabel('Time (s)');ax[1,1].set_ylabel('Exact clearance (mm)');ax[1,1].grid(alpha=.2);ax[1,1].set_title('(d) Contact at the final moving pose',loc='left',fontweight='bold')
fig.suptitle('SF DoN 0.87, seed 13 — a local reversal case',fontsize=14,fontweight='bold')
fig.text(.5,.012,'Last 3 s: traveled 82.16 mm; net displacement 9.59 mm; two sustained v reversals at ±10 mm/s.\nThe subsequent 20 zero-input guard steps are excluded.',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.065,1,1]);fig.savefig(OUT/'sf_local_reversal_seed13.png');fig.savefig(OUT/'sf_local_reversal_seed13.pdf');plt.close(fig)
print('plots written',OUT)
