"""Offline geometry evidence; no optimizer/simulation execution or source writes."""
from pathlib import Path
import json
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = ROOT / 'benchmark_runs/rectangle_analysis_20261105_current_sf'
SPEC = importlib.util.spec_from_file_location('snapshot_geometry', ROOT / 'benchmark_runs/rectangle_don_sweep_50_20261105_current_sf/source_snapshot/sim/start_perturbation.py')
GEOM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEOM)

def local(path):
    return ROOT / path[path.index('benchmark_runs/'):]

def load(row):
    meta = json.loads(local(row.raw_trace_metadata_path).read_text())
    with np.load(local(row.raw_trace_path)) as z:
        data = {k: z[k].copy() for k in z.files}
    return meta, data

def vertices(poses, poly):
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    rot = np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)
    return np.einsum('nij,kj->nki', rot, poly) + poses[:, None, :2]

def distance(w, o):
    """Exact convex polygon distance, vectorized over robot poses."""
    er = np.roll(w, -1, axis=1) - w
    eo = np.roll(o, -1, axis=0) - o
    ar = np.stack([-er[:, :, 1], er[:, :, 0]], axis=-1)
    ao = np.stack([-eo[:, 1], eo[:, 0]], axis=-1)
    axes = np.concatenate([ar, np.broadcast_to(ao, ar.shape)], axis=1)
    pr = np.einsum('nvi,nai->nva', w, axes)
    po = np.einsum('vi,nai->nva', o, axes)
    separated = np.any((pr.max(1) < po.min(1)) | (po.max(1) < pr.min(1)), axis=1)
    delta = w[:, :, None, :] - o[None, None, :, :]
    frac = (delta * eo[None, None, :, :]).sum(-1) / (eo * eo).sum(-1)[None, None, :]
    dr = np.linalg.norm(delta - np.clip(frac, 0, 1)[..., None] * eo[None, None, :, :], axis=-1).min((1, 2))
    delta = o[None, :, None, :] - w[:, None, :, :]
    frac = (delta * er[:, None, :, :]).sum(-1) / (er * er).sum(-1)[:, None, :]
    do = np.linalg.norm(delta - np.clip(frac, 0, 1)[..., None] * er[:, None, :, :], axis=-1).min((1, 2))
    return np.where(separated, np.minimum(dr, do), 0)

def hazards(poses, meta):
    g = meta['geometry']
    w = vertices(poses, np.array(g['footprint_polygons'][0]))
    assert len(g['obstacle_polygons']) == 17
    o = [np.array(x) for x in g['obstacle_polygons']]
    lo, hi = np.array(g['bounds'])
    ds = [distance(w, p) for p in o[:13]]
    ds += [hi[1] - w[:, :, 1].max(1), w[:, :, 0].min(1) - lo[0],
           w[:, :, 1].min(1) - lo[1], hi[0] - w[:, :, 0].max(1)]
    return np.column_stack(ds), w

def first_guard(meta):
    ids = [i for i, x in enumerate(meta['solver_status_infos']) if x['raw_status'] == 'safe_stop_stage0']
    return ids[0] if ids else None

def main():
    df = pd.read_csv(OLD / 'tables/trials_enriched.csv')
    df['don_i'] = (df.nominal_don * 100).round().astype(int)
    df = df[(df.cohort == 'B') & df.optimizer_type.isin(['cc_sf', 'cc_mf'])]
    cl = pd.read_csv(OLD / 'offline_clearance/clearance_trials.csv')
    cl['don_i'] = (cl.nominal_don * 100).round().astype(int)
    cl = cl[cl.experiment == 'don_sweep']
    mins = {(r.don_i, r.optimizer_type, r.start_seed): r.clearance_min_mm for r in cl.itertuples()}
    rows = []
    verification = []
    candidates = df[(df.optimizer_type == 'cc_sf') & (df.status == 'failure') & df.don_i.between(84, 86)].sort_values(['don_i', 'start_seed'])
    for row in candidates.itertuples():
        meta, z = load(row)
        g = first_guard(meta)
        if g is None:
            continue
        h, _ = hazards(z['poses'], meta)
        key = (row.don_i, row.optimizer_type, row.start_seed)
        error = abs(1000 * h.min() - mins[key])
        if error > 1e-9:
            raise ValueError((key, error))
        verification.append(dict(don=row.don_i/100, seed=row.start_seed, max_min_difference_mm=error))
        mf = df[(df.don_i == row.don_i) & (df.optimizer_type == 'cc_mf') & (df.start_seed == row.start_seed)].iloc[0]
        a, b = int(np.argmin(h[g-1])), int(np.argmin(h[g]))
        direct = (a != b and h[g, a] - h[g-1, a] > 0.0001 and h[g, b] - h[g-1, b] < -0.0001)
        witnessed = []
        for k in range(max(1, g-9), g+1):
            aa, bb = int(np.argmin(h[k-1])), int(np.argmin(h[k]))
            if aa != bb and h[k, aa] - h[k-1, aa] > .0001 and h[k, bb] - h[k-1, bb] < -.0001:
                witnessed.append(k)
        kind = 'boundary_incursion' if h.min() < 0 else ('obstacle_contact' if h.min() == 0 else 'positive_clearance_guard')
        rows.append(dict(don_i=row.don_i, don=row.don_i/100, seed=row.start_seed,
                         kind=kind, guard_t=z['pose_times_s'][g], guard_index=g,
                         min_clearance_mm=h.min()*1000, mf_success=mf.status=='success',
                         direct_transfer=bool(direct), prev_hazard=a, guard_hazard=b,
                         old_before_mm=h[g-1,a]*1000, old_after_mm=h[g,a]*1000,
                         new_before_mm=h[g-1,b]*1000, new_after_mm=h[g,b]*1000,
                         v_before_guard=z['applied_inputs'][g-1,0], omega_before_guard=z['applied_inputs'][g-1,1],
                         transfer_within_1s=bool(witnessed), transfer_indices=','.join(map(str,witnessed)),
                         trace=str(local(row.raw_trace_path).relative_to(ROOT))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'candidate_events.csv', index=False)
    pd.DataFrame(verification).to_csv(OUT / 'clearance_reconciliation.csv', index=False)
    chosen = []
    for kind in ['boundary_incursion','obstacle_contact','positive_clearance_guard']:
        pool = out[(out.kind == kind) & out.mf_success].sort_values(['direct_transfer','transfer_within_1s','don_i','seed'], ascending=[False,False,True,True])
        if len(pool):
            chosen.append(pool.iloc[0])
    selected = pd.DataFrame(chosen)
    selected.to_csv(OUT / 'selected_cases.csv', index=False)
    for event in selected.itertuples():
        plot_case(df, event)
    print(out.groupby(['kind','mf_success','direct_transfer']).size().to_string())
    print(selected.drop(columns=['trace']).to_string(index=False))
    (OUT / 'method.json').write_text(json.dumps(dict(
        scope='All SF failures at DoN 0.84, 0.85, 0.86; no simulation or solver call.',
        candidate_count=len(out),
        geometric_hazards='13 interior polygons plus top/left/bottom/right signed map boundaries. External wall polygons replaced to avoid counting the same wall twice.',
        transfer='Nearest geometric hazard changes A to B in one recorded step, d_A increases > 0.1 mm, d_B decreases > 0.1 mm. Last 1.0 s before first guard inspected. Not the controller-selected feature.',
        selection='For each boundary/contact/positive-guard category, restrict to paired MF success, then prefer direct transfer, transfer in last 1 s, lowest DoN, lowest seed. Illustrative outcome-selected cases, not representative frequency estimates.',
        discrete_sampling_s=.1, clearance_reconciled_trials=len(verification),
        source_min_max_abs_difference_mm=max(x['max_min_difference_mm'] for x in verification),
        limitations='Obstacle-level proxy misses within-polygon feature changes and does not recover linearization point, gradient, nominal predictions, or active constraint. Current SF/MF risk constraints differ beyond feature count.'
    ), indent=2), encoding='utf-8')

def plot_case(df, event):
    sf = df[(df.don_i == event.don_i) & (df.optimizer_type == 'cc_sf') & (df.start_seed == event.seed)].iloc[0]
    mf = df[(df.don_i == event.don_i) & (df.optimizer_type == 'cc_mf') & (df.start_seed == event.seed)].iloc[0]
    ms, zs = load(sf)
    mm, zm = load(mf)
    hs, ws = hazards(zs['poses'], ms)
    hm, wm = hazards(zm['poses'], mm)
    g = int(event.guard_index)
    errs = []
    for k in sorted(set([0,max(0,g-10),g-1,g])):
        exact=GEOM.pose_clearance(zs['poses'][k], [np.array(p) for p in ms['geometry']['footprint_polygons']], [np.array(p) for p in ms['geometry']['obstacle_polygons']], ms['geometry']['bounds'])
        errs.append(abs(exact-hs[k].min()))
    assert max(errs)<1e-12
    records=[]
    for method,z,h in [('SF',zs,hs),('MF',zm,hm)]:
        for k in range(len(h)):
            records.append(dict(method=method,t_s=z['pose_times_s'][k],x_m=z['poses'][k,0],y_m=z['poses'][k,1],theta_rad=z['poses'][k,2],clearance_mm=1000*h[k].min(),**{f'hazard_{i}_mm':h[k,i]*1000 for i in range(h.shape[1])}))
    name=f'case_don{event.don_i}_seed{event.seed}'
    pd.DataFrame(records).to_csv(OUT / (name+'_geometry.csv'),index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.7),gridspec_kw={'width_ratios':[1.0,1.25,1.1]},layout='constrained')
    ax=axes[0]
    for o in ms['geometry']['obstacle_polygons']:
        ax.add_patch(Polygon(o,fc='#dddddd',ec='#888888',lw=.5))
    ax.plot(zs['poses'][:g+1,0],zs['poses'][:g+1,1],color='#C66A21',lw=1.7,label='SF (failed)')
    ax.plot(zm['poses'][:,0],zm['poses'][:,1],color='#2266A0',lw=1.6,label='MF (reached goal)')
    for k in [max(0,g-10),max(0,g-5),g]:
        ax.add_patch(Polygon(ws[k],fill=False,ec='#C66A21',lw=1.0,alpha=.4+.6*(k==g)))
    p=zs['poses'][g,:2]
    ax.scatter(*p,c='#C66A21',marker='x',s=35,zorder=5)
    ax.set(xlim=(max(-.02,p[0]-.24),p[0]+.26),ylim=(max(-.02,p[1]-.24),min(.92,p[1]+.25)),xlabel='x (m)',ylabel='y (m)',title='(a) Actual trajectories and footprint')
    ax.set_aspect('equal'); ax.legend(loc='best',fontsize=7)
    ax=axes[1]
    a,b=int(event.prev_hazard),int(event.guard_hazard)
    if a==b:
        a,b=np.argsort(hs[g-1])[:2]
    labels={i:f'Obstacle {i}' for i in range(13)}
    labels.update({13:'Top boundary',14:'Left boundary',15:'Bottom boundary',16:'Right boundary'})
    start=max(0,g-15); end=min(len(hs),g+4)
    ax.plot(zs['pose_times_s'][start:end],hs[start:end,a]*1000,color='#745A9A',marker='o',ms=2.5,label=labels[int(a)])
    ax.plot(zs['pose_times_s'][start:end],hs[start:end,b]*1000,color='#997918',marker='s',ms=2.5,label=labels[int(b)])
    ax.axhline(0,color='#333333',lw=.8)
    ax.axvline(event.guard_t,color='#555555',ls='--',lw=1,label='First stage-0 stop')
    ax.set(xlabel='SF elapsed time (s)',ylabel='Exact clearance to fixed hazard (mm)',title='(b) SF approach to first guard stop')
    ax.legend(loc='best',fontsize=7)
    ax=axes[2]
    ax.plot(zs['pose_times_s'][start:g+3],hs[start:g+3].min(1)*1000,color='#C66A21',label='SF',lw=1.7)
    mk=int(np.argmin(np.linalg.norm(zm['poses'][:,:2]-p,axis=1)))
    sl=slice(max(0,mk-15),min(len(hm),mk+16))
    ax.plot(zm['pose_times_s'][sl]-zm['pose_times_s'][mk]+event.guard_t,hm[sl].min(1)*1000,color='#2266A0',ls='--',label='MF (spatially aligned)',lw=1.5)
    ax.axhline(0,color='#333333',lw=.8)
    ax.axvline(event.guard_t,color='#555555',ls=':',lw=1)
    ax.set(xlabel='Time aligned at SF stop / MF nearest position (s)',ylabel='Minimum geometric clearance (mm)',title='(c) Local passage comparison')
    ax.legend(loc='best',fontsize=7)
    fig.suptitle(f'DoN {event.don:.2f}, seed {event.seed}: {event.kind.replace("_", " ")} | geometry proxy, not logged active feature',fontsize=11)
    fig.savefig(OUT/(name+'.png'),dpi=190)
    fig.savefig(OUT/(name+'.pdf'))
    plt.close(fig)

if __name__=='__main__':
    main()
