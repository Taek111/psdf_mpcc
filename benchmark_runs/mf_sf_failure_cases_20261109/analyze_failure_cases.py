"""Classify recorded failure motion by endpoint geometry, without solver runs."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PREVIOUS = ROOT / "benchmark_runs/mf_sf_failure_draft_20261109"
sys.path.insert(0, str(PREVIOUS / "geometry_agent"))
from analyze_geometry_cases import load, hazards, first_guard, local, GEOM

THRESHOLD_M = 0.00005
TOL_M = 1e-12


def hazard_name(i):
    return (f"obstacle_{i}" if i < 13 else
            ["top_boundary", "left_boundary", "bottom_boundary", "right_boundary"][i-13])


def main():
    OUT.mkdir(exist_ok=True)
    frame = pd.read_csv(PREVIOUS / "tables/trial_outcome_evidence.csv")
    frame = frame[frame.status.eq("failure")].sort_values(["don_id", "optimizer_type", "start_seed"])
    assert len(frame) == 245
    records, sources = [], []
    scalar_errors = []
    for row in frame.itertuples():
        meta, arrays = load(row)
        q = arrays["poses"]
        times = arrays["pose_times_s"]
        inputs = arrays["applied_inputs"]
        h, world = hazards(q, meta)
        c = h.min(axis=1)
        assert abs(c.min()*1000-row.clearance_min_mm) < 1e-9
        assert len(q) == len(inputs)+1
        assert len(meta["solver_status_infos"]) == len(inputs)
        guard = first_guard(meta)
        hits = np.flatnonzero(c <= THRESHOLD_M+TOL_M)
        contacts = np.flatnonzero(c <= 0)
        event = int(hits[0]) if len(hits) else None
        rec = dict(don_id=row.don_id, don=row.don_id/100, method=row.optimizer_type,
                   seed=row.start_seed, outcome_class=row.outcome_class,
                   failure_reason=row.failure_reason, guard_index=guard,
                   first_geometry_limit_index=event,
                   first_nonpositive_index=int(contacts[0]) if len(contacts) else None,
                   min_clearance_mm=c.min()*1000,
                   trace_path=str(local(row.raw_trace_path).relative_to(ROOT)),
                   metadata_path=str(local(row.raw_trace_metadata_path).relative_to(ROOT)))
        if event is None:
            assert guard is None and row.outcome_class == "stagnation"
            rec.update(case="stagnation", terminal_time_s=times[-1])
        else:
            assert event > 0
            k = event
            b = int(np.argmin(h[k]))
            a = int(np.argmin(h[k-1]))
            q0, q1 = q[k-1], q[k]
            qt = np.array([q1[0], q1[1], q0[2]])
            qr = np.array([q0[0], q0[1], q1[2]])
            mixed_h, _ = hazards(np.vstack([qt, qr]), meta)
            d0, d1 = h[k-1, b], h[k, b]
            dt, dr = mixed_h[:, b]
            t_hit = bool(dt <= THRESHOLD_M+TOL_M)
            r_hit = bool(dr <= THRESHOLD_M+TOL_M)
            case = {(True, False): "translation_only", (False, True): "rotation_only",
                    (False, False): "coupled", (True, True): "both_sufficient"}[(t_hit, r_hit)]
            delta_theta = np.arctan2(np.sin(q1[2]-q0[2]), np.cos(q1[2]-q0[2]))
            rec.update(case=case, terminal_time_s=times[k],
                       geometry_guard_offset_steps=guard-k if guard is not None else None,
                       old_hazard=hazard_name(a), terminal_hazard=hazard_name(b),
                       hazard_changed=a != b,
                       old_hazard_gain_mm=(h[k,a]-h[k-1,a])*1000,
                       previous_target_distance_mm=d0*1000,
                       actual_target_distance_mm=d1*1000,
                       translation_endpoint_distance_mm=dt*1000,
                       rotation_endpoint_distance_mm=dr*1000,
                       translation_endpoint_global_min_mm=mixed_h[0].min()*1000,
                       rotation_endpoint_global_min_mm=mixed_h[1].min()*1000,
                       x_m=q1[0], y_m=q1[1], heading_deg=np.rad2deg(q1[2]),
                       dx_mm=(q1[0]-q0[0])*1000, dy_mm=(q1[1]-q0[1])*1000,
                       displacement_mm=np.linalg.norm(q1[:2]-q0[:2])*1000,
                       heading_change_deg=np.rad2deg(delta_theta),
                       v_mps=inputs[k-1,0], omega_radps=inputs[k-1,1],
                       reverse=bool(inputs[k-1,0] < -1e-6),
                       omega_saturated=bool(abs(inputs[k-1,1]) >= .999),
                       direct_avoidance_conflict=bool(a != b and h[k,a]-h[k-1,a] > .0001
                                                    and h[k-1,b]-h[k,b] > .0001),
                       translation_margin_to_threshold_mm=(dt-THRESHOLD_M)*1000,
                       rotation_margin_to_threshold_mm=(dr-THRESHOLD_M)*1000)
            for start_window, suffix in [(max(0,k-10), "1s"), (max(0,k-20), "2s")]:
                recent_q = q[start_window:k+1]
                recent_u = inputs[start_window:k,:2]
                rec["path_length_"+suffix+"_mm"] = 1000*np.linalg.norm(np.diff(recent_q[:,:2],axis=0),axis=1).sum()
                rec["net_displacement_"+suffix+"_mm"] = 1000*np.linalg.norm(recent_q[-1,:2]-recent_q[0,:2])
                rec["reverse_steps_"+suffix] = int((recent_u[:,0] < -.001).sum())
                rec["heading_range_"+suffix+"_deg"] = np.rad2deg(np.ptp(np.unwrap(recent_q[:,2])))
            # Independent scalar geometry checks for both mixed endpoint poses.
            for pose, expected in zip([qt,qr], mixed_h.min(axis=1)):
                scalar = GEOM.pose_clearance(pose,
                    [np.array(p) for p in meta["geometry"]["footprint_polygons"]],
                    [np.array(p) for p in meta["geometry"]["obstacle_polygons"]],
                    meta["geometry"]["bounds"])
                scalar_errors.append(abs(scalar-expected))
                assert abs(scalar-expected) < 1e-12
        records.append(rec)
        sources.append(dict(trace=rec["trace_path"], npz_sha256=hashlib.sha256(local(row.raw_trace_path).read_bytes()).hexdigest(),
                            metadata=rec["metadata_path"], metadata_sha256=hashlib.sha256(local(row.raw_trace_metadata_path).read_bytes()).hexdigest()))
    result = pd.DataFrame(records)
    result.to_csv(OUT / "failure_case_inventory.csv", index=False)
    categories = ["translation_only", "rotation_only", "coupled", "both_sufficient", "stagnation"]
    summary = result.groupby(["don_id", "method", "case"]).size().unstack(fill_value=0).reindex(columns=categories,fill_value=0)
    index = pd.MultiIndex.from_product([range(70,88),["cc_sf","cc_mf"]],names=["don_id","method"])
    summary = summary.reindex(index,fill_value=0).reset_index()
    summary["all_trials"] = 50
    summary["failures"] = summary[categories].sum(axis=1)
    summary.to_csv(OUT / "cases_by_don.csv", index=False)
    # Fixed interval/target sensitivity; threshold event itself is not reselected.
    sensitivity=[]
    nonstall=result[result.case.ne("stagnation")]
    for threshold_mm in [.025,.05,.075]:
        valid=nonstall.actual_target_distance_mm.le(threshold_mm+1e-9) & nonstall.previous_target_distance_mm.gt(threshold_mm+1e-9)
        for row in nonstall[valid].itertuples():
            t=row.translation_endpoint_distance_mm<=threshold_mm+1e-9
            r=row.rotation_endpoint_distance_mm<=threshold_mm+1e-9
            cls={(True,False):"translation_only",(False,True):"rotation_only",(False,False):"coupled",(True,True):"both_sufficient"}[(t,r)]
            sensitivity.append(dict(don_id=row.don_id,method=row.method,seed=row.seed,
                                    threshold_mm=threshold_mm,case=cls,baseline_case=row.case))
    pd.DataFrame(sensitivity).to_csv(OUT / "endpoint_threshold_sensitivity.csv", index=False)
    audit=dict(failure_trials=len(result), guard_trials=int(result.guard_index.notna().sum()),
               scalar_geometry_checks=len(scalar_errors), max_scalar_error_m=max(scalar_errors),
               first_geometry_guard_offsets=result.geometry_guard_offset_steps.value_counts().to_dict(),
               endpoint_threshold_m=THRESHOLD_M,numerical_tolerance_m=TOL_M,
               interpretation="Endpoint footprint decomposition for fixed event hazard; not a DD counterfactual input replay or optimizer causal diagnosis.",
               sources=sources)
    (OUT / "analysis_manifest.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(result.groupby(["method","case"]).size().to_string())
    print("Directions:")
    print(result.groupby(["method","case","reverse"]).size().to_string())
    print("Guard offsets:",audit["first_geometry_guard_offsets"])
    print("Hazards:")
    print(result.groupby(["method","terminal_hazard"]).size().to_string())


if __name__ == "__main__":
    main()
