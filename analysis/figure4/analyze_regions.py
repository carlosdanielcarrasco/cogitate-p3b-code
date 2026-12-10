"""Common cortical regional summaries for task role and response timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg

from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, TARGET, attach_blocks, processed, role_weights
from analyze_timing import (RT_LIMIT, TIME, fold_results, loss_gains, model_predictors, raw_timing,
                            sufficient_runs, timing_design)
from audit_support import output_index, read_json, read_table, retained, truth

LATE = (GRID_MS >= 250) & (GRID_MS < 750)
POST = (GRID_MS >= 0) & (GRID_MS < 1800)


def timing_candidate(rt, duration, run, offset, next_onset):
    if not (RT_LIMIT[0] <= rt <= RT_LIMIT[1]) or next_onset <= rt:
        return None
    return dict(rt_ms=rt, duration_s=duration, run=run, offset_ms=offset, next_onset_ms=next_onset)


def fit_role(rows, scalar):
    roles = np.array([r["role"] for r in rows])
    split = np.array([int(r["run"]) % 2 for r in rows])
    no_press = np.isin(roles, (RELEVANT, IRRELEVANT))
    estimates = []
    for parity in (0,1):
        train = split != parity
        test = (split == parity) & no_press
        target, irrelevant = train & (roles == TARGET), train & (roles == IRRELEVANT)
        if min(target.sum(), irrelevant.sum()) < 10:
            return None
        orientation = np.sign(scalar[target].mean(axis=0) - scalar[irrelevant].mean(axis=0))
        a = role_weights([r for r, keep in zip(rows, test) if keep])
        if a is None:
            return None
        estimate = np.einsum("i,ij->j", a[0], scalar[test])
        estimates.append(orientation*estimate)
    return np.mean(estimates, axis=0)


def fit_timing(rows, traces):
    if not sufficient_runs(rows):
        return None
    x, mask, split, _, boundaries = timing_design(rows)
    errors = sum(fold_results(model_predictors(x, mask, split, p, boundaries), traces)[0]
                 for p in (0,1))
    gains = np.full(errors.shape[1],np.nan)
    for j in range(errors.shape[1]):
        if np.isfinite(errors[:,j]).all() and np.all(errors[:,j]>0):
            gains[j] = loss_gains(errors[:,j])[1]
    return gains


def source_operator(unit, directory, ep, definitions):
    import mne

    inverse = mne.minimum_norm.read_inverse_operator(directory/"meg-inv.fif", verbose="ERROR")
    selected = read_json(Path(unit["pointer"]))
    if selected["subject"] != unit["subject"] or selected["lambda2"] != 1/9:
        raise ValueError("Unexpected selected reconstruction or regularization")
    channels = inverse["noise_cov"]["names"]
    info = mne.pick_info(ep.info, [ep.ch_names.index(k) for k in channels])
    scales = np.array([1e-12 if mne.channel_type(info,i)=="mag" else 1e-10 for i in range(len(channels))])
    parcel_map = {parcel:region for region,parcels in definitions.items() for parcel in parcels}
    candidates = mne.read_labels_from_annot(unit["fs_subject"], parc="aparc",
                                           subjects_dir=unit["subjects_dir"], verbose="ERROR")
    labels = [lab for lab in candidates if lab.name.rsplit("-",1)[0] in parcel_map]
    impulses = mne.EvokedArray(np.diag(scales), info, nave=1, verbose="ERROR")

    def apply(evoked):
        stc = mne.minimum_norm.apply_inverse(evoked,inverse,lambda2=selected["lambda2"],
                                             method="MNE",pick_ori="normal",verbose="ERROR")
        return mne.extract_label_time_course(stc, labels, inverse["src"], mode="mean_flip",
                                              allow_empty=False, verbose="ERROR")

    weights = apply(impulses)/scales
    evoked = mne.read_evokeds(directory/"stimulus-ave.fif",condition="target",verbose="ERROR")
    evoked.pick(channels)
    evoked.reorder_channels(channels)
    tested = apply(evoked)
    via_matrix = linalg.blas.dgemm(1.,weights,evoked.data)
    discrepancy = float(np.linalg.norm(tested-via_matrix)/np.linalg.norm(tested))
    if not np.isfinite(discrepancy) or discrepancy>1e-8:
        raise ValueError(f"Cached regional projection differs from direct inverse: {discrepancy}")
    return channels,weights,labels,parcel_map,discrepancy


def source_rows(unit):
    table = retained(Path(unit["meg"]))
    path = Path(unit["events"])
    prefix = f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
    def lookup(run):
        return path/f"{prefix}_run-{run:02d}_events.tsv"
    selected = {}
    timing = {}
    raw = {}
    for key,row in table.items():
        run = int(row["run"])
        if not row["correct"] or (run==5 and unit["subject"]=="CA167"):
            continue
        if row["role"] not in (TARGET, RELEVANT, IRRELEVANT):
            continue
        if row["role"]==TARGET:
            rt = row["rt_s"]*1000
            if not RT_LIMIT[0] <= rt <= RT_LIMIT[1]:
                continue
            if run not in raw:
                raw[run]=raw_timing(lookup(run))
            event=raw[run][int(row["trial_index"])-1]
            onset=float(row["onset_s"])
            if event["code"]!=int(row["stimulus_code"]) or abs(event["onset"]-onset)>.002:
                raise ValueError(f"Event identity/time mismatch: {key}")
            if len(event["offset"])==1:
                offset=(event["offset"][0]-onset)*1000
                if abs(offset-row["duration_s"]*1000)<=50:
                    trial=timing_candidate(rt,row["duration_s"],run,offset,(event["next"]-onset)*1000)
                    if trial is not None:
                        timing[key]=trial
        selected[key]=row
    attach_blocks(selected.values(),lookup)
    return selected,timing


def summarize_features(records, definitions):
    regions={}
    for region in definitions:
        result={}
        for name in ("role","response"):
            effects=[r[name] for r in records if r["region"]==region and r[name] is not None]
            result[name]= {"n_features":len(effects),"value":float(np.mean(effects)) if effects else None}
        regions[region]=result
    return regions


def analyze_source(unit, definitions):
    import mne

    selected=read_json(Path(unit["pointer"]))
    directory=Path(selected["output"])
    ep=mne.read_epochs(Path(unit["meg"])/"stimulus-epo.fif",preload=False,verbose="ERROR")
    if not np.isclose(ep.info["sfreq"],200):
        raise ValueError("Expected 200 Hz finalized epochs")
    selected_keys={row["trial_key"] for row in read_table(directory/"trials.csv")}
    if selected_keys!=set(ep.metadata["trial_key"]):
        raise ValueError("Selected source trial support differs from canonical MEG")
    channels,weights,labels,parcel_map,discrepancy=source_operator(unit,directory,ep,definitions)
    rows,timing=source_rows(unit)
    keys=[key for key in ep.metadata["trial_key"] if key in rows]
    indices=[i for i,key in enumerate(ep.metadata["trial_key"]) if key in rows]
    clock=np.rint(ep.times*1000).astype(int)
    temporal_weights=processed(np.eye(len(clock)),clock,filter_trace=True)[:,LATE].mean(axis=1)
    average=[]
    timing_data=[]
    for start in range(0,len(keys),32):
        chunk_keys=keys[start:start+32]
        data=ep[indices[start:start+32]].get_data(picks=channels,verbose="ERROR")
        sensor_scalar=np.einsum("ict,t->ic",data,temporal_weights)
        average.append(linalg.blas.dgemm(1e9,sensor_scalar,weights,trans_b=True))
        for i,key in enumerate(chunk_keys):
            if key in timing:
                projected=linalg.blas.dgemm(1e9,weights,data[i])
                timing_data.append(processed(projected,clock,filter_trace=True)[:,POST].T)
    role=fit_role([rows[key] for key in keys],np.concatenate(average))
    supported=[timing[key] for key in keys if key in timing]
    response=fit_timing(supported,np.asarray(timing_data))
    features=[]
    for i,label in enumerate(labels):
        region=parcel_map[label.name.rsplit("-",1)[0]]
        features.append(dict(region=region,feature=label.name,
            role=float(role[i]) if role is not None and np.isfinite(role[i]) else None,
            response=float(response[i]) if response is not None and np.isfinite(response[i]) else None))
    return {"features":features,"regions":summarize_features(features,definitions),
            "projection_relative_error":discrepancy,"fit":selected["fit"],
            "role_trials":len(keys),"timing_trials":len(supported)}


def analyze_ieeg(unit,definitions,contacts,*,fit_response=True):
    path=Path(unit["ieeg"])
    table=read_table(path/"trials.csv")
    rows={}
    by_run={}
    for i,r in enumerate(table):
        onset=float(r["onset"])
        by_run.setdefault(r["run"],[]).append((onset,i))
        rows[i]=dict(r, role=r["condition"].lower(), duration_s=float(r["duration"][:-2])/1000,
                     miniblock=f"{r['run']}/{r['miniblock_id']}",order=onset/1000)
    timing={}
    for group in by_run.values():
        group.sort()
        for j,(onset,i) in enumerate(group):
            row=rows[i]
            rt=float(row["rt"])*1000 if row["rt"] else np.nan
            if truth(row["correct"]) and row["role"]==TARGET:
                next_onset=(group[j+1][0]-onset)*1000 if j+1<len(group) else float("inf")
                candidate=timing_candidate(rt,row["duration_s"],row["run"],row["duration_s"]*1000,next_onset)
                if candidate is not None:
                    timing[i]=candidate
    accepted={i for i,r in rows.items() if truth(r["correct"]) and
              (r["role"] in (RELEVANT,IRRELEVANT) or i in timing)}
    wanted=contacts.get(unit["subject"],{})
    with np.load(path/"voltage_200hz.npz",allow_pickle=False) as d:
        names,eligible=d["names"],d["historical_contact_eligible"]
        index={str(name):i for i,name in enumerate(names) if eligible[i]}
        if not set(wanted)<=index.keys():
            raise ValueError("Contact anatomy record contains historically ineligible contact")
        valid,mask=d["event_valid"],d["mask"]
        clock=np.rint(d["time_s"]*1000).astype(int)
        if not np.array_equal(d["trial_indices"],np.arange(len(table))):
            raise ValueError("Unexpected trial axis ordering")
        voltage=d["voltage_uv"]
    features=[]
    for name,region in wanted.items():
        i=index[name]
        indices=[j for j in sorted(accepted) if valid[j] and mask[i,j] and np.isfinite(voltage[i,j]).all()]
        if not indices:
            features.append(dict(region=region,feature=name,role=None,response=None))
            continue
        data=processed(voltage[i,indices],clock,filter_trace=False)
        role=fit_role([rows[j] for j in indices],data[:,LATE].mean(axis=-1,keepdims=True))
        targets=[k for k,j in enumerate(indices) if j in timing]
        response=(fit_timing([timing[indices[k]] for k in targets],data[targets][:,POST,None])
                  if fit_response else None)
        features.append(dict(region=region,feature=name,
            role=float(role[0]) if role is not None and np.isfinite(role[0]) else None,
            response=float(response[0]) if response is not None and np.isfinite(response[0]) else None))
    return {"features":features,"regions":summarize_features(features,definitions)}


def manifest(root):
    name="meg_source_scale_20261206"
    src=output_index(root/"code"/name/"manifest.csv")
    meg=output_index(root/"code/meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    subjects_dir=root/"derivatives/source_after_eeg_20261205/freesurfer"
    units=[]
    for (person,session),row in sorted(src.items()):
        subject=row["fs_subject"]
        pointer=root/"derivatives"/name/"subjects"/subject/"SELECTED_ATTEMPT.json"
        if row["meg_dir"]!=meg[(person,session)]["output_directory"] or not pointer.is_file():
            raise ValueError(f"Noncanonical source or MEG path for {person}/{session}")
        units.append(dict(subject=person,session=session,fs_subject=subject,subjects_dir=str(subjects_dir),
            meg=row["meg_dir"], pointer=str(pointer),
            events=str(root/"data/meeg"/f"sub-{person}"/f"ses-{session}"/"meg")))
    ieeg=root/"derivatives/ieeg_p300_200hz_20261206"
    units.extend(dict(subject=row["subject"],ieeg=str(ieeg/row["subject"]))
                 for row in read_json(ieeg/"COHORT_COMPLETE.json")["subjects"])
    if len(src)!=94 or len(units)!=127:
        raise ValueError("Unexpected MEG source or iEEG cohort")
    return units


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make-manifest",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--task",type=int)
    a=p.parse_args()
    if a.make_manifest:
        print(json.dumps(manifest(a.make_manifest),indent=2))
        return
    definitions=read_json(a.run/"code/regions.json")
    unit=read_json(a.run/"manifest.json")[a.task-1]
    print(f"Analyzing {unit['subject']}",flush=True)
    if "ieeg" in unit:
        contacts=read_json(a.run/"code/cortical_contacts.json")["contacts"]
        result=analyze_ieeg(unit,definitions,contacts)
    else:
        result=analyze_source(unit,definitions)
    doc=dict(unit=unit,result=result,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=a.run/"results"/f"{a.task:03d}_{unit['subject']}.json"
    temp=path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(doc,stream,allow_nan=False)
    os.replace(temp,path)


if __name__=="__main__":
    main()
