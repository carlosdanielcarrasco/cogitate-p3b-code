"""Held-out duration-specific onset and shuffled-RT controls for Figure 3."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import linalg

import analyze_timing as timing
from analyze_native_sensors import POST, project, timing_rows
from analyze_role import GRID_MS, SITES, processed
from audit_support import read_json, read_table, retained, truth

TIME = timing.TIME
SCORE = TIME >= timing.SCORE_START
LATE = (TIME >= 250) & (TIME < 750)
DURATIONS = (.5,1.,1.5)
VARIANTS = ("observed","image","response")
SHUFFLES = 4


def matmul(left,right,transpose=False):
    return linalg.blas.dgemm(1.,left,right,trans_a=transpose)


def kernel_geometry(rows, seed):
    duration = np.asarray([row["duration_s"] for row in rows])
    rt = np.asarray([row["rt_ms"] for row in rows])
    offset = np.asarray([row["offset_ms"] for row in rows])
    runs = np.asarray([int(row["run"]) for row in rows])
    support = TIME < np.asarray([row["next_onset_ms"] for row in rows])[:,None]
    # Each duration gets its own onset kernel. The measured-offset term stays shared.
    base = timing.raised_cosines(TIME,*timing.BASIS[0])
    image = np.concatenate([base[None,:,:] * (duration==value)[:,None,None]
                            for value in np.unique(duration)] +
                           [timing.raised_cosines(TIME-offset[:,None],*timing.BASIS[1])],axis=-1)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero((runs==run)&(duration==value))
              for run in np.unique(runs) for value in np.unique(duration)]
    shuffled = []
    for _ in range(SHUFFLES):
        permuted = rt.copy()
        for idx in strata:
            permuted[idx] = rng.permutation(rt[idx])
        shuffled.append(permuted)
    return image, [rt,*shuffled], duration, support, runs%2


def predict_fold(geometry, traces, p):
    image,rts,_,support,parity = geometry
    train = support & (parity[:,None]!=p)
    test = support & (parity[:,None]==p) & SCORE
    x,z = image[train],image[test]
    y = traces[train]
    test_y = traces[test]
    gram = matmul(x,x,True)
    gram.flat[::len(gram)+1] += timing.PENALTY
    factor = linalg.cho_factor(gram,check_finite=False)
    fit = linalg.cho_solve(factor,matmul(x,y,True),check_finite=False)
    image_prediction = matmul(z,fit)
    losses = [np.square(test_y-image_prediction).sum(axis=0)]
    actual = None
    for i, rts_model in enumerate(rts):
        basis = timing.raised_cosines(TIME-rts_model[:,None],*timing.BASIS[2])
        response_train,response_test = basis[train],basis[test]
        # Eliminate the image block of the regularized normal equations.
        cross = matmul(x,response_train,True)
        eliminated = linalg.cho_solve(factor,cross,check_finite=False)
        response_gram = matmul(response_train,response_train,True) - matmul(cross,eliminated,True)
        response_gram.flat[::len(response_gram)+1] += timing.PENALTY
        response_rhs = matmul(response_train,y,True) - matmul(cross,fit,True)
        coefficients = linalg.solve(response_gram,response_rhs,assume_a="pos",check_finite=False)
        predicted = image_prediction + matmul(response_test-matmul(z,eliminated),coefficients)
        losses.append(np.square(test_y-predicted).sum(axis=0))
        if i==0:
            actual = predicted
    return np.stack(losses),test,(test_y,image_prediction,actual)


def extract_components(geometry, rows, traces, fold):
    """Evaluate the three terms from the joint fit on the full display grid."""
    image, rts, duration, support, parity = geometry
    rt = rts[0]
    response = timing.raised_cosines(TIME-rt[:,None], *timing.BASIS[2])
    train = support & (parity[:,None] != fold)
    design = np.concatenate((image[train], response[train]), axis=1)
    y = traces[:,POST][train]
    gram = matmul(design,design,True)
    gram.flat[::len(gram)+1] += timing.PENALTY
    coef = linalg.solve(gram,matmul(design,y,True),assume_a="pos",check_finite=False)

    time = GRID_MS
    next_onset = np.asarray([row["next_onset_ms"] for row in rows])
    test = (time < next_onset[:,None]) & (parity[:,None] == fold)
    trial_index, time_index = np.nonzero(test)
    clock = time[time_index]
    onset_basis = timing.raised_cosines(clock, *timing.BASIS[0])
    offset_ms = np.asarray([row["offset_ms"] for row in rows])
    onset_width = onset_basis.shape[1]
    stop_onset = onset_width * len(np.unique(duration))
    onset = np.zeros_like(traces[test])
    for i,value in enumerate(np.unique(duration)):
        selected = duration[trial_index] == value
        onset[selected] = matmul(onset_basis[selected],coef[i*onset_width:(i+1)*onset_width])
    offset = matmul(timing.raised_cosines(clock-offset_ms[trial_index],*timing.BASIS[1]),
                    coef[stop_onset:image.shape[-1]])
    press = matmul(timing.raised_cosines(clock-rt[trial_index],*timing.BASIS[2]),
                   coef[image.shape[-1]:])

    # Record the scored error so the display can be checked against the previous run.
    scored = (clock >= timing.SCORE_START) & (clock < 1800)
    observed = traces[test]
    sse = np.square(observed[scored]-(onset+offset+press)[scored]).sum(axis=0)
    return sse,test,(observed,onset,offset,press)


def new_sums(channels, full=False):
    shape = (len(DURATIONS),len(GRID_MS) if full else len(TIME))
    return np.zeros((4 if full else len(VARIANTS),*shape,channels)),np.zeros(shape,dtype=int)


def sum_waveforms(total, counts, geometry, test, vectors, signs):
    durations = geometry[2]
    for i,duration in enumerate(DURATIONS):
        selected = test & (durations==duration)[:,None]
        index = np.nonzero(selected)[1]
        counts[i] += selected.sum(axis=0)
        take = selected[test]
        for j, values in enumerate(vectors):
            sums = np.zeros((total.shape[2],len(signs)))
            np.add.at(sums,index,values[take])
            total[j,i] += sums*signs


def wave_means(total, counts):
    return np.divide(total,counts[None,:,:,None],out=np.full_like(total,np.nan),
                     where=counts[None,:,:,None]>0)


def pack(means, full=False):
    names = ("observed","onset","offset","response") if full else VARIANTS
    return {str(duration):{name:np.where(np.isfinite(values),values,None).tolist()
                            for name,values in zip(names,means[:,i])}
            for i,duration in enumerate(DURATIONS)}


def gains(errors):
    return (100*(1-errors[1:]/errors[0])).T


def sensor(unit, prior, seed, full=False):
    kind = unit["modality"]
    directory = Path(unit["path"])
    table = {key:row for key,row in retained(directory).items()
             if unit["subject"]!="CA167" or int(row["run"])!=5}
    target,irrelevant,qc = timing_rows(unit,table)
    keys = list(target)
    rows = [target[key] for key in keys]
    if prior["targets"]!=len(rows) or prior["qc"]!=qc or not timing.sufficient_runs(rows):
        raise ValueError("Timing-control trials differ from the native primary analysis")
    geometry = kernel_geometry(rows,seed)
    if kind=="eeg":
        epochs,clock = timing.epoch_data(directory,keys,SITES)
        traces = processed(epochs.mean(axis=1)*1e6,clock,filter_trace=True)[...,None]
    else:
        fields,clock = timing.epoch_data(directory,keys,"mag")
    total,counts = new_sums(1,full)
    errors = np.zeros((1 if full else SHUFFLES+2,1))
    for p in (0,1):
        if kind=="meg":
            peers = [key for key,fold in sorted(irrelevant.items()) if fold!=p]
            references,_ = timing.epoch_data(directory,peers,"mag")
            template = (fields[geometry[4]!=p].mean(axis=0)-references.mean(axis=0))*1e15
            del references
            traces = project(fields,template,clock)[...,None]
        if full:
            loss,test,outputs = extract_components(geometry,rows,traces,p)
        else:
            loss,test,outputs = predict_fold(geometry,traces[:,POST],p)
        errors += loss
        sum_waveforms(total,counts,geometry,test,outputs,np.ones(1))
    return {"score_sse" if full else "gains":float(errors[0,0]) if full else gains(errors)[0].tolist(),
            "waveforms":pack(wave_means(total,counts)[...,0],full),
            "targets":len(rows)}


def ic(unit, prior, seed, full=False):
    # Import only for iEEG; the sensor job has no dependency on this exporter.
    from extract_crossmodal_traces import ieeg_candidates

    directory = Path(unit["ieeg"])
    candidates = ieeg_candidates(read_table(directory/"trials.csv"))
    expected = {site["contact"]:site for site in prior["contacts"]}
    with np.load(directory/"voltage_200hz.npz",allow_pickle=False) as data:
        mask,valid = data["mask"],data["event_valid"]
        names = data["names"]
        clock = np.rint(data["time_s"]*1000).astype(int)
        voltage = data["voltage_uv"]
        if not np.array_equal(data["trial_indices"],np.arange(len(valid))):
            raise ValueError("Unexpected iEEG trial order")
    groups = defaultdict(list)
    for c,name in enumerate(names):
        if str(name) in expected:
            indices = tuple(i for i in candidates
                            if mask[c,i] and valid[i] and np.isfinite(voltage[c,i]).all())
            if len(indices)!=expected[str(name)]["targets"]:
                raise ValueError("iEEG timing-control trials differ from the primary analysis")
            groups[indices].append(c)
    if sum(map(len,groups.values()))!=len(expected):
        raise ValueError("iEEG timing-control contacts differ from the primary analysis")
    effects = []
    averaged = []
    for indices,contacts in groups.items():
        rows = [candidates[i] for i in indices]
        geometry = kernel_geometry(rows,seed)
        voltage_group = processed(voltage[np.ix_(contacts,np.asarray(indices))],clock,filter_trace=False)
        traces = voltage_group.transpose(1,2,0)
        total,counts = new_sums(len(contacts),full)
        errors = np.zeros((1 if full else SHUFFLES+2,len(contacts)))
        for p in (0,1):
            if full:
                losses,test,outputs = extract_components(geometry,rows,traces,p)
            else:
                losses,test,outputs = predict_fold(geometry,traces[:,POST],p)
            errors += losses
            train = geometry[3] & (geometry[4][:,None]!=p) & LATE
            signs = np.where(traces[:,POST][train].mean(axis=0)<0,-1,1)
            sum_waveforms(total,counts,geometry,test,outputs,signs)
        effects.extend(errors[0].tolist() if full else gains(errors).tolist())
        averaged.append(wave_means(total,counts))
    curves = np.concatenate(averaged,axis=-1)
    found = np.isfinite(curves).sum(axis=-1)
    average = np.divide(np.nansum(curves,axis=-1),found,out=np.full(found.shape,np.nan),where=found>0)
    return {"score_sse" if full else "gains":np.mean(effects,axis=0).tolist(),
            "waveforms":pack(average,full),
            "contacts":len(effects)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ieeg",action="store_true")
    p.add_argument("--components",action="store_true",help="Export full-epoch joint-fit terms")
    p.add_argument("--task",type=int,required=True)
    p.add_argument("--tasks",type=int,required=True)
    a = p.parse_args()
    units = list(enumerate(read_json(a.original/"manifest.json"),1))
    if a.ieeg:
        units = [(i,u) for i,u in units if "ieeg" in u]
    a.out.mkdir(parents=True,exist_ok=True)
    for i,unit in units[a.task-1::a.tasks]:
        subject = unit["subject"]
        mode = "ieeg" if a.ieeg else unit["modality"]
        prior_name = f"{i:03d}_{subject}.json" if a.ieeg else f"{i:03d}_{mode}_{subject}.json"
        original = read_json(a.original/"results"/prior_name)
        if unit!=original["unit"]:
            raise ValueError("Timing-control manifest mismatch")
        prior = original["result"] if a.ieeg else original["timing"]
        if not a.ieeg and prior["fit"] is None:
            continue
        path = a.out/f"{mode}_{subject}.json"
        if path.exists():
            continue
        seed = int(hashlib.sha256(subject.encode()).hexdigest()[:8],16)
        analysis = ic if a.ieeg else sensor
        result = analysis(unit,prior,seed,a.components)
        data = dict(unit=unit,modality=mode,results=result,time_ms=(GRID_MS if a.components else TIME).tolist(),
                    permutations=SHUFFLES,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("x") as f:
            json.dump(data,f,allow_nan=False)
        os.replace(tmp,path)
        print(path.name,result.get("gains",result.get("score_sse")),flush=True)


if __name__=="__main__":
    main()
