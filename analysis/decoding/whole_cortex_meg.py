"""Whole-cortex MEG temporal generalization across the full ERP epoch."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_role import GRID_MS, processed
from analyze_target_role import role_epochs
from eeg_role_transfer import haufe_pattern, matched_cells
from regional_role_transfer import CORE, canonical_meg_rows, ieeg_sample, sampled_pairs

TIME_BINS = [(lo,lo+50) for lo in range(-500,2000,50)]
PARIETAL = "Parietal"


def fit_temporal_lda(train, weights):
    """Equal-prior LDA independently by time; pool trial pairs with their given weights."""
    weights=weights/weights.sum()
    means=np.einsum("i,ictf->ctf",weights,train)
    centered=train-means
    scale=np.sqrt(np.einsum("i,ictf,ictf->tf",weights/2,centered,centered))
    scale=np.maximum(scale,np.maximum(np.max(scale,axis=1,keepdims=True)*1e-8,1e-18))
    z=centered/scale
    covariance=.5*np.einsum("i,ictf,ictg->tfg",weights/2,z,z)
    covariance+=.5*np.eye(train.shape[-1])
    vectors=np.linalg.solve(covariance,((means[1]-means[0])/scale)[...,None])[...,0]/scale
    bounds=np.einsum("tf,tf->t",vectors,means.mean(axis=0))
    return vectors,bounds


def cross_time(test, model):
    vectors,bounds=model
    decisions=np.einsum("af,ictf->atic",vectors,test,optimize=True)>=bounds[:,None,None,None]
    return ((~decisions[:,:,:,0]).mean(axis=2)+decisions[:,:,:,1].mean(axis=2))/2


def source_features(unit, windows, source_dir=None):
    import mne
    from analyze_regions import source_operator
    rows=canonical_meg_rows(unit)
    ep,ordered,clock=role_epochs(unit["meg"],rows)
    cells=matched_cells(ordered)
    counts=[min(sum(min(map(len,c)) for c in split[name]) for name in CORE) for split in cells]
    if min(counts)<2:
        return None, [], cells, counts, None
    pointer=json.loads(Path(unit["pointer"]).read_text())
    parcels = {label.name.rsplit("-",1)[0] for label in mne.read_labels_from_annot(
        unit["fs_subject"], parc="aparc", subjects_dir=unit["subjects_dir"], verbose="ERROR")}
    parcels -= {"unknown", "corpuscallosum"}
    channels,weights,labels,_,error=source_operator(unit,Path(source_dir or pointer["output"]),ep,
                                                   {"Whole cortex":sorted(parcels)})
    masks=[(GRID_MS>=a)&(GRID_MS<b) for a,b in windows]
    basis=processed(np.eye(len(clock)),clock,filter_trace=True)
    temporal=np.column_stack([basis[:,m].mean(axis=1) for m in masks])
    data=np.concatenate([np.einsum("ict,pc->itp",ep[start:start+32].get_data(picks=channels,verbose="ERROR")@temporal,
                                   weights,optimize=True)*1e12 for start in range(0,len(ep),32)])
    return data, labels, cells, counts, error


def meg_tgm(unit, regions):
    data, labels, cells, counts, error = source_features(unit, TIME_BINS)
    if data is None:
        return {"subject":unit["subject"],"pairs_by_run_split":counts,"matrices":[]}
    rng=np.random.default_rng(1210+int(unit["subject"][-3:]))
    total=np.zeros((2,len(TIME_BINS),len(TIME_BINS)))
    for _ in range(20):
        pairs=[{name:sampled_pairs(split[name],rng,c) for name in CORE}
               for split,c in zip(cells,counts,strict=True)]
        for train,test in ((0,1),(1,0)):
            for k,(train_key,test_key) in enumerate(((CORE[0],CORE[1]),(CORE[1],CORE[0]))):
                train_data=data[pairs[train][train_key]]
                test_data=data[pairs[test][test_key]]
                total[k]+=cross_time(test_data,fit_temporal_lda(train_data,np.ones(len(train_data))))
    return {"subject":unit["subject"],"pairs_by_run_split":counts,"matrices":(total/40).tolist(),
            "parcels":len(labels),"inverse_projection_relative_error":error}


def meg_haufe_pattern(unit, source_dir, window):
    """Average signed activation patterns from the two whole-cortex training contrasts."""
    data, labels, cells, counts, error = source_features(unit, [window], source_dir)
    if data is None:
        raise ValueError(f"No matched MEG transfer trials for {unit['subject']}")
    rng = np.random.default_rng(1210 + int(unit["subject"][-3:]))
    totals = {contrast: np.zeros(len(labels)) for contrast in CORE}
    for _ in range(20):
        pairs = [{name: sampled_pairs(split[name], rng, count) for name in CORE}
                 for split, count in zip(cells, counts, strict=True)]
        for train in pairs:
            for contrast in CORE:
                samples = data[train[contrast]]
                weights, _ = fit_temporal_lda(samples, np.ones(len(samples)))
                totals[contrast] += haufe_pattern(weights[0], samples[:, :, 0, :])
    return {"subject": unit["subject"],
            "parcel_names": [label.name for label in labels],
            "haufe_patterns": {key: (values / 40).tolist() for key, values in totals.items()},
            "inverse_projection_relative_error": error}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","regions","output"):
        p.add_argument(key,type=Path)
    p.add_argument("task",type=int)
    a=p.parse_args()
    result=meg_tgm(json.loads(a.manifest.read_text())[a.task-1],json.loads(a.regions.read_text()))
    a.output.write_text(json.dumps(result))


if __name__=="__main__":
    main()
