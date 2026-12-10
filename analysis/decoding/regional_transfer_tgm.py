"""Parietal temporal generalization across the −500 to 2,000 ms ERP epoch."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_role import GRID_MS, processed
from analyze_target_role import role_epochs
from eeg_role_transfer import matched_cells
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


def meg_tgm(unit,regions):
    from analyze_regions import source_operator
    rows=canonical_meg_rows(unit)
    ep,ordered,clock=role_epochs(unit["meg"],rows)
    cells=matched_cells(ordered)
    counts=[min(sum(min(map(len,c)) for c in split[name]) for name in CORE) for split in cells]
    if min(counts)<2:
        return {"subject":unit["subject"],"pairs_by_run_split":counts,"matrices":[]}
    pointer=json.loads(Path(unit["pointer"]).read_text())
    channels,weights,labels,_,error=source_operator(unit,Path(pointer["output"]),ep,{PARIETAL:regions[PARIETAL]})
    masks=[(GRID_MS>=a)&(GRID_MS<b) for a,b in TIME_BINS]
    basis=processed(np.eye(len(clock)),clock,filter_trace=True)
    temporal=np.column_stack([basis[:,m].mean(axis=1) for m in masks])
    data=np.concatenate([np.einsum("ict,pc->itp",ep[start:start+32].get_data(picks=channels,verbose="ERROR")@temporal,
                                   weights,optimize=True)*1e12 for start in range(0,len(ep),32)])
    left=np.flatnonzero([lab.hemi=="lh" for lab in labels])
    right=np.flatnonzero([lab.hemi=="rh" for lab in labels])
    rng=np.random.default_rng(1210+int(unit["subject"][-3:]))
    total=np.zeros((2,len(TIME_BINS),len(TIME_BINS)))
    for _ in range(20):
        pairs=[{name:sampled_pairs(split[name],rng,c) for name in CORE}
               for split,c in zip(cells,counts,strict=True)]
        picks=np.r_[rng.choice(left,2,replace=False),rng.choice(right,2,replace=False)]
        for train,test in ((0,1),(1,0)):
            for k,(train_key,test_key) in enumerate(((CORE[0],CORE[1]),(CORE[1],CORE[0]))):
                train_data=data[pairs[train][train_key]][...,picks]
                test_data=data[pairs[test][test_key]][...,picks]
                total[k]+=cross_time(test_data,fit_temporal_lda(train_data,np.ones(len(train_data))))
    return {"subject":unit["subject"],"pairs_by_run_split":counts,"matrices":(total/40).tolist(),
            "inverse_projection_relative_error":error}


def ieeg_pool(entries,area):
    results={}
    for entry in entries:
        contrasts=entry["regions"].get(area,{})
        if all(name in contrasts for name in CORE):
            patient={name:np.concatenate([np.asarray(pairs)[...,None] for pairs in contrasts[name].values()])
                     for name in CORE}
            if min(map(len,patient.values()))>=2:
                results[entry["subject"]]=patient
    out=[]
    for subject,test in results.items():
        training=[x for person,x in results.items() if person!=subject]
        if len(training)<2:
            continue
        matrices=[]
        for train_key,test_key in ((CORE[0],CORE[1]),(CORE[1],CORE[0])):
            groups=[x[train_key] for x in training]
            weight=np.concatenate([np.full(len(x),1/len(x)) for x in groups])
            matrices.append(cross_time(test[test_key],fit_temporal_lda(np.concatenate(groups),weight)).tolist())
        out.append({"subject":subject,"matrices":matrices})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    m=sub.add_parser("meg")
    for name in ("manifest","regions","output"): m.add_argument(name,type=Path)
    m.add_argument("task",type=int)
    q=sub.add_parser("ieeg")
    for name in ("root","contacts","output"): q.add_argument(name,type=Path)
    q.add_argument("task",type=int)
    q.add_argument("--all-regions",action="store_true")
    r=sub.add_parser("pool-ieeg")
    for name in ("inputs","output"): r.add_argument(name,type=Path)
    r.add_argument("--all-regions",action="store_true")
    a=p.parse_args()
    if a.mode=="meg":
        result=meg_tgm(json.loads(a.manifest.read_text())[a.task-1],json.loads(a.regions.read_text()))
    elif a.mode=="ieeg":
        roster=json.loads((a.root/"COHORT_COMPLETE.json").read_text())["subjects"]
        subject=roster[a.task-1]["subject"]
        contacts=json.loads(a.contacts.read_text())["contacts"][subject]
        selected=contacts if a.all_regions else {c:region for c,region in contacts.items() if region==PARIETAL}
        result=ieeg_sample(a.root/subject,selected,time_bins=TIME_BINS)
    else:
        entries=[json.loads(f.read_text()) for f in sorted(a.inputs.glob("*.json"))]
        if len(entries)!=33:
            raise ValueError(f"Expected 33 iEEG patients, read {len(entries)}")
        areas=sorted({area for r in entries for area in r["regions"]}) if a.all_regions else [PARIETAL]
        pooled={area:ieeg_pool(entries,area) for area in areas}
        result={"window_bins_ms":TIME_BINS,"patients":pooled[PARIETAL],"regions":pooled}
    a.output.write_text(json.dumps(result))


if __name__=="__main__":
    main()
