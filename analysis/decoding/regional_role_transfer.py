"""Fixed-window regional cross-decoding for MEG sources and intracranial EEG."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, TARGET, processed
from analyze_target_role import role_epochs
from audit_support import number, retained, truth
from eeg_role_transfer import matched_cells

CORE = ("target_irrelevant", "relevant_irrelevant")
DIRECTIONS = ("target_to_relevant", "relevant_to_target")
WINDOWS = {"meg": (306, 722), "ieeg": (440, 867)}
BASELINE = (-300, 0)
DRAWS = 20


def fit_classifier(values, sample_weights):
    """Fit shrinkage LDA with equal class priors and training-only feature scaling."""
    weights = sample_weights / np.sum(sample_weights)
    centers = np.einsum("i,icf->cf", weights, values)
    residual = values - centers
    scale = np.sqrt(np.einsum("i,icf,icf->f", weights / 2, residual, residual))
    scale = np.maximum(scale, max(np.median(scale), np.max(scale) * 1e-8, 1e-12) * 1e-6)
    normalized = residual / scale
    cov = np.einsum("i,icf,icg->fg", weights / 2, normalized, normalized)
    cov *= .5
    cov.flat[::len(cov)+1] += .5
    direction = solve(cov, (centers[1] - centers[0]) / scale, assume_a="pos") / scale
    return direction, float(centers.mean(axis=0) @ direction)


def balanced_accuracy(data, model):
    direction, threshold = model
    decision = data @ direction >= threshold
    return float(((~decision[:, 0]).mean() + decision[:, 1].mean()) / 2)


def sampled_pairs(cells, rng, cap=None):
    pairs = np.concatenate([np.stack([rng.choice(indices, size=min(map(len, cell)), replace=False)
                                     for indices in cell], axis=1) for cell in cells])
    rng.shuffle(pairs, axis=0)
    return pairs[:cap]


def canonical_meg_rows(unit):
    return {key: row for key, row in retained(Path(unit["meg"])).items()
            if row["correct"] and row["role"] in (TARGET, RELEVANT, IRRELEVANT)
            and (row["role"] != TARGET or row["rt_s"] >= .15)
            and (unit["subject"] != "CA167" or int(row["run"]) != 5)}


def meg(unit, definitions, source_dir=None):
    from analyze_regions import source_operator

    rows = canonical_meg_rows(unit)
    epochs, ordered, clock = role_epochs(unit["meg"], rows)
    cells = matched_cells(ordered)
    counts = [{name: sum(min(map(len, cell)) for cell in split[name]) for name in CORE} for split in cells]
    if min(value for split in counts for value in split.values()) < 2:
        return {"subject": unit["subject"], "pairs_by_parity": counts, "regions": {}}
    selected = json.loads(Path(unit["pointer"]).read_text())
    directory = Path(source_dir or selected["output"])
    channels, weights, labels, parcel_regions, error = source_operator(unit, directory, epochs, definitions)
    windows = (BASELINE, WINDOWS["meg"])
    base = processed(np.eye(len(clock)), clock, filter_trace=True)
    temporal = np.column_stack([base[:, (GRID_MS >= lo) & (GRID_MS < hi)].mean(axis=1) for lo,hi in windows])
    chunks = []
    for start in range(0, len(epochs), 32):
        raw = epochs[start:start+32].get_data(picks=channels, verbose="ERROR")
        sensor_window = raw @ temporal
        chunks.append(np.einsum("ict,pc->itp",sensor_window,weights,optimize=True)*1e12)
    data = np.concatenate(chunks)
    areas = np.array([parcel_regions[label.name.rsplit("-",1)[0]] for label in labels])
    hemis = np.array([label.hemi for label in labels])
    rng = np.random.default_rng(1210 + int(unit["subject"][-3:]))
    same_draws = [[{name: sampled_pairs(split[name],rng,min(count.values())) for name in CORE}
                   for split,count in zip(cells,counts,strict=True)] for _ in range(DRAWS)]
    regions = {}
    for area in definitions:
        left, right = (np.flatnonzero((areas==area)&(hemis==hemi)) for hemi in ("lh","rh"))
        if min(len(left),len(right)) < 2:
            raise ValueError(f"{area} has fewer than two parcels in a hemisphere")
        accuracies = []
        for draws in same_draws:
            picks = np.r_[rng.choice(left,2,replace=False),rng.choice(right,2,replace=False)]
            scores = []
            for train,test in ((0,1),(1,0)):
                pairorder = ((CORE[0], CORE[1]),(CORE[1], CORE[0]))
                scores.append([[balanced_accuracy(data[draws[test][test_pair],window][:,:,picks],
                                                  fit_classifier(data[draws[train][train_pair],window][:,:,picks],
                                                                 np.ones(len(draws[train][train_pair]))))
                                for train_pair,test_pair in pairorder] for window in (0,1)])
            accuracies.append(np.mean(scores,axis=0))
        regions[area]=np.mean(accuracies,axis=0).tolist()
    return {"subject":unit["subject"],"pairs_by_parity":counts,"regions":regions,
            "inverse_projection_relative_error":error}


def ieeg_sample(path, contacts, *, time_bins=None):
    """Build per-region paired features with contact polarity fixed from the other run split."""
    with (path/"trials.csv").open(newline="") as stream:
        table=list(csv.DictReader(stream))
    rows=[dict(row, role=row["condition"].lower(), duration_s=float(row["duration"][:-2])/1000)
          for row in table]
    eligible=[i for i,row in enumerate(rows) if truth(row["correct"]) and row["role"] in (TARGET, RELEVANT, IRRELEVANT)
              and (row["role"] != TARGET or number(row["rt"]) >= .15)]
    cells=matched_cells([rows[i] for i in eligible])
    parity = np.array([int(row["run"])%2 for row in rows])
    roles=np.array([row["role"] for row in rows])
    row_ok=np.zeros(len(rows),dtype=bool)
    row_ok[eligible]=True
    rng=np.random.default_rng(1220+int(path.name[-3:]))
    with np.load(path/"voltage_200hz.npz",allow_pickle=False) as d:
        names=d["names"]
        channels=[i for i,name in enumerate(names) if name in contacts and d["historical_contact_eligible"][i]]
        assert np.array_equal(d["trial_indices"], np.arange(len(rows)))
        clock=np.rint(d["time_s"]*1000).astype(int)
        voltage=d["voltage_uv"][channels]
        valid=d["mask"][channels] & d["event_valid"] & row_ok & np.isfinite(voltage).all(axis=-1)
    edges=(np.linspace(-400,0,9),np.linspace(*WINDOWS["ieeg"],9))
    masks=[[(GRID_MS>=lo)&(GRID_MS<hi) for lo,hi in zip(seq[:-1],seq[1:])] for seq in edges]
    feats=np.zeros((len(channels),len(rows),2,8))
    noise=np.zeros((len(channels),len(rows)))
    traces_by_bin=None if time_bins is None else np.zeros((len(channels),len(rows),len(time_bins)))
    for i,traces in enumerate(voltage):
        x=processed(np.where(valid[i,:,None],traces,0.),clock,filter_trace=False)
        feats[i]=np.stack([np.stack([x[:,mask].mean(axis=1) for mask in group],axis=1)
                           for group in masks],axis=1)
        noise[i]=np.sqrt(np.mean(x[:,GRID_MS<0]**2,axis=1))
        if traces_by_bin is not None:
            traces_by_bin[i]=np.stack([x[:,(GRID_MS>=a)&(GRID_MS<b)].mean(axis=1)
                                       for a,b in time_bins],axis=1)
    samples={}
    for test in (0,1):
        other=(parity!=test)
        target=valid & other & (roles==TARGET)
        irrelevant=valid & other & (roles==IRRELEVANT)
        enough=(target.sum(axis=1)>=6)&(irrelevant.sum(axis=1)>=6)
        tscore=feats[:,:,1].mean(axis=2)
        mean_target=(tscore*target).sum(axis=1)/np.maximum(target.sum(axis=1),1)
        mean_irrelevant=(tscore*irrelevant).sum(axis=1)/np.maximum(irrelevant.sum(axis=1),1)
        sign=np.sign(mean_target-mean_irrelevant)
        scale=np.array([np.median(values[mask&other]) if np.any(mask&other) else 0.
                        for values,mask in zip(noise,valid,strict=True)])
        eligible_calibration=enough & (sign!=0) & (scale>0)
        factors=np.divide(sign,np.maximum(scale,1e-12))
        fields=(factors[:,None,None,None]*feats if traces_by_bin is None else
                factors[:,None,None]*traces_by_bin)
        for name in CORE:
            if not cells[test][name]:
                continue
            for area in sorted(set(contacts.values())):
                region_mask=eligible_calibration & np.array([contacts[str(names[i])]==area for i in channels])
                if not np.any(region_mask):
                    continue
                # Match among trials that share valid contacts in this region.
                groups=[]
                for negative,positive in cells[test][name]:
                    a=np.asarray(negative); b=np.asarray(positive)
                    rng.shuffle(a); rng.shuffle(b)
                    used=set()
                    for x in a:
                        ir=eligible[x]
                        match=next((int(y) for y in b if y not in used and
                                    np.any(valid[:,ir]&valid[:,eligible[y]]&region_mask)),None)
                        if match is None: continue
                        used.add(match)
                        matched=(ir,eligible[match])
                        common=valid[:,matched[0]]&valid[:,matched[1]]&region_mask
                        groups.append(fields[common][:,matched].mean(axis=0).tolist())
                if groups:
                    samples.setdefault(area,{}).setdefault(name,{})[str(test)]=groups
    return {"subject":path.name,"regions":samples}


def pooled_ieeg(inputs):
    """Train one decoder per region on other patients; score each held-out patient once."""
    records=[json.loads(p.read_text()) for p in sorted(inputs.glob("*.json"))]
    results={}
    for area in sorted({area for r in records for area in r["regions"]}):
        participant_data={}
        for r in records:
            region=r["regions"].get(area,{})
            if not all(name in region for name in CORE):
                continue
            data={name:np.concatenate([np.array(pairs) for pairs in region[name].values()])
                  for name in CORE}
            if min(map(len,data.values()))>=2:
                participant_data[r["subject"]]=data
        scores=[]
        for subject,test in participant_data.items():
            train=[data for participant,data in participant_data.items() if participant!=subject]
            if len(train)<2:
                continue
            row={"subject":subject,"scores":[],"matched_pairs":{name:len(v) for name,v in test.items()}}
            for w in (0,1):
                directions=[]
                for a,b in ((CORE[0],CORE[1]),(CORE[1],CORE[0])):
                    groups=[r[a][:,:,w] for r in train]
                    weight=np.concatenate([np.full(len(group),1/len(group)) for group in groups])
                    directions.append(balanced_accuracy(test[b][:,:,w],fit_classifier(np.concatenate(groups),weight)))
                row["scores"].append(directions)
            scores.append(row)
        results[area]=scores
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    m=sub.add_parser("meg")
    m.add_argument("manifest",type=Path); m.add_argument("regions",type=Path)
    m.add_argument("task",type=int); m.add_argument("output",type=Path)
    m.add_argument("--source-dir",type=Path)
    i=sub.add_parser("ieeg")
    i.add_argument("root",type=Path); i.add_argument("contacts",type=Path)
    i.add_argument("task",type=int); i.add_argument("output",type=Path)
    i.add_argument("--subject")
    p=sub.add_parser("pool-ieeg")
    p.add_argument("inputs",type=Path); p.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.mode=="meg":
        units=json.loads(args.manifest.read_text())
        result=meg(units[args.task-1],json.loads(args.regions.read_text()),args.source_dir)
    elif args.mode=="ieeg":
        roster=json.loads((args.root/"COHORT_COMPLETE.json").read_text())["subjects"]
        subject=args.subject or roster[args.task-1]["subject"]
        contacts=json.loads(args.contacts.read_text())["contacts"][subject]
        result=ieeg_sample(args.root/subject,contacts)
    else:
        result=pooled_ieeg(args.inputs)
    args.output.write_text(json.dumps(result))


if __name__=="__main__":
    main()
