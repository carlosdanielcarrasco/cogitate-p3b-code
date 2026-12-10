"""Recover model-adjusted EEG parent curves on the existing Figure 2 identity support."""
import argparse
import json
import os
from pathlib import Path

import mne
import numpy as np

from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, SITES, attach_blocks, processed, role_weights
from audit_support import read_json, read_table, retained, truth


def extract(unit, original):
    directory=Path(unit["eeg"])
    rows=retained(directory)
    paired={r["trial_key"] for r in read_table(directory/"paired_trial_qc.csv")
            if truth(r["paired_retained"])}
    trials={key:row for key,row in rows.items() if key in paired and row["correct"]
            and row["role"] in (RELEVANT,IRRELEVANT)
            and not (unit["subject"]=="CA167" and int(row["run"])==5)}
    prefix=f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
    attach_blocks(trials.values(),lambda run: Path(unit["events"])/f"{prefix}_run-{run:02d}_events.tsv")
    ep=mne.read_epochs(directory/"stimulus-epo.fif",preload=False,verbose="ERROR")
    chosen=[i for i,key in enumerate(ep.metadata.trial_key) if key in trials]
    selected=[trials[ep.metadata.trial_key.iloc[i]] for i in chosen]
    # NumPy's 5-ms saved EEG grid is exactly the frozen Figure 2 input.
    data=ep[chosen].get_data(picks=SITES,verbose="ERROR").mean(axis=1)*1e6
    waves=processed(data,np.rint(ep.times*1000).astype(int),filter_trace=True)
    weights,counts=role_weights(selected)
    difference=np.einsum("i,ij->j",weights,waves)
    if not np.allclose(difference,original["effect_uv_or_ft"],atol=1e-9,rtol=0):
        raise ValueError(f"Frozen EEG contrast mismatch for {unit['subject']}")
    overlaps=[]
    for condition in (RELEVANT,IRRELEVANT):
        overlaps.append({(r["category"],r["identity"]) for r in selected if r["role"]==condition})
    shared=overlaps[0]&overlaps[1]
    eligible=np.array([(r["category"],r["identity"]) in shared for r in selected])
    assigned=np.array([r["role"]==RELEVANT for r in selected])
    if eligible.sum()!=counts["test_trials"]:
        raise ValueError("Shared identity sample differs from the frozen model")
    proportion=assigned[eligible].mean()
    pooled=waves[eligible].mean(axis=0)
    irrelevant=pooled-proportion*difference
    relevant=pooled+(1-proportion)*difference
    return dict(time_ms=GRID_MS.tolist(),relevant_uV=relevant.tolist(),irrelevant_uV=irrelevant.tolist(),
                difference_uV=difference.tolist(),subject=unit["subject"],shared_trials=int(eligible.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--task",type=int,required=True)
    a=p.parse_args()
    units=read_json(a.original/"manifest.json")
    for i in range(a.task-1,95,12):
        unit=units[i]
        partial=a.out/f"{i+1:03d}_{unit['subject']}.json.partial"
        prior=read_json(a.original/"results"/f"{i+1:03d}_{unit['subject']}.json")
        result=extract(unit,prior["result"]["eeg"]["main"])
        with partial.open("x") as stream:
            json.dump(result,stream,allow_nan=False)
        os.replace(partial,partial.with_suffix(""))
        print(unit["subject"],flush=True)


if __name__=="__main__":
    main()
