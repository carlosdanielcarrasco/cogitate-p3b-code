"""Extend Figure 2's frozen identity model to Target minus Irrelevant."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_role import (BASELINE_MS, GRID_MS, IRRELEVANT, RELEVANT, SITES, TARGET, WINDOW_MS,
                          attach_blocks, processed, role_fit, window)
from audit_support import key_rows, number, read_json, read_table, retained, truth


def matched_target_rows(rows):
    """The existing two-level regression codes the positive role as RELEVANT."""
    return [dict(row,role=RELEVANT if row["role"]==TARGET else IRRELEVANT) for row in rows]


def paired_target_rows(unit):
    eeg_dir,meg_dir=Path(unit["eeg"]),Path(unit["meg"])
    eeg,meg=retained(eeg_dir),retained(meg_dir)
    pairs=key_rows(read_table(eeg_dir/"paired_trial_qc.csv"))
    shared={key for key,row in pairs.items() if truth(row["paired_retained"])}
    if shared!=(eeg.keys() & meg.keys()):
        raise ValueError("Paired trial record differs from the retained intersection")
    rows={}
    for key in sorted(shared):
        row=meg[key]
        if unit["subject"]=="CA167" and int(row["run"])==5:
            continue
        if row["role"] in (TARGET,IRRELEVANT) and row["correct"] and (row["role"]!=TARGET or row["rt_s"]>=.15):
            rows[key]=row
    raw=Path(unit["events"])
    prefix=f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
    attach_blocks(rows.values(),lambda run:raw/f"{prefix}_run-{run:02d}_events.tsv")
    return rows


def role_epochs(directory, rows):
    import mne

    epochs=mne.read_epochs(Path(directory)/"stimulus-epo.fif",preload=False,verbose="ERROR")
    sequence=epochs.metadata["trial_key"].tolist()
    indices=[i for i,key in enumerate(sequence) if key in rows]
    if len(indices)!=len(rows) or not np.isclose(epochs.info["sfreq"],200):
        raise ValueError("Unexpected retained epoch support or sampling rate")
    return epochs[indices],[rows[sequence[i]] for i in indices],np.rint(epochs.times*1000).astype(int)


def analyze_sensors(unit):
    rows=paired_target_rows(unit)
    epochs,trial_rows,clock=role_epochs(unit["eeg"],rows)
    traces=processed(epochs.get_data(picks=SITES).mean(axis=1)*1e6,clock,filter_trace=True)
    coded=matched_target_rows(trial_rows)
    eeg={"main":role_fit(coded,traces),"exact":role_fit(coded,traces,exact=True)}

    epochs,trial_rows,clock=role_epochs(unit["meg"],rows)
    data=epochs.get_data(picks="mag")
    roles=np.array([row["role"] for row in trial_rows])
    parity=np.array([int(row["run"])%2 for row in trial_rows])
    folds=[]
    selected=(GRID_MS>=WINDOW_MS[0]) & (GRID_MS<WINDOW_MS[1])
    for test_parity in (0,1):
        train=parity!=test_parity
        target=train & (roles==TARGET)
        irrelevant=train & (roles==IRRELEVANT)
        if min(target.sum(),irrelevant.sum())<10 or train.all():
            continue
        template=data[target].mean(axis=0)-data[irrelevant].mean(axis=0)
        pattern=processed(template,clock,filter_trace=True)[:,selected].mean(axis=1)
        norm=np.linalg.norm(pattern)
        if not np.isfinite(norm) or norm==0:
            continue
        trace=np.einsum("c,ict->it",pattern/(norm*np.sqrt(len(pattern))),data[~train])
        test=matched_target_rows([row for row,use in zip(trial_rows,~train) if use])
        fitted=role_fit(test,processed(trace*1e15,clock,filter_trace=True))
        if fitted is not None:
            folds.append(fitted|{"test_parity":test_parity,"training_targets":int(target.sum())})
    main=None
    if len(folds)==2:
        main={"effect_uv_or_ft":np.mean([fold["effect_uv_or_ft"] for fold in folds],axis=0).tolist()}
    return {"eeg":eeg,"meg":{"main":main,"folds":folds}}


def analyze_contacts(unit):
    directory=Path(unit["ieeg"])
    table=read_table(directory/"trials.csv")
    rows=[dict(r,role=r["condition"].lower(),duration_s=float(r["duration"][:-2])/1000,
               miniblock=f"{r['run']}/{r['miniblock_id']}",order=float(r["onset"])/1000)
          for r in table]
    correct=np.array([truth(r["correct"]) and (r["role"]==IRRELEVANT or
                       (r["role"]==TARGET and .15<=number(r["rt"])<np.inf)) for r in rows])
    with np.load(directory/"voltage_200hz.npz",allow_pickle=False) as data:
        valid=data["event_valid"] & correct
        mask=data["mask"]
        eligible=np.flatnonzero(data["historical_contact_eligible"])
        names,bins=data["names"],data["bins"]
        clock=np.rint(data["time_s"]*1000).astype(int)
        if not np.array_equal(data["trial_indices"],np.arange(len(rows))):
            raise ValueError("Unexpected iEEG trial ordering")
        voltage=data["voltage_uv"]
    results=[]
    interval=(GRID_MS>=WINDOW_MS[0]) & (GRID_MS<WINDOW_MS[1])
    for contact in eligible:
        accepted=np.flatnonzero(mask[contact] & valid)
        trace=voltage[contact,accepted]
        finite=np.isfinite(trace).all(axis=1)
        if not finite.any():
            continue
        coded=matched_target_rows([rows[i] for i in accepted[finite]])
        samples=processed(trace[finite],clock,filter_trace=False)
        fitted=role_fit(coded,samples[:,interval].mean(axis=-1))
        if fitted is not None:
            results.append({"contact":str(names[contact]),"region":str(bins[contact]),
                            "effect_uV":fitted.pop("effect_uv_or_ft"),**fitted})
    return {"contacts":results,"eligible_contacts":len(eligible)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--task",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    unit=read_json(args.manifest)[args.task-1]
    result=analyze_contacts(unit) if "ieeg" in unit else analyze_sensors(unit)
    record=dict(unit=unit,result=result,window_ms=WINDOW_MS,baseline_ms=BASELINE_MS,
                grid_ms=GRID_MS.tolist(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    filename=args.out/f"{args.task:03d}_{unit['subject']}.json"
    tmp=filename.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,allow_nan=False)+"\n")
    tmp.replace(filename)


if __name__=="__main__":
    main()
