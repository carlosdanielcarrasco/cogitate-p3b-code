"""Extend Figure 3's observed EEG curves without modifying fitted models or scoring."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from analyze_role import GRID_MS, SITES, processed
from analyze_timing import SCORE_START, TIME, epoch_data, meeg_rows
from audit_support import read_json


def extract(unit, prior):
    timing, _, qc = meeg_rows(unit)
    keys = sorted(timing)
    if len(keys)!=prior["targets"] or qc!=prior["qc"]:
        raise ValueError("Timing trial counts or QC differ from the frozen analysis")
    rows = [timing[key] for key in keys]
    eeg, clock = epoch_data(Path(unit["eeg"]), keys, SITES)
    traces = processed(eeg.mean(axis=1)*1e6, clock, filter_trace=True)
    support = GRID_MS[None,:] < np.array([r["next_onset_ms"] for r in rows])[:,None]
    observed = {}
    for duration in sorted({r["duration_s"] for r in rows}):
        label=str(duration)
        current=support & np.array([r["duration_s"]==duration for r in rows])[:,None]
        count=current.sum(axis=0)
        sums=np.where(current,traces,0.).sum(axis=0)
        # Verify aggregate waveforms on the original scored interval, across both folds.
        common=(GRID_MS>=SCORE_START)&(GRID_MS<TIME[-1]+10)
        score=TIME>=SCORE_START
        saved=[fold[label] for fold in prior["eeg"]["traces"] if label in fold]
        expected_n=np.sum([row["counts"] for row in saved],axis=0)[score]
        expected_y=np.sum([row["observed"] for row in saved],axis=0)[score]
        if not np.array_equal(count[common],expected_n) or not np.allclose(sums[common],expected_y,atol=1e-8,rtol=0):
            raise ValueError("Extended observed waveforms differ on the frozen scored samples")
        observed[label]=dict(counts=count.tolist(),observed=sums.tolist())
    return dict(subject=unit["subject"],time_ms=GRID_MS.tolist(),durations=observed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--task",type=int,required=True)
    a=p.parse_args()
    units=read_json(a.original/"manifest.json")
    for i in range(a.task-1,95,12):
        unit=units[i]
        original=read_json(a.original/"results"/f"{i+1:03d}_{unit['subject']}.json")["result"]
        if original["eeg"] is None:
            continue
        payload=extract(unit,original)
        path=a.run/"results"/f"{i+1:03d}_{unit['subject']}.json"
        temp=path.with_suffix(f".{os.getpid()}.tmp")
        with temp.open("x") as stream:
            json.dump(payload,stream,allow_nan=False)
        os.replace(temp,path)
        print(unit["subject"],flush=True)


if __name__=="__main__":
    main()
