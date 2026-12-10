"""Evaluate the frozen held-out EEG timing model over the full display epoch."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg

import analyze_timing as frozen
from analyze_role import GRID_MS, SITES, processed
from audit_support import read_json

COMPONENTS = ("image", "response")
POST = np.isin(GRID_MS, frozen.TIME)
SCORED = POST & (GRID_MS >= frozen.SCORE_START)


def evaluate_components(rows, voltage, verify=None, *, split_image=False):
    """Return duration-specific sums and counts, using only held-out trials per fit."""
    design, support, parity, _, boundaries = frozen.timing_design(rows)
    y = voltage[:, POST]
    clock = GRID_MS[None, :]
    offset = np.asarray([row["offset_ms"] for row in rows])[:, None]
    rt = np.asarray([row["rt_ms"] for row in rows])[:, None]
    next_onset = np.asarray([row["next_onset_ms"] for row in rows])[:, None]
    durations = np.asarray([row["duration_s"] for row in rows])
    full_bases = [frozen.raised_cosines(relative, *limits)
                  for relative, limits in zip((clock, clock-offset, clock-rt), frozen.BASIS)]
    split = np.r_[0, boundaries]
    components = COMPONENTS + ("onset","offset") if split_image else COMPONENTS
    result = {str(duration): {"counts": np.zeros(len(GRID_MS), dtype=int),
                              **{name: np.zeros(len(GRID_MS)) for name in components}}
              for duration in sorted(set(durations))}
    errors = np.zeros(len(frozen.MODELS))
    for fold in (0, 1):
        operator = frozen.model_predictors(design,support,parity,fold,boundaries)
        train, test, predictors = operator
        fold_errors, predictions = frozen.fold_results(operator,y)
        errors += fold_errors
        factor, train_design, _ = predictors[-1]
        rhs = linalg.blas.dgemm(1.,train_design,y[train][:,None],trans_a=True)
        weights = linalg.cho_solve(factor,rhs,check_finite=False)[:,0]
        onset, offset_part, response = [
            np.einsum("itk,k->it",basis,weights[lo:hi])
            for basis, lo, hi in zip(full_bases,split,split[1:])
        ]
        image = onset + offset_part
        total = image + response
        np.testing.assert_allclose(total[:,POST][test],predictions[-1],rtol=1e-9,atol=1e-9)
        fold_traces = frozen.fold_trace(test,{"observed":y[test],
                                             "onset_offset":predictions[1],
                                             "onset_offset_response":predictions[2]},rows)
        for duration, entry in result.items():
            mask = ((durations==float(duration)) & (parity==fold))[:,None] & (clock<next_onset)
            counts = mask.sum(axis=0)
            summed = {name: np.where(mask,value,0).sum(axis=0)
                      for name, value in zip(components,(image,response,onset,offset_part))}
            entry["counts"] += counts
            for name, values in summed.items():
                entry[name] += values
            reference = fold_traces[duration] if verify is None else verify["traces"][fold][duration]
            scored = frozen.TIME >= frozen.SCORE_START
            np.testing.assert_array_equal(counts[SCORED],np.asarray(reference["counts"])[scored])
            np.testing.assert_allclose((summed["image"]+summed["response"])[SCORED],
                                       np.asarray(reference["onset_offset_response"])[scored],
                                       rtol=1e-9,atol=1e-8)
    if verify is not None:
        np.testing.assert_allclose(errors,verify["sse"],rtol=1e-9,atol=1e-8)
        np.testing.assert_allclose(frozen.loss_gains(errors),verify["gains_percent"],
                                   rtol=1e-9,atol=1e-8)
    return {duration: {key: values.tolist() for key, values in entry.items()}
            for duration,entry in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--task",type=int,default=1)
    parser.add_argument("--tasks",type=int,default=1)
    args = parser.parse_args()
    if not 1 <= args.task <= args.tasks:
        parser.error("--task must be between 1 and --tasks")
    cohort = {tuple(pair) for pair in read_json(args.cohort)["participants"]}
    units = read_json(args.original/"manifest.json")
    selection = [(i,u) for i,u in enumerate(units,1) if "eeg" in u and
                 (u["subject"],u["session"]) in cohort]
    if len(selection) != len(cohort):
        raise ValueError("The EEG export does not match the paired cohort")
    scorer = hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()
    exporter = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=True)
    for i,unit in selection[args.task-1::args.tasks]:
        subject = unit["subject"]
        filename = f"{i:03d}_{subject}.json"
        prior = read_json(args.original/"results"/filename)
        if prior["unit"] != unit or prior["script_sha256"] != scorer:
            raise ValueError("Frozen manifest or analysis version mismatch")
        target, _, qc = frozen.meeg_rows(unit)
        keys = sorted(target)
        rows = [target[key] for key in keys]
        if qc != prior["result"]["qc"] or len(rows) != prior["result"]["targets"]:
            raise ValueError("Timing-trial support differs from the frozen EEG analysis")
        eeg, time = frozen.epoch_data(Path(unit["eeg"]),keys,SITES)
        voltage = processed(eeg.mean(axis=1)*1e6,time,filter_trace=True)
        curves = evaluate_components(rows,voltage,verify=prior["result"]["eeg"])
        output = {"subject":subject,"session":unit["session"],"time_ms":GRID_MS.tolist(),
                  "scorer_sha256":scorer,"exporter_sha256":exporter,"durations":curves}
        path = args.out/filename
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("x") as stream:
            json.dump(output,stream,allow_nan=False)
        os.replace(tmp,path)
        print(subject,len(rows),flush=True)


if __name__ == "__main__":
    main()
