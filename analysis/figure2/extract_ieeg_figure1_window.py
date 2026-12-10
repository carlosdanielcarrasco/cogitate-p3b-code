"""Apply both Figure 2 contact regressions to the Figure 1 iEEG time window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from amplitude_windows import interval_mean
from analyze_role import BASELINE_MS, GRID_MS, IRRELEVANT, RELEVANT, TARGET, processed, role_fit
from analyze_target_role import matched_target_rows
from audit_support import number, read_table, truth


def crossfit_contact(rows,roles,parity,training_voltage,amplitudes):
    """Fit both contrasts at identical held-out support for each contact."""
    folds=[]
    for test_parity in (0,1):
        train=parity!=test_parity
        target=train & (roles==TARGET)
        irrelevant=train & (roles==IRRELEVANT)
        if min(target.sum(),irrelevant.sum())<10:
            return None
        polarity=float(np.sign(training_voltage[target].mean()-training_voltage[irrelevant].mean()))
        if polarity==0:
            return None
        effects={}
        for name,positive in (("target",TARGET),("no_press",RELEVANT)):
            keep=(~train) & np.isin(roles,(positive,IRRELEVANT))
            selected=[row for row,use in zip(rows,keep) if use]
            coded=matched_target_rows(selected) if name=="target" else selected
            fit=role_fit(coded,amplitudes[keep])
            if fit is None:
                return None
            effects[name]=fit["effect_uv_or_ft"]
        folds.append({"test_parity":test_parity,"polarity":polarity,"effects":effects})
    return folds


def extract(unit,bounds,crossfit=False):
    directory=Path(unit["ieeg"])
    rows=[dict(row,role=row["condition"].lower(),duration_s=float(row["duration"][:-2])/1000,
               miniblock=f"{row['run']}/{row['miniblock_id']}",order=float(row["onset"])/1000)
          for row in read_table(directory/"trials.csv")]
    correct=np.array([truth(row["correct"]) and (row["role"]!=TARGET or
                       .15<=number(row["rt"])<np.inf) for row in rows])
    roles=np.array([row["role"] for row in rows])
    parity=np.array([int(row["run"])%2 for row in rows])
    with np.load(directory/"voltage_200hz.npz",allow_pickle=False) as data:
        valid=data["event_valid"] & correct
        mask=data["mask"]
        eligible=np.flatnonzero(data["historical_contact_eligible"])
        names,bins=data["names"],data["bins"]
        clock=np.rint(data["time_s"]*1000).astype(int)
        if not np.array_equal(data["trial_indices"],np.arange(len(rows))):
            raise ValueError("Unexpected iEEG trial order")
        voltage=data["voltage_uv"]
    output={"target":[],"no_press":[]}
    training=(GRID_MS>=250) & (GRID_MS<750)
    for contact in eligible:
        accepted=np.flatnonzero(mask[contact] & valid)
        traces=voltage[contact,accepted]
        finite=np.isfinite(traces).all(axis=1)
        if not finite.any():
            continue
        accepted=accepted[finite]
        signal=processed(traces[finite],clock,filter_trace=False)
        amplitudes=interval_mean(GRID_MS,signal,bounds)
        if crossfit:
            folds=crossfit_contact([rows[i] for i in accepted],roles[accepted],parity[accepted],
                                   signal[:,training].mean(axis=1),amplitudes)
            if folds is None:
                continue
            for name in output:
                signed=float(np.mean([fold["effects"][name] for fold in folds]))
                aligned=float(np.mean([fold["polarity"]*fold["effects"][name] for fold in folds]))
                output[name].append(dict(contact=str(names[contact]),region=str(bins[contact]),
                                         effect_uV=aligned,signed_effect_uV=signed,folds=folds))
            continue
        for name,positive in (("target",TARGET),("no_press",RELEVANT)):
            keep=np.isin(roles[accepted],(positive,IRRELEVANT))
            source_rows=[rows[i] for i in accepted[keep]]
            coded=matched_target_rows(source_rows) if name=="target" else source_rows
            fitted=role_fit(coded,amplitudes[keep])
            if fitted is not None:
                output[name].append(dict(contact=str(names[contact]),region=str(bins[contact]),
                                         effect_uV=fitted["effect_uv_or_ft"]))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--windows",type=Path,required=True)
    parser.add_argument("--task",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--crossfit",action="store_true")
    args=parser.parse_args()
    unit=json.loads(args.manifest.read_text())[args.task-1]
    bounds=json.loads(args.windows.read_text())["iEEG"]
    record=dict(unit=unit,result=extract(unit,bounds,args.crossfit),window_ms=bounds,baseline_ms=BASELINE_MS,
                polarity="opposite_run_parity_target_minus_irrelevant" if args.crossfit else "signed",
                grid_ms=GRID_MS.tolist(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination=args.out/f"{args.task:03d}_{unit['subject']}.json"
    temporary=destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record,allow_nan=False)+"\n")
    temporary.replace(destination)


if __name__=="__main__":
    main()
