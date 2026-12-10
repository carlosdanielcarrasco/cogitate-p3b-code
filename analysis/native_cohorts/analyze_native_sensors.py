"""Run the frozen role and timing model definitions on modality-native retained epochs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import analyze_timing as timing
from analyze_role import (BASELINE_MS, GRID_MS, IRRELEVANT, RELEVANT, SITES, TARGET, WINDOW_MS,
                          attach_blocks, processed, role_fit)
from analyze_target_role import role_epochs
from audit_support import output_index, read_json, read_table, retained
from extract_eeg_components import evaluate_components

ROLES = {"target": TARGET, "no_press": RELEVANT}
TRAINING_WINDOW = (GRID_MS >= WINDOW_MS[0]) & (GRID_MS < WINDOW_MS[1])
POST = np.isin(GRID_MS,timing.TIME)


def build_manifest(root):
    indexes = {"eeg":root/"code/eeg_resume_20261205/EEG_OUTPUT_INDEX.csv",
               "meg":root/"code/meg_repair_20261205/MEG_OUTPUT_INDEX.csv"}
    units = []
    for modality,index in indexes.items():
        for (subject,session),row in sorted(output_index(index).items()):
            directory = Path(row["output_directory"])
            complete = read_json(directory/"COMPLETE.json")
            if modality == "eeg" and (complete.get("no_eeg_recorded")
                                      or complete.get("status") == "skipped_no_eeg_recorded"):
                continue
            units.append({"subject":subject,"session":session,"modality":modality,
                          "path":str(directory),"events":str(root/"data/meeg"/f"sub-{subject}"/f"ses-{session}"/"meg")})
    if sum(u["modality"]=="eeg" for u in units)!=95 or sum(u["modality"]=="meg" for u in units)!=100:
        raise ValueError("Unexpected participant support in the canonical output indexes")
    return units


def events_path(unit, run):
    prefix = f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
    return Path(unit["events"])/f"{prefix}_run-{run:02d}_events.tsv"


def select_contrast(rows, positive):
    indices = np.flatnonzero([row["role"] in (positive,IRRELEVANT) for row in rows])
    coded = [dict(rows[i],role=RELEVANT if rows[i]["role"]==positive else IRRELEVANT) for i in indices]
    return indices,coded


def project(fields, training, clock):
    pattern = processed(training,clock,filter_trace=True)[:,TRAINING_WINDOW].mean(axis=1)
    norm = np.linalg.norm(pattern)
    if not np.isfinite(norm) or norm == 0:
        return None
    vector = pattern/(norm*np.sqrt(len(pattern)))
    return processed(np.einsum("c,ict->it",vector,fields)*1e15,clock,filter_trace=True)


def attach_verified_blocks(unit, rows):
    """Preserve known block boundaries in the partial CA101 MEG run."""
    partial = (unit["modality"],unit["subject"]) == ("meg","CA101")
    if not partial:
        attach_blocks(rows,lambda run:events_path(unit,run))
        return 0
    attach_blocks((row for row in rows if int(row["run"])!=5),lambda run:events_path(unit,run))
    recorded = []
    block = 0
    for event in read_table(events_path(unit,5),"\t"):
        code = int(event["value"])
        if 161<=code<=200:
            block += 1
        elif 1<=code<=80:
            recorded.append((block,code,float(event["onset"])))
    initial = 0
    for row in rows:
        if int(row["run"]) != 5:
            continue
        order = int(row["trial_index"])
        block,code,onset = recorded[order-1]
        if code!=int(row["stimulus_code"]) or abs(onset-float(row["onset_s"]))>.002:
            raise ValueError(f"Cannot align partial run {row['trial_key']}")
        row.update(miniblock=f"5/{block}",order=order/400)
        initial += block==0
    if initial==0:
        raise ValueError("Expected a verified initial partial miniblock in CA101 MEG run 05")
    return initial


def native_role(unit, rows):
    selected = {key:row.copy() for key,row in rows.items()
                if row["correct"] and (row["role"] != TARGET or row["rt_s"] >= .15)}
    partial_trials = attach_verified_blocks(unit,list(selected.values()))
    epochs, metadata, clock = role_epochs(unit["path"],selected)
    if unit["modality"] == "eeg":
        voltage = processed(epochs.get_data(picks=SITES).mean(axis=1)*1e6,clock,filter_trace=True)
        contrasts = {}
        for name,positive in ROLES.items():
            index,coded = select_contrast(metadata,positive)
            contrasts[name] = {"main":role_fit(coded,voltage[index]),
                               "exact":role_fit(coded,voltage[index],exact=True)}
        return contrasts,partial_trials

    roles = np.asarray([row["role"] for row in metadata])
    parity = np.asarray([int(row["run"])%2 for row in metadata])
    folds = {name:[] for name in ROLES}
    for test_parity in (0,1):
        train = parity != test_parity
        targets = np.flatnonzero(train & (roles==TARGET))
        irrelevant = np.flatnonzero(train & (roles==IRRELEVANT))
        tested = np.flatnonzero(~train)
        if min(len(targets),len(irrelevant))<10 or not len(tested):
            continue
        template = (epochs[targets].get_data(picks="mag").mean(axis=0)
                    - epochs[irrelevant].get_data(picks="mag").mean(axis=0))*1e15
        trace = project(epochs[tested].get_data(picks="mag"),template,clock)
        if trace is None:
            continue
        test_metadata = [metadata[i] for i in tested]
        for name,positive in ROLES.items():
            index,coded = select_contrast(test_metadata,positive)
            fit = role_fit(coded,trace[index])
            if fit is not None:
                folds[name].append(fit|{"test_parity":test_parity,"training_targets":len(targets)})
    return {name:{"folds":estimates,
                  "main":{"effect_uv_or_ft":np.mean([f["effect_uv_or_ft"] for f in estimates],axis=0).tolist()}
                   if len(estimates)==2 else None}
            for name,estimates in folds.items()},partial_trials


def timing_rows(unit, rows):
    target, irrelevant, events = {}, {}, {}
    qc = dict(offset_missing=0,offset_disagrees=0,no_scoring_support=0)
    for key,row in sorted(rows.items()):
        if row["role"] == IRRELEVANT and row["correct"]:
            irrelevant[key] = int(row["run"])%2
        rt = row["rt_s"]*1000
        if row["role"] != TARGET or not row["correct"] or not timing.RT_LIMIT[0] <= rt <= timing.RT_LIMIT[1]:
            continue
        run = int(row["run"])
        if run not in events:
            events[run] = timing.raw_timing(events_path(unit,run))
        match = events[run][int(row["trial_index"])-1]
        onset = match["onset"]
        if abs(onset-float(row["onset_s"]))>.002 or match["code"]!=int(row["stimulus_code"]):
            raise ValueError(f"Event table and saved trial mismatch: {key}")
        if len(match["offset"]) != 1:
            qc["offset_missing"] += 1
            continue
        offset = (match["offset"][0]-onset)*1000
        if abs(offset-row["duration_s"]*1000)>50:
            qc["offset_disagrees"] += 1
            continue
        next_onset = (match["next"]-onset)*1000
        if next_onset<=max(timing.SCORE_START,rt):
            qc["no_scoring_support"] += 1
            continue
        target[key] = dict(rt_ms=rt,offset_ms=offset,next_onset_ms=next_onset,
                           duration_s=row["duration_s"],run=run)
    return target,irrelevant,qc


def native_timing(unit, table):
    target,irrelevant,qc = timing_rows(unit,table)
    keys = list(target)
    rows = [target[key] for key in keys]
    result = {"targets":len(rows),"qc":qc,"rt_by_duration_ms":timing.describe_rt(rows),
              "fit":None,"recovery":[],"components":None,"full_observed":None}
    if not timing.sufficient_runs(rows):
        return result
    design = timing.timing_design(rows)
    x,support,parity,_,boundaries = design
    operators = [timing.model_predictors(x,support,parity,p,boundaries) for p in (0,1)]
    directory = Path(unit["path"])
    if unit["modality"] == "eeg":
        epochs,clock = timing.epoch_data(directory,keys,SITES)
        full = processed(epochs.mean(axis=1)*1e6,clock,filter_trace=True)
        fit = timing.eeg_timing(rows,full[:,POST],operators)
        result["fit"] = fit
        result["components"] = evaluate_components(rows,full,verify=fit)
        seed = int(hashlib.sha256(unit["subject"].encode()).hexdigest()[:8],16)
        result["recovery"] = timing.recovery(rows,design,seed=seed)
        supported = GRID_MS < np.asarray([row["next_onset_ms"] for row in rows])[:,None]
        durations = np.asarray([row["duration_s"] for row in rows])
        for duration,component in result["components"].items():
            mask = supported & (durations==float(duration))[:,None]
            np.testing.assert_array_equal(mask.sum(axis=0),component["counts"])
            component["observed"] = np.where(mask,full,0).sum(axis=0).tolist()
        return result

    fields,clock = timing.epoch_data(directory,keys,"mag")
    errors = np.zeros(3)
    for p,op in enumerate(operators):
        peers = [key for key,fold in sorted(irrelevant.items()) if fold!=p]
        if len(peers)<10:
            return result
        references,_ = timing.epoch_data(directory,peers,"mag")
        template = (fields[parity!=p].mean(axis=0)-references.mean(axis=0))*1e15
        del references
        traces = project(fields,template,clock)
        if traces is None:
            return result
        errors += timing.fold_results(op,traces[:,POST])[0]
    result["fit"] = {"gains_percent":timing.loss_gains(errors),"sse":errors.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-manifest",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--task",type=int)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.make_manifest:
        with args.manifest.open("x") as stream:
            json.dump(build_manifest(args.make_manifest),stream,indent=2)
        return
    unit = read_json(args.manifest)[args.task-1]
    rows = retained(Path(unit["path"]))
    flagged = {key for key,row in rows.items() if unit["subject"]=="CA167" and int(row["run"])==5}
    rows = {key:row for key,row in rows.items() if key not in flagged}
    print(unit["modality"],unit["subject"],len(rows),flush=True)
    role,partial = native_role(unit,rows)
    analyses = {"unit":unit,"role":role,"timing":native_timing(unit,rows),
                "initial_partial_block_trials":partial,"flagged_trials":len(flagged),"grid_ms":GRID_MS.tolist(),
                "time_ms":timing.TIME.tolist(),"baseline_ms":BASELINE_MS,"window_ms":WINDOW_MS,
                "analysis_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "timing_sha256":hashlib.sha256(Path(timing.__file__).read_bytes()).hexdigest()}
    path = args.out/f"{args.task:03d}_{unit['modality']}_{unit['subject']}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as stream:
        json.dump(analyses,stream,allow_nan=False)
    os.replace(tmp,path)


if __name__ == "__main__":
    main()
