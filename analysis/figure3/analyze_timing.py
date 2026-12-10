"""Held-out, trial-level waveform models for COGITATE Figure 3."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg, signal

from analyze_role import GRID_MS, IRRELEVANT, SITES, TARGET, processed
from audit_support import key_rows, read_json, read_table, retained, truth

TIME = GRID_MS[(GRID_MS >= 0) & (GRID_MS < 1800)]
BASIS = [(0, 1800), (0, 500), (-350, 450)]
PENALTY = 12.0
MODELS = ("onset", "onset_offset", "onset_offset_response")
RT_LIMIT = (150, 1800)
SCORE_START = 200


def raised_cosines(relative, start, stop, step=50):
    """Local raised-cosine temporal basis with tapered edges."""
    centers = np.arange(start, stop + 1, step)
    distance = np.abs((relative[..., None] - centers) / step)
    return np.where((distance < 1) & (relative[..., None] >= start)
                    & (relative[..., None] <= stop), .5 + .5 * np.cos(np.pi * distance), 0.)


def timing_design(rows):
    rt = np.array([r["rt_ms"] for r in rows])
    offset = np.array([r["offset_ms"] for r in rows])
    next_onset = np.array([r["next_onset_ms"] for r in rows])
    relative = (np.broadcast_to(TIME, (len(rows), len(TIME))),
                TIME[None, :] - offset[:, None], TIME[None, :] - rt[:, None])
    pieces = [raised_cosines(x, *limits) for x, limits in zip(relative, BASIS)]
    counts = np.cumsum([x.shape[-1] for x in pieces])
    design = np.concatenate(pieces, axis=-1)
    supported = TIME[None, :] < next_onset[:, None]
    folded = np.array([int(r["run"]) % 2 for r in rows])
    return (design, supported, folded, relative, counts)


def sufficient_runs(rows):
    for parity in (0, 1):
        durations = [r["duration_s"] for r in rows if int(r["run"]) % 2 == parity]
        if len(durations) < 10 or len(set(durations)) < 2:
            return False
    return True


def model_predictors(design, mask, parity, test_parity, boundaries):
    train = mask & (parity[:, None] != test_parity)
    test = mask & (parity[:, None] == test_parity) & (TIME[None, :] >= SCORE_START)
    if not np.any(train) or not np.any(test):
        raise ValueError("Empty training or scoring samples")
    tra, tes = design[train], design[test]
    gram = linalg.blas.dgemm(1., tra, tra, trans_a=True)
    out = []
    for cols in boundaries:
        lhs = gram[:cols, :cols] + PENALTY * np.eye(cols)
        projector = linalg.cho_factor(lhs, check_finite=False)
        out.append((projector, tra[:, :cols], tes[:, :cols]))
    return train, test, out


def fold_results(operator, y):
    train, test, predictors = operator
    predictions = []
    losses = []
    for factor, design, score in predictors:
        dependent = y[train]
        matrix = dependent[:, None] if dependent.ndim == 1 else dependent
        rhs = linalg.blas.dgemm(1., design, matrix, trans_a=True)
        coefficients = linalg.cho_solve(factor, rhs, check_finite=False)
        predicted = linalg.blas.dgemm(1., score, coefficients)
        if dependent.ndim == 1:
            predicted = predicted[:, 0]
        predictions.append(predicted)
        losses.append(np.sum(np.square(y[test] - predicted), axis=0))
    return np.asarray(losses), predictions


def loss_gains(errors):
    return [float(100 * (errors[i] - errors[i+1]) / errors[i]) for i in (0,1)]


def fold_trace(test, values, rows):
    result = {}
    for duration in sorted({row["duration_s"] for row in rows}):
        keep = np.array([row["duration_s"] == duration for row in rows])
        mask = test & keep[:, None]
        present = np.zeros_like(test)
        present[test] = True
        result[str(duration)] = {
            "counts": mask.sum(axis=0).tolist(),
            "observed": None,
        }
        for key, array in values.items():
            reconstructed = np.zeros(test.shape)
            reconstructed[present] = array
            result[str(duration)][key] = np.where(mask, reconstructed, 0.).sum(axis=0).tolist()
    return result


def recovery(rows, design, seed):
    """Measure model discrimination on the actual timings without using neural data."""
    x, mask, parity, relative, boundaries = design
    ops = [model_predictors(x, mask, parity, parity_id, boundaries) for parity_id in (0, 1)]
    gen = np.random.default_rng(seed)
    n = 20
    onset, offset, response = relative
    stable = np.exp(-.5*((onset-510)/125)**2) + .35*np.exp(-.5*((onset-135)/35)**2)
    offset_kernel = np.exp(-.5*((offset-160)/65)**2) * (offset >= 0)
    response_kernel = np.exp(-.5*((response+90)/70)**2) * ((response >= -350) & (response <= 450))
    noise = signal.lfilter([np.sqrt(1-.87**2)], [1, -.87],
                           gen.normal(size=(*stable.shape, n)), axis=1)
    table = []
    for amplitude in (.12, .30, .70):
        cases = dict(onset=stable, onset_offset=stable+amplitude*offset_kernel,
                     onset_offset_response=stable+amplitude*(offset_kernel+response_kernel))
        losses = {key: sum(fold_results(op, y[..., None] + noise)[0] for op in ops)
                  for key,y in cases.items()}
        # Select using held-out MSE. Simulations assess distinguishability, not neural significance.
        for key, values in losses.items():
            wins = np.bincount(np.argmin(values, axis=0), minlength=3)
            table.append({"amplitude": amplitude, "truth": key, "winner_counts": wins.tolist(),
                          "mean_offset_gain": float(np.mean(100 * (values[0]-values[1])/values[0])),
                          "mean_response_gain": float(np.mean(100 * (values[1]-values[2])/values[1]))})
    return table


def eeg_timing(rows, traces, operators):
    errors = np.zeros(3)
    predictions = []
    for parity, operator in enumerate(operators):
        losses, predicted = fold_results(operator, traces)
        errors += losses
        _, test, _ = operator
        values = {"observed": traces[test], "onset_offset": predicted[1],
                  "onset_offset_response": predicted[2]}
        predictions.append(fold_trace(test, values, rows))
    return {"gains_percent": loss_gains(errors), "sse": errors.tolist(), "traces": predictions}


def describe_rt(rows):
    by_duration = {}
    for d in sorted({r["duration_s"] for r in rows}):
        group = [r["rt_ms"] for r in rows if r["duration_s"] == d]
        by_duration[str(d)] = group
    return by_duration


def raw_timing(path):
    starts = []
    current = None
    for event in read_table(path, "\t"):
        code = int(event["value"])
        onset = float(event["onset"])
        if 1 <= code <= 80:
            if starts:
                starts[-1]["next"] = onset
            current = {"code": code, "onset": onset, "offset": [], "next": float("inf")}
            starts.append(current)
        elif 161 <= code <= 200:
            current = None
        elif code == 96 and current is not None:
            current["offset"].append(onset)
    return starts


def meeg_rows(unit):
    eeg_dir, meg_dir = Path(unit["eeg"]), Path(unit["meg"])
    eeg, meg = retained(eeg_dir), retained(meg_dir)
    pairs = key_rows(read_table(eeg_dir / "paired_trial_qc.csv"))
    shared = {k for k,r in pairs.items() if truth(r["paired_retained"])}
    if shared != eeg.keys() & meg.keys():
        raise ValueError("Paired mask disagrees with retained trial keys")
    folder = Path(unit["events"])
    prefix = f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
    target, irrelevant, raw, qc = {}, {}, {}, dict(offset_missing=0, offset_disagrees=0,
                                                 run_flag=0, no_scoring_support=0)
    for key in sorted(shared):
        row = meg[key]
        if unit["subject"] == "CA167" and int(row["run"]) == 5:
            qc["run_flag"] += 1
            continue
        if row["role"] == IRRELEVANT and row["correct"]:
            irrelevant[key] = int(row["run"]) % 2
        rt = row["rt_s"] * 1000
        if row["role"] != TARGET or not row["correct"] or not RT_LIMIT[0] <= rt <= RT_LIMIT[1]:
            continue
        run = int(row["run"])
        if run not in raw:
            raw[run] = raw_timing(folder / f"{prefix}_run-{run:02d}_events.tsv")
        match = raw[run][int(row["trial_index"])-1]
        onset = float(row["onset_s"])
        if abs(match["onset"]-onset) > .002 or match["code"] != int(row["stimulus_code"]):
            raise ValueError(f"Event table and saved trial mismatch: {key}")
        if len(match["offset"]) != 1:
            qc["offset_missing"] += 1
            continue
        offset = (match["offset"][0]-onset)*1000
        if abs(offset - row["duration_s"]*1000) > 50:
            qc["offset_disagrees"] += 1
            continue
        next_onset = (match["next"]-onset)*1000
        if next_onset <= max(SCORE_START, rt):
            qc["no_scoring_support"] += 1
            continue
        target[key] = dict(rt_ms=rt, offset_ms=offset, next_onset_ms=next_onset,
                           duration_s=row["duration_s"], run=run)
    return target, irrelevant, qc


def epoch_data(directory, keys, picks):
    import mne

    ep = mne.read_epochs(directory / "stimulus-epo.fif", preload=False, verbose="ERROR")
    if not np.isclose(ep.info["sfreq"], 200):
        raise ValueError("Expected 200 Hz derivative")
    indexed = {key: i for i, key in enumerate(ep.metadata.trial_key)}
    if len(indexed) != len(ep):
        raise ValueError("Duplicate epoch trial keys")
    return (ep[[indexed[k] for k in keys]].get_data(picks=picks),
            np.rint(ep.times * 1000).astype(int))


def analyze_meeg(unit):
    target, irrelevant, qc = meeg_rows(unit)
    keys = sorted(target)
    rows = [target[key] for key in keys]
    result = {"targets": len(rows), "qc": qc, "rt_by_duration_ms": describe_rt(rows),
              "eeg": None, "meg": None, "recovery": []}
    if not sufficient_runs(rows):
        return result
    design = timing_design(rows)
    x, support, parity, _, boundaries = design
    operators = [model_predictors(x, support, parity, p, boundaries) for p in (0,1)]
    post = (GRID_MS >= 0) & (GRID_MS < 1800)
    eeg, clock = epoch_data(Path(unit["eeg"]), keys, SITES)
    trace = processed(eeg.mean(axis=1)*1e6, clock, filter_trace=True)[:, post]
    result["eeg"] = eeg_timing(rows, trace, operators)
    result["recovery"] = recovery(rows, design, seed=int(hashlib.sha256(unit["subject"].encode()).hexdigest()[:8],16))

    fields, clock = epoch_data(Path(unit["meg"]), keys, "mag")
    errors = np.zeros(3)
    for p, op in enumerate(operators):
        peers = [key for key,value in sorted(irrelevant.items()) if value != p]
        if len(peers) < 10:
            return result
        reference, _ = epoch_data(Path(unit["meg"]), peers, "mag")
        ave = (fields[parity != p].mean(axis=0) - reference.mean(axis=0)) * 1e15
        del reference
        late = (GRID_MS >= 250) & (GRID_MS < 750)
        pattern = processed(ave, clock, filter_trace=True)[:, late].mean(axis=1)
        norm = np.linalg.norm(pattern)
        if norm == 0 or not np.isfinite(norm):
            return result
        projected = np.einsum("c,ict->it", pattern/(norm*np.sqrt(len(pattern))), fields) * 1e15
        trace = processed(projected, clock, filter_trace=True)[:, post]
        errors += fold_results(op, trace)[0]
    result["meg"] = {"gains_percent": loss_gains(errors), "sse": errors.tolist()}
    return result


def analyze_ieeg(unit):
    directory = Path(unit["ieeg"])
    table = read_table(directory / "trials.csv")
    next_onset = {}
    by_run = {}
    for i,row in enumerate(table):
        by_run.setdefault(row["run"], []).append((float(row["onset"]),i))
    for group in by_run.values():
        group.sort()
        for j,(onset,i) in enumerate(group):
            next_onset[i] = (group[j+1][0]-onset)*1000 if j+1<len(group) else float("inf")
    candidates = {}
    for i,row in enumerate(table):
        if row["condition"].lower() != TARGET or not truth(row["correct"]) or not row["rt"]:
            continue
        rt = float(row["rt"])*1000
        if RT_LIMIT[0] <= rt <= RT_LIMIT[1] and next_onset[i] > max(rt, SCORE_START):
            duration = float(row["duration"][:-2])/1000
            candidates[i] = dict(rt_ms=rt, offset_ms=duration*1000, next_onset_ms=next_onset[i],
                                 duration_s=duration, run=row["run"])
    with np.load(directory / "voltage_200hz.npz", allow_pickle=False) as data:
        eligible = np.flatnonzero(data["historical_contact_eligible"])
        mask, valid = data["mask"], data["event_valid"]
        bins, names = data["bins"], data["names"]
        clock = np.rint(data["time_s"]*1000).astype(int)
        if not np.array_equal(data["trial_indices"], np.arange(len(table))):
            raise ValueError("Unexpected trial axis ordering")
        voltage = data["voltage_uv"]
    post = (GRID_MS >= 0) & (GRID_MS < 1800)
    groups = {}
    for i in eligible:
        indices = tuple(j for j in candidates if mask[i,j] and valid[j] and np.isfinite(voltage[i,j]).all())
        groups.setdefault(indices, []).append(i)
    estimates = []
    for indices, contacts in groups.items():
        rows = [candidates[i] for i in indices]
        if not sufficient_runs(rows):
            continue
        x, support, parity, _, boundaries = timing_design(rows)
        raw = voltage[np.ix_(contacts, np.asarray(indices))]
        traces = processed(raw, clock, filter_trace=False)[..., post].transpose(1,2,0)
        errors = sum(fold_results(model_predictors(x,support,parity,p,boundaries), traces)[0] for p in (0,1))
        for j,i in enumerate(contacts):
            if np.all(np.isfinite(errors[:,j])) and np.all(errors[:,j]>0):
                estimates.append(dict(contact=str(names[i]), region=str(bins[i]),
                                      targets=len(rows), gains_percent=loss_gains(errors[:,j])))
    return {"contacts": estimates, "historical_contacts": len(eligible), "offset_reference": "nominal duration"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    unit = read_json(args.manifest)[args.task-1]
    print(f"Analyzing {unit['subject']}", flush=True)
    result = analyze_ieeg(unit) if "ieeg" in unit else analyze_meeg(unit)
    document = dict(unit=unit,result=result,time_ms=TIME.tolist(),models=MODELS,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = args.out / f"{args.task:03d}_{unit['subject']}.json"
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(document, stream, allow_nan=False)
    os.replace(temp, path)


if __name__ == "__main__":
    main()
