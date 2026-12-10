"""Export Figure 3 waveform overlays and check against the frozen timing results."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import analyze_timing as frozen
from analyze_role import GRID_MS, TARGET, processed
from audit_support import read_json, read_table, truth

POST = np.isin(GRID_MS, frozen.TIME)
LATE = (GRID_MS >= 250) & (GRID_MS < 750)
DURATIONS = (.5, 1., 1.5)
TRACES = ("observed", *frozen.MODELS[1:])


def check_close(actual, expected, label):
    if not np.allclose(actual, expected, rtol=1e-8, atol=1e-9):
        raise ValueError(f"{label} differs from the frozen timing analysis: {actual} vs {expected}")


def collect_fold(totals, counts, rows, parity, held_out, operator, full_trace, predictions,
                 signs=1):
    """Pool trials within a channel, preserving the original train and score masks."""
    _, test, _ = operator
    durations = np.array([row["duration_s"] for row in rows])
    next_onset = np.array([row["next_onset_ms"] for row in rows])
    full_support = (GRID_MS < next_onset[:, None]) & (parity[:, None] == held_out)
    for i, duration in enumerate(DURATIONS):
        trials = durations == duration
        observed = full_support & trials[:, None]
        counts[i, 0] += observed.sum(axis=0)
        totals[i, 0] += np.where(observed[..., None], full_trace, 0).sum(axis=0) * signs
        scored = test & trials[:, None]
        scored_cells = scored[test]
        for k, predicted in enumerate(predictions[1:], 1):
            counts[i, k, POST] += scored.sum(axis=0)
            time_index = np.nonzero(scored)[1]
            sums = np.zeros((len(frozen.TIME), full_trace.shape[-1]))
            np.add.at(sums, time_index, predicted[scored_cells])
            totals[i, k, POST] += sums * signs


def new_sums(n_channels):
    shape = (len(DURATIONS), len(TRACES), len(GRID_MS))
    return np.zeros((*shape, n_channels)), np.zeros(shape, dtype=np.int64)


def mean_or_nan(sums, counts):
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)


def waveform_meg(unit, prior):
    target, irrelevant, qc = frozen.meeg_rows(unit)
    keys = sorted(target)
    rows = [target[key] for key in keys]
    if qc != prior["qc"] or len(rows) != prior["targets"] or not frozen.sufficient_runs(rows):
        raise ValueError("MEG timing-trial support differs from the frozen analysis")
    design, support, parity, _, boundaries = frozen.timing_design(rows)
    fields, clock = frozen.epoch_data(Path(unit["meg"]), keys, "mag")
    totals, counts = new_sums(1)
    errors = np.zeros(3)
    for p in (0, 1):
        peers = [key for key, fold in sorted(irrelevant.items()) if fold != p]
        if len(peers) < 10:
            raise ValueError("Frozen MEG projection requires ten training irrelevant trials")
        reference, _ = frozen.epoch_data(Path(unit["meg"]), peers, "mag")
        difference = (fields[parity != p].mean(axis=0) - reference.mean(axis=0)) * 1e15
        del reference
        pattern = processed(difference, clock, filter_trace=True)[:, LATE].mean(axis=1)
        norm = np.linalg.norm(pattern)
        projected = np.einsum("c,ict->it", pattern/(norm*np.sqrt(len(pattern))), fields) * 1e15
        full = processed(projected, clock, filter_trace=True)[..., None]
        op = frozen.model_predictors(design, support, parity, p, boundaries)
        loss, predictions = frozen.fold_results(op, full[:, POST])
        errors += loss[:, 0]
        collect_fold(totals, counts, rows, parity, p, op, full, predictions)
    check_close(errors, prior["meg"]["sse"], "MEG squared errors")
    check_close(frozen.loss_gains(errors), prior["meg"]["gains_percent"], "MEG prediction gains")
    return mean_or_nan(totals[..., 0], counts), len(rows)


def ieeg_candidates(table):
    runs = {}
    for i, row in enumerate(table):
        runs.setdefault(row["run"], []).append((float(row["onset"]), i))
    next_onsets = {}
    for group in runs.values():
        group.sort()
        for (onset, i), (following, _) in zip(group, group[1:] + [(float("inf"), None)]):
            next_onsets[i] = (following - onset)*1000
    candidates = {}
    for i, row in enumerate(table):
        if row["condition"].lower() != TARGET or not truth(row["correct"]) or not row["rt"]:
            continue
        rt = float(row["rt"])*1000
        if frozen.RT_LIMIT[0] <= rt <= frozen.RT_LIMIT[1] and next_onsets[i] > max(rt, frozen.SCORE_START):
            duration = float(row["duration"][:-2])/1000
            candidates[i] = dict(rt_ms=rt, offset_ms=duration*1000, next_onset_ms=next_onsets[i],
                                 duration_s=duration, run=row["run"])
    return candidates


def waveform_ieeg(directory, prior, *, onset_gain_only=False):
    candidates = ieeg_candidates(read_table(directory / "trials.csv"))
    with np.load(directory / "voltage_200hz.npz", allow_pickle=False) as data:
        eligible = np.flatnonzero(data["historical_contact_eligible"])
        mask, valid = data["mask"], data["event_valid"]
        bins, names = data["bins"], data["names"]
        clock = np.rint(data["time_s"]*1000).astype(int)
        if not np.array_equal(data["trial_indices"], np.arange(len(valid))):
            raise ValueError("Unexpected iEEG trial axis ordering")
        voltage = data["voltage_uv"]
    if len(eligible) != prior["historical_contacts"]:
        raise ValueError("Historical iEEG contact count differs from the frozen analysis")
    groups = {}
    for contact in eligible:
        indices = tuple(i for i in candidates
                        if mask[contact, i] and valid[i] and np.isfinite(voltage[contact, i]).all())
        groups.setdefault(indices, []).append(contact)

    expected = {row["contact"]: row for row in prior["contacts"]}
    verified = set()
    onset_gains = []
    participant_sum, participant_n = new_sums(1)
    for indices, contacts in groups.items():
        rows = [candidates[i] for i in indices]
        if not frozen.sufficient_runs(rows):
            continue
        design, support, parity, _, boundaries = frozen.timing_design(rows)
        raw = voltage[np.ix_(contacts, np.asarray(indices))]
        full = processed(raw, clock, filter_trace=False).transpose(1, 2, 0)
        totals, counts = new_sums(len(contacts))
        errors = np.zeros((3, len(contacts)))
        null_error = np.zeros(len(contacts))
        for p in (0, 1):
            op = frozen.model_predictors(design, support, parity, p, boundaries)
            loss, predictions = frozen.fold_results(op, full[:, POST])
            errors += loss
            if onset_gain_only:
                null_error += np.square(full[:,POST][op[1]]).sum(axis=0)
                continue
            train = op[0] & LATE[POST][None, :]
            if not np.any(train):
                raise ValueError("Missing training samples for iEEG display polarity")
            signs = np.where(full[:, POST][train].mean(axis=0) < 0, -1, 1)
            collect_fold(totals, counts, rows, parity, p, op, full, predictions, signs)

        usable = np.flatnonzero(np.all(np.isfinite(errors) & (errors > 0), axis=0))
        for j in usable:
            index = contacts[j]
            name = str(names[index])
            old = expected[name]
            if name in verified or old["targets"] != len(rows) or old["region"] != str(bins[index]):
                raise ValueError(f"iEEG contact {name} differs from the frozen analysis")
            check_close(frozen.loss_gains(errors[:, j]), old["gains_percent"], name)
            verified.add(name)
        if onset_gain_only:
            if np.any(null_error[usable]<=0) or not np.isfinite(null_error[usable]).all():
                raise ValueError("Unexpected zero-signal iEEG error for an estimable contact")
            onset_gains.extend(100*(1-errors[0,usable]/null_error[usable]))
            continue
        contact_means = mean_or_nan(totals[..., usable], counts[..., None])
        participant_sum[..., 0] += np.nansum(contact_means, axis=-1)
        participant_n += np.isfinite(contact_means).sum(axis=-1)
    if verified != expected.keys():
        raise ValueError("iEEG included contacts differ from the frozen analysis")
    if onset_gain_only:
        return float(np.mean(onset_gains)),len(verified)
    return mean_or_nan(participant_sum[..., 0], participant_n), len(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modality", choices=("meg", "ieeg"), required=True)
    parser.add_argument("--paired-cohort", type=Path)
    parser.add_argument("--ieeg-root", type=Path)
    parser.add_argument("--task", type=int, default=1)
    parser.add_argument("--tasks", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.task <= args.tasks:
        parser.error("--task must be between 1 and --tasks")
    if args.modality == "meg" and args.paired_cohort is None:
        parser.error("--paired-cohort is required for MEG")
    units = read_json(args.original / "manifest.json")
    if args.modality == "meg":
        pairs = {tuple(pair) for pair in read_json(args.paired_cohort)["participants"]}
        selected = [(i, u) for i, u in enumerate(units, 1)
                    if "meg" in u and (u["subject"], u["session"]) in pairs]
        if len(selected) != len(pairs):
            raise ValueError("Missing or duplicate entries in MEG manifest")
    else:
        selected = [(i, u) for i, u in enumerate(units, 1) if "ieeg" in u]
    code_sha = hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()
    extractor_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    for i, unit in selected[args.task-1::args.tasks]:
        subject = unit["subject"]
        original = read_json(args.original / "results" / f"{i:03d}_{subject}.json")
        if original["unit"] != unit or original["script_sha256"] != code_sha:
            raise ValueError("Frozen manifest or analysis script digest mismatch")
        if args.modality == "meg":
            curves, n = waveform_meg(unit, original["result"])
        else:
            directory = args.ieeg_root / subject if args.ieeg_root else Path(unit["ieeg"])
            curves, n = waveform_ieeg(directory, original["result"])
        payload = {
            "subject": subject, "session": unit.get("session"), "modality": args.modality,
            "time_ms": GRID_MS.tolist(), "support_count": n,
            "frozen_script_sha256": code_sha, "extractor_sha256": extractor_sha,
            "durations": {str(duration): {trace: np.where(np.isfinite(values), values, None).tolist()
                                         for trace, values in zip(TRACES, series)}
                          for duration, series in zip(DURATIONS, curves)},
        }
        path = args.out / f"{i:03d}_{subject}.json"
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        with temp.open("x") as stream:
            json.dump(payload, stream, allow_nan=False)
        os.replace(temp, path)
        print(subject, n, flush=True)


if __name__ == "__main__":
    main()
