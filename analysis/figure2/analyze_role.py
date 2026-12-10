"""Figure 2: same-image no-press contrast from frozen COGITATE derivatives."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg, signal

from audit_support import key_rows, output_index, read_json, read_table, retained, truth

TARGET = "relevant target"
RELEVANT = "relevant non-target"
IRRELEVANT = "irrelevant"
SITES = ["EEG050", "EEG026", "EEG027", "EEG015", "EEG053", "EEG054"]
WINDOW_MS = (250, 750)
BASELINE_MS = (-500, 0)
GRID_MS = np.arange(-500, 2001, 10)


def role_weights(rows, exact=False):
    """OLS coefficient weights after within-identity or within-cell residualization."""
    role = np.array([r["role"] == RELEVANT for r in rows], dtype=float)
    strata = [(r["category"], r["identity"], r["orientation"], r["duration_s"])
              if exact else (r["category"], r["identity"]) for r in rows]
    counts = {}
    for group, is_relevant in zip(strata, role):
        counts[group] = counts.get(group, 0) | (1 if is_relevant else 2)
    shared = [group for group, code in counts.items() if code == 3]
    if len(shared) < 5:
        return None
    index = {group: i for i, group in enumerate(shared)}
    keep = np.flatnonzero([group in index for group in strata])
    group_id = np.array([index[strata[i]] for i in keep])
    selected = [rows[i] for i in keep]
    role = role[keep]
    if min(role.sum(), len(role)-role.sum()) < 10:
        return None
    sizes = np.bincount(group_id)

    def demean(values):
        weights = np.bincount(group_id, weights=values) / sizes
        return values - weights[group_id]

    nuisance = []
    for field in ["miniblock", "orientation", "duration_s"][:1 if exact else 3]:
        levels = sorted({r[field] for r in selected})
        for level in levels[1:]:
            nuisance.append(demean([r[field] == level for r in selected]))
    nuisance.append(demean([r["order"] for r in selected]))
    within_role = demean(role)
    matrix = np.array(nuisance).T
    q, r, _ = linalg.qr(matrix, mode="economic", pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > 1e-9))
    q = q[:, :rank]
    residual = within_role - np.einsum("ij,j->i", q, np.einsum("ij,i->j", q, within_role))
    info = np.einsum("i,i->", residual, residual)
    if not np.isfinite(info) or info < 1e-8 or len(keep) - len(shared) - rank - 1 < 5:
        return None
    weights = np.zeros(len(rows))
    weights[keep] = residual / info
    return weights, {"shared_cells": len(shared), "test_trials": len(keep),
                     "relevant_trials": int(role.sum()), "role_information": float(info)}


def role_fit(rows, data, exact=False):
    fitted = role_weights(rows, exact)
    if fitted is None:
        return None
    weights, counts = fitted
    return counts | {"effect_uv_or_ft": np.einsum("i,i...->...", weights, data).tolist()}


def window(waveform):
    selected = (GRID_MS >= WINDOW_MS[0]) & (GRID_MS < WINDOW_MS[1])
    return float(np.mean(np.asarray(waveform)[selected]))


def processed(trace, time_ms, *, filter_trace):
    if filter_trace:
        # Historical analysis derivatives have a wider low-pass for M/EEG.
        sos = signal.butter(4, 30, btype="lowpass", fs=200, output="sos")
        trace = signal.sosfiltfilt(sos, trace, axis=-1)
    baseline = (time_ms >= BASELINE_MS[0]) & (time_ms < BASELINE_MS[1])
    samples = np.searchsorted(time_ms, GRID_MS)
    if np.any(samples >= len(time_ms)) or not np.array_equal(time_ms[samples], GRID_MS):
        raise ValueError("Saved epoch does not cover the declared analysis times")
    return trace[..., samples] - trace[..., baseline].mean(axis=-1, keepdims=True)


def sequence_assignments(path):
    sequence = 0
    trials = []
    for event in read_table(path, "\t"):
        code = int(event["value"])
        if 161 <= code <= 200:
            sequence += 1
        elif 1 <= code <= 80:
            if sequence == 0:
                raise ValueError(f"First stimulus precedes first sequence: {path}")
            trials.append((sequence, code, float(event["onset"])))
    return trials


def attach_blocks(rows, path_for_run):
    by_run = {}
    for row in rows:
        run = int(row["run"])
        if run not in by_run:
            by_run[run] = sequence_assignments(path_for_run(run))
        order = int(row["trial_index"])
        sequence, code, onset = by_run[run][order-1]
        if code != int(row["stimulus_code"]) or abs(onset - float(row["onset_s"])) > .002:
            raise ValueError(f"Stimulus-table and raw run event mismatch: {row['trial_key']}")
        row.update(miniblock=f"{run}/{sequence}", order=order/400)


def eeg_fit(epochs, rows, clock):
    indices = [i for i, r in enumerate(rows) if r["role"] in {RELEVANT, IRRELEVANT}]
    trials = epochs[indices].get_data(picks=SITES).mean(axis=1) * 1e6
    traces = processed(trials, clock, filter_trace=True)
    target_rows = [rows[i] for i in indices]
    return {"main": role_fit(target_rows, traces), "exact": role_fit(target_rows, traces, exact=True)}


def meg_fit(epochs, rows, clock):
    data = epochs.get_data(picks="mag")
    role = np.array([r["role"] for r in rows])
    no_press = np.isin(role, [RELEVANT, IRRELEVANT])
    parity = np.array([int(r["run"]) % 2 for r in rows])
    folds = []
    for test_parity in [0, 1]:
        train = parity != test_parity
        target = np.flatnonzero(train & (role == TARGET))
        irrelevant = np.flatnonzero(train & (role == IRRELEVANT))
        test = np.flatnonzero((~train) & no_press)
        if min(len(target), len(irrelevant)) < 10 or not len(test):
            continue
        template = data[target].mean(axis=0) - data[irrelevant].mean(axis=0)
        template = processed(template, clock, filter_trace=True)
        selected = (GRID_MS >= WINDOW_MS[0]) & (GRID_MS < WINDOW_MS[1])
        pattern = template[:, selected].mean(axis=1)
        norm = np.linalg.norm(pattern)
        if not np.isfinite(norm) or norm == 0:
            continue
        # Normalize by sqrt(number of sensors) to express the signed field in fT RMS units.
        trace = np.einsum("c,ict->it", pattern / (norm * np.sqrt(len(pattern))), data[test])
        result = role_fit([rows[i] for i in test], processed(trace * 1e15, clock, filter_trace=True))
        if result is not None:
            folds.append(result | {"test_parity": test_parity, "training_targets": len(target)})
    if len(folds) != 2:
        return {"main": None, "folds": folds}
    wave = np.mean([row["effect_uv_or_ft"] for row in folds], axis=0)
    return {"main": {"effect_uv_or_ft": wave.tolist()}, "folds": folds}


def analyze_meeg(unit):
    import mne

    eeg_dir, meg_dir = Path(unit["eeg"]), Path(unit["meg"])
    eeg_table, meg_table = retained(eeg_dir), retained(meg_dir)
    pairs = key_rows(read_table(eeg_dir / "paired_trial_qc.csv"))
    shared = {key for key, row in pairs.items() if truth(row["paired_retained"])}
    if shared != (eeg_table.keys() & meg_table.keys()):
        raise ValueError("Pairing differs from retained EEG/MEG intersection")
    rows = {}
    for key in shared:
        row = meg_table[key]
        if unit["subject"] == "CA167" and int(row["run"]) == 5:
            continue
        if row["correct"] and (row["role"] != TARGET or row["rt_s"] >= .15):
            rows[key] = row
    if "events" in unit:
        event_dir = Path(unit["events"])
        prefix = f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"
        attach_blocks(rows.values(), lambda run: event_dir / f"{prefix}_run-{run:02d}_events.tsv")
    else:
        for row in rows.values():
            row.update(miniblock=row["run"], order=int(row["trial_index"])/400)

    output = {}
    for kind, directory, func in [("eeg", eeg_dir, eeg_fit), ("meg", meg_dir, meg_fit)]:
        epochs = mne.read_epochs(directory / "stimulus-epo.fif", preload=False, verbose="ERROR")
        sequence = epochs.metadata["trial_key"].tolist()
        indices = [i for i, key in enumerate(sequence) if key in rows]
        if len(indices) != len(rows):
            raise ValueError(f"Unmatched {kind} epochs")
        clock = np.rint(epochs.times * 1000).astype(int)
        if not np.isclose(epochs.info["sfreq"], 200):
            raise ValueError("Expected saved 200 Hz M/EEG epochs")
        output[kind] = func(epochs[indices], [rows[sequence[i]] for i in indices], clock)
    return output


def analyze_ieeg(unit):
    directory = Path(unit["ieeg"])
    table = read_table(directory / "trials.csv")
    rows = [dict(r, role=r["condition"].lower(), duration_s=float(r["duration"][:-2])/1000,
                 miniblock=f"{r['run']}/{r['miniblock_id']}", order=float(r["onset"])/1000)
            for r in table]
    no_press = np.array([truth(r["correct"]) and r["role"] in {RELEVANT, IRRELEVANT} for r in rows])
    with np.load(directory / "voltage_200hz.npz", allow_pickle=False) as data:
        valid = data["event_valid"] & no_press
        mask = data["mask"]
        contact_indices = np.flatnonzero(data["historical_contact_eligible"])
        names, bins = data["names"], data["bins"]
        clock = np.rint(data["time_s"] * 1000).astype(int)
        if not np.array_equal(data["trial_indices"], np.arange(len(rows))):
            raise ValueError("Unexpected iEEG trial-table ordering")
        voltage = data["voltage_uv"]
    results = []
    for contact in contact_indices:
        accepted = np.flatnonzero(mask[contact] & valid)
        trace = voltage[contact, accepted]
        finite = np.isfinite(trace).all(axis=1)
        accepted = accepted[finite]
        if not len(accepted):
            continue
        samples = processed(trace[finite], clock, filter_trace=False)
        result = role_fit([rows[i] for i in accepted], samples)
        if result is not None:
            results.append({"contact": str(names[contact]), "region": str(bins[contact]),
                            "effect_uV": window(result.pop("effect_uv_or_ft")), **result})
    return {"contacts": results, "eligible_contacts": len(contact_indices)}


def make_manifest(root):
    code = root / "code"
    eeg = output_index(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    meg = output_index(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    units = []
    for key, row in sorted(eeg.items()):
        subject, session = key
        complete = read_json(Path(row["output_directory"]) / "COMPLETE.json")
        if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
            continue
        if row["meg_directory"] != meg[key]["output_directory"]:
            raise ValueError(f"Stale paired index for {key}")
        directory = root / "data/meeg" / f"sub-{subject}" / f"ses-{session}" / "meg"
        units.append({"subject": subject, "session": session, "eeg": row["output_directory"],
                      "meg": row["meg_directory"], "events": str(directory)})
    ieeg = root / "derivatives/ieeg_p300_200hz_20261206"
    subjects = read_json(ieeg / "COHORT_COMPLETE.json")["subjects"]
    if len(units) != 95 or len(subjects) != 33:
        raise ValueError("Cohort mismatch")
    return units + [{"subject": entry["subject"], "ieeg": str(ieeg / entry["subject"])}
                    for entry in subjects]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-manifest", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--task", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.make_manifest:
        print(json.dumps(make_manifest(args.make_manifest), indent=2))
        return
    unit = read_json(args.manifest)[args.task - 1]
    print(f"Analyzing {unit['subject']}", flush=True)
    result = analyze_ieeg(unit) if "ieeg" in unit else analyze_meeg(unit)
    record = {
        "unit": unit, "result": result, "window_ms": WINDOW_MS, "baseline_ms": BASELINE_MS,
        "grid_ms": GRID_MS.tolist(),
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    filename = args.out / f"{args.task:03d}_{unit['subject']}.json"
    temp = filename.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(record, stream, allow_nan=False)
    os.replace(temp, filename)


if __name__ == "__main__":
    main()
