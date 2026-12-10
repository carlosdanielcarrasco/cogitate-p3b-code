"""Estimate opposite-run Figure 1 sensor-map similarity from finalized epochs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mne
import numpy as np
from scipy.stats import ttest_1samp

from amplitude_windows import interval_mean
from extract_evoked_panels import CONDITIONS, contrast, indexed


INDEXES = {
    "EEG": ("eeg_resume_20261205/EEG_OUTPUT_INDEX.csv", "eeg", 1e6, 95),
    "MEG": ("meg_repair_20261205/MEG_OUTPUT_INDEX.csv", "mag", 1e15, 100),
}


def sensor_map(directory, kind, scale, bounds):
    reference, full, baseline = contrast(directory, kind)
    epochs = mne.read_epochs(directory / "stimulus-epo.fif", preload=False, verbose="ERROR")
    np.testing.assert_allclose(epochs.times, reference.times, rtol=0, atol=1e-10)
    if epochs.metadata is None or epochs.baseline is not None:
        raise ValueError(f"Unexpected epoch metadata or baseline in {directory}")
    times = epochs.times * 1000
    weights = interval_mean(times, np.eye(len(times)), bounds) - baseline / baseline.sum()
    counts = np.empty((2, 3), int)
    condition_means = np.empty((2, 3, len(reference.ch_names)))
    pooled = []
    for index, role in enumerate(CONDITIONS):
        subset = epochs[role]
        if not (subset.metadata["role"] == role).all():
            raise ValueError(f"Role metadata disagrees with event labels in {directory}")
        parity = subset.metadata["run"].astype(int).to_numpy() % 2
        trials = np.einsum("nct,t->nc", subset.get_data(picks=reference.ch_names), weights) * scale
        pooled.append(trials.mean(axis=0))
        for fold in (0, 1):
            mask = parity == fold
            counts[fold, index] = mask.sum()
            if counts[fold, index]:
                condition_means[fold, index] = trials[mask].mean(axis=0)
    pooled = np.stack(pooled)
    # Confirm that the retained epochs reproduce the saved Figure 1 sensor maps
    # before using their run labels to separate the two contrasts.
    expected = interval_mean(times, full, bounds) * scale
    observed = pooled[:2] - pooled[2]
    np.testing.assert_allclose(observed, expected, rtol=5e-5, atol=1e-5 if kind == "eeg" else .002)
    if (counts == 0).any():
        return dict(status="missing role in one parity", counts=counts.tolist())
    maps = condition_means[:, :2] - condition_means[:, 2:3]
    r = [float(np.corrcoef(maps[fold, 0], maps[1-fold, 1])[0, 1]) for fold in (0, 1)]
    if not np.isfinite(r).all():
        raise ValueError(f"Nonfinite opposite-run correlation in {directory}")
    return dict(status="ok", counts=counts.tolist(), channels=reference.ch_names, r=r)


def units_from_indexes(root):
    for modality, (relative, _, _, expected) in INDEXES.items():
        units = []
        for (subject, session), directory in sorted(indexed(root / "code" / relative).items()):
            complete = json.loads((directory / "COMPLETE.json").read_text())
            if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
                continue
            units.append((modality, subject, session, directory))
        if len(units) != expected:
            raise ValueError(f"Expected {expected} {modality} outputs, found {len(units)}")
        yield from units


def summary(records):
    result = {}
    for modality in INDEXES:
        rows = [row for row in records if row["modality"] == modality and row["status"] == "ok"]
        if len(rows) < 2:
            raise ValueError(f"Insufficient {modality} participants")
        channels = rows[0]["channels"]
        if any(row["channels"] != channels for row in rows):
            raise ValueError(f"{modality} channels differ across participants")
        fold_r = np.asarray([row["r"] for row in rows])
        participant_z = np.arctanh(np.clip(fold_r, -1 + 1e-15, 1 - 1e-15)).mean(axis=1)
        test = ttest_1samp(participant_z, 0)
        result[modality] = {
            "n": len(rows), "channels": len(channels), "mean": float(np.tanh(participant_z.mean())),
            "ci95": np.tanh(test.confidence_interval()).tolist(), "p": float(test.pvalue),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--figure1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    units = list(units_from_indexes(args.root))
    estimates = json.loads(args.figure1.read_text())
    windows = {key: estimates["estimates"][key]["fwhm"]["window_ms"] for key in INDEXES}
    if args.summarize:
        records = [json.loads((args.out / f"{i:03}.json").read_text()) for i in range(1, len(units)+1)]
        print(json.dumps({"windows_ms": windows, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "estimates": summary(records), "participants": records}, indent=2, allow_nan=False))
        return
    if not 1 <= args.part <= args.parts:
        raise ValueError("Expected a 1-based part in the requested range")
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.part-1, len(units), args.parts):
        modality, subject, session, directory = units[i]
        _, kind, scale, _ = INDEXES[modality]
        estimate = sensor_map(directory, kind, scale, windows[modality])
        record = dict(modality=modality, subject=subject, session=session, input=str(directory), **estimate)
        destination = args.out / f"{i+1:03}.json"
        temp = destination.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(record, allow_nan=False) + "\n")
        temp.replace(destination)


if __name__ == "__main__":
    main()
