"""Export duration-specific irrelevant EEG and cross-fitted onset/offset terms."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg

from analyze_role import GRID_MS, SITES, processed
import analyze_timing as timing
from audit_support import read_json, retained


def reference_trials(unit):
    prefix = f"sub-{unit['subject']}_ses-{unit['session']}_task-dur"

    @lru_cache(None)
    def run_events(run):
        return timing.raw_timing(Path(unit["events"]) / f"{prefix}_run-{run:02d}_events.tsv")

    selected = {}
    for key, row in sorted(retained(Path(unit["path"])).items()):
        run = int(row["run"])
        if row["role"] != timing.IRRELEVANT or not row["correct"]:
            continue
        if unit["subject"] == "CA167" and run == 5:
            continue
        event = run_events(run)[int(row["trial_index"]) - 1]
        onset = float(row["onset_s"])
        if abs(event["onset"] - onset) > .002 or event["code"] != int(row["stimulus_code"]):
            raise ValueError(f"Event table and retained trial mismatch: {key}")
        if len(event["offset"]) != 1:
            continue
        offset = 1000 * (event["offset"][0] - onset)
        next_onset = 1000 * (event["next"] - onset)
        if abs(offset - row["duration_s"] * 1000) <= 50 and next_onset > timing.SCORE_START:
            selected[key] = (run, row["duration_s"], offset, next_onset)
    return selected


def reference_components(rows, voltage):
    runs, durations, offsets, next_onsets = np.asarray(rows).T
    support = GRID_MS[None, :] < next_onsets[:, None]
    post = np.isin(GRID_MS, timing.TIME)
    onset = timing.raised_cosines(GRID_MS, *timing.BASIS[0])
    offset = timing.raised_cosines(GRID_MS[None, :] - offsets[:, None], *timing.BASIS[1])
    design = np.concatenate((np.broadcast_to(onset, (*support.shape, onset.shape[-1])), offset), axis=-1)
    totals = {str(d): {name: np.zeros(len(GRID_MS)) for name in ("counts", "observed", "onset", "offset")}
              for d in (.5, 1., 1.5)}
    for fold in (0, 1):
        test = runs % 2 == fold
        if set(durations[test]) != {.5, 1., 1.5} or test.sum() < 10:
            raise ValueError("Insufficient irrelevant trial support in one run split")
        train = support & ~test[:, None] & post[None, :]
        x = design[train]
        gram = x.T @ x + timing.PENALTY * np.eye(x.shape[-1])
        beta = linalg.solve(gram, x.T @ voltage[train], assume_a="pos")
        terms = {"observed": voltage[test], "onset": onset @ beta[:onset.shape[-1]],
                 "offset": offset[test] @ beta[onset.shape[-1]:]}
        for duration, values in totals.items():
            use = support[test] & (durations[test] == float(duration))[:, None]
            values["counts"] += use.sum(axis=0)
            for name, term in terms.items():
                values[name] += np.where(use, term, 0.).sum(axis=0)
    return {d: {k: (v.astype(int) if k == "counts" else v).tolist() for k, v in row.items()}
            for d, row in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--tasks", type=int, required=True)
    args = parser.parse_args()
    units = [(i, unit) for i, unit in enumerate(read_json(args.original / "manifest.json"), 1)
             if unit["modality"] == "eeg"]
    scorer = hashlib.sha256(Path(timing.__file__).read_bytes()).hexdigest()
    exporter = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for i, unit in units[args.task - 1::args.tasks]:
        filename = f"{i:03d}_eeg_{unit['subject']}.json"
        prior = read_json(args.original / "results" / filename)
        if unit != prior["unit"] or scorer != prior["timing_sha256"]:
            raise ValueError("Frozen native EEG manifest or timing code mismatch")
        if prior["timing"]["fit"] is None:
            continue
        references = reference_trials(unit)
        eeg, clock = timing.epoch_data(Path(unit["path"]), list(references), SITES)
        voltage = processed(eeg.mean(axis=1) * 1e6, clock, filter_trace=True)
        result = {"unit": unit, "clock_ms": GRID_MS.tolist(), "scorer_sha256": scorer,
                  "exporter_sha256": exporter, "n_irrelevant": len(references),
                  "durations": reference_components(list(references.values()), voltage)}
        path = args.out / filename
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("x") as out:
            json.dump(result, out, allow_nan=False)
        tmp.replace(path)
        print(unit["subject"], len(references), flush=True)


if __name__ == "__main__":
    main()
