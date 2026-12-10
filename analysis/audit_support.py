"""Inventory P3b analysis support without reading neural waveforms or writing inputs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


RELEVANT = "relevant non-target"
IRRELEVANT = "irrelevant"
TARGET = "relevant target"


def read_table(path, delimiter=","):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def read_json(path):
    return json.loads(path.read_text())


def truth(value):
    if str(value).lower() not in {"true", "false", "1", "0"}:
        raise ValueError(f"Unrecognized Boolean: {value!r}")
    return str(value).lower() in {"true", "1"}


def key_rows(rows):
    keyed = {row["trial_key"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate trial keys")
    return keyed


def number(value):
    return float(value) if value not in {None, "", "n/a", "nan"} else float("nan")


def duration_seconds(value):
    return float(value[:-2]) / 1000 if value.endswith("ms") else float(value)


def target_timing(rows):
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["run"]].append((row["duration_s"], row["rt_s"]))
    return {
        run: {
            "trials": len(pairs),
            "duration_counts_s": dict(Counter(d for d, _ in pairs)),
            "rt_quantiles_s": np.quantile([rt for _, rt in pairs], [0, .25, .5, .75, 1]).tolist(),
            "press_before_nominal_offset": sum(rt < duration for duration, rt in pairs),
            "press_after_common_epoch": sum(rt > 2 for _, rt in pairs),
        }
        for run, pairs in sorted(by_run.items())
    }


def summarize(rows):
    a = [r for r in rows if r["role"] == RELEVANT and r["correct"]]
    b = [r for r in rows if r["role"] == IRRELEVANT and r["correct"]]
    support = {}
    for fields in [("category", "identity"), ("category", "identity", "orientation", "duration_s")]:
        count_a = Counter(tuple(r[f] for f in fields) for r in a)
        count_b = Counter(tuple(r[f] for f in fields) for r in b)
        shared = count_a.keys() & count_b.keys()
        holdout = {}
        for run in sorted({r["run"] for r in a + b}):
            counts = []
            for is_test in [False, True]:
                counts.append([
                    Counter(tuple(r[f] for f in fields) for r in role if (r["run"] == run) == is_test)
                    for role in [a, b]
                ])
            holdout[run] = len(set.intersection(*(set(count) for pair in counts for count in pair)))
        support["identity" if len(fields) == 2 else "identity_orientation_duration"] = {
            "shared_cells": len(shared),
            "balanced_trials_per_role_upper_bound": sum(min(count_a[k], count_b[k]) for k in shared),
            "shared_cells_in_both_training_and_test_by_held_out_run": holdout,
        }
    targets = [r for r in rows if r["role"] == TARGET and r["correct"] and 0 < r["rt_s"] < np.inf]
    return {
        "retained_by_role": dict(Counter(r["role"] for r in rows)),
        "correct_or_response_eligible_by_role": dict(Counter(r["role"] for r in rows if r["correct"])),
        "no_press_support": support,
        "target_timing_by_run": target_timing(targets),
    }


def summarize_ieeg(directory):
    table = read_table(directory / "trials.csv")
    disk_offset_fields = sorted(k for k in table[0] if "offset" in k.lower())
    rows = [
        dict(r, role=r["condition"].lower(), correct=truth(r["correct"]),
             duration_s=duration_seconds(r["duration"]), rt_s=number(r["rt"]))
        for r in table
    ]
    with np.load(directory / "voltage_200hz.npz", allow_pickle=False) as data:
        bins = data["bins"]
        mask = data["mask"]
        valid = data["event_valid"]
        eligible = data["historical_contact_eligible"]
        if (not np.array_equal(data["trial_indices"], np.arange(len(rows)))
                or mask.shape != (len(bins), len(rows))
                or valid.shape != (len(rows),) or eligible.shape != bins.shape):
            raise ValueError("iEEG mask and trial axes disagree")
    if any(not np.isfinite(number(r["onset"])) for r, use in zip(rows, valid) if use):
        raise ValueError("Timing-valid iEEG trial has missing onset")
    regions = {}
    for region in sorted(set(bins[eligible])):
        region_mask = mask[eligible & (bins == region)] & valid
        regions[str(region)] = {
            "historical_contacts": len(region_mask),
            "any_contact_support": summarize([r for r, use in zip(rows, region_mask.any(axis=0)) if use]),
            "all_region_contacts_support": summarize(
                [r for r, use in zip(rows, region_mask.all(axis=0)) if use]),
        }
    if not eligible.any():
        raise ValueError("No historical iEEG contacts")
    return {
        "historical_contacts": int(eligible.sum()),
        "event_table_offset_fields": disk_offset_fields,
        "regions": regions,
        "any_historical_contact_support": summarize(
            [r for r, use in zip(rows, mask[eligible].any(axis=0) & valid) if use]),
    }


def retained(directory):
    rows = key_rows(read_table(directory / "stimulus_retained_trials.csv"))
    qc = key_rows(read_table(directory / "stimulus_trial_qc.csv"))
    if rows.keys() != {key for key, row in qc.items() if truth(row["retained"])}:
        raise ValueError("Retained table differs from QC mask")
    for row in rows.values():
        role = row["role"].lower()
        count = int(row["response_count"])
        rt = number(row["first_response_rt_s"])
        if not np.isfinite(number(row["onset_s"])):
            raise ValueError("Nonfinite M/EEG onset")
        row.update(role=role, duration_s=duration_seconds(row["duration_s"]), rt_s=rt,
                   correct=(count == 1 and 0 < rt < np.inf) if role == TARGET else count == 0)
    return rows


def verified_pairs(meg, eeg, directory):
    pairs = key_rows(read_table(directory / "paired_trial_qc.csv"))
    shared = {key for key, row in pairs.items() if truth(row["paired_retained"])}
    if shared != (meg.keys() & eeg.keys()):
        raise ValueError("Paired-trial record differs from independent retained sets")
    for key in shared:
        for field in ["role", "category", "identity", "orientation", "duration_s", "response_count"]:
            if meg[key][field] != eeg[key][field]:
                raise ValueError(f"Paired trial {key} disagrees on {field}")
    rt_deltas = [
        abs(eeg[key]["rt_s"] - meg[key]["rt_s"])
        for key in shared if np.isfinite(eeg[key]["rt_s"]) and np.isfinite(meg[key]["rt_s"])
    ]
    return {
        "EEG": summarize([eeg[key] for key in sorted(shared)]),
        "MEG": summarize([meg[key] for key in sorted(shared)]),
        "both_rt_finite": len(rt_deltas),
        "max_abs_eeg_meg_rt_difference_s": max(rt_deltas, default=None),
        "rt_missing_in_only_one_stream": sum(
            bool(np.isfinite(eeg[key]["rt_s"]) != np.isfinite(meg[key]["rt_s"])) for key in shared),
    }


def offset_audit(bids, subject, session, retained_rows):
    by_run = defaultdict(list)
    for row in retained_rows.values():
        by_run[row["run"]].append(row)
    summary = {}
    for run, rows in sorted(by_run.items()):
        prefix = f"sub-{subject}_ses-{session}_task-dur_run-{int(run):02d}"
        path = bids / f"sub-{subject}" / f"ses-{session}" / "meg" / f"{prefix}_events.tsv"
        if not path.is_file():
            summary[run] = {"missing_events_file": str(path), "retained": len(rows)}
            continue
        events = read_table(path, "\t")
        groups = []
        current = None
        for event in events:
            code = int(event["value"])
            if 1 <= code <= 80:
                current = [event, []]
                groups.append(current)
            elif 161 <= code <= 200:
                current = None
            elif code == 96 and current is not None:
                current[1].append(float(event["onset"]))
        deviations = []
        unmatched = no_unique_offset = 0
        for row in rows:
            index = int(row["trial_index"]) - 1
            onset = float(row["onset_s"])
            if (index >= len(groups) or int(groups[index][0]["value"]) != int(row["stimulus_code"])
                    or abs(float(groups[index][0]["onset"]) - onset) > 0.002):
                unmatched += 1
                continue
            offsets = groups[index][1]
            if len(offsets) != 1 or offsets[0] <= onset:
                no_unique_offset += 1
                continue
            deviations.append(abs(offsets[0] - onset - row["duration_s"]))
        summary[run] = {
            "retained": len(rows), "unique_measured_offset": len(deviations),
            "unmatched_onset": unmatched, "no_unique_offset": no_unique_offset,
            "max_abs_nominal_offset_difference_s": max(deviations, default=None),
        }
    return summary


def output_index(path):
    rows = read_table(path)
    index = {(row["subject"], row["session"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate participant/session in {path}")
    return index


def summarize_wynton(root):
    code = root / "code"
    meg_index = output_index(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    eeg_index = output_index(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    if not eeg_index.keys() <= meg_index.keys():
        raise ValueError("EEG index contains participant/session absent from canonical MEG index")
    source_name = "meg_source_scale_20261206"
    sources = output_index(code / source_name / "manifest.csv")
    if not sources.keys() <= meg_index.keys():
        raise ValueError("Source manifest contains participant/session absent from canonical MEG index")
    result = {}
    for (subject, session), record in meg_index.items():
        key = (subject, session)
        meg_dir = Path(record["output_directory"])
        meg = retained(meg_dir)
        unit = {
            "MEG": summarize(list(meg.values())),
            "MEG_measured_offsets": offset_audit(root / "data/meeg", subject, session, meg),
        }
        if key in eeg_index:
            eeg_record = eeg_index[key]
            directory = Path(eeg_record["output_directory"])
            if Path(eeg_record["meg_directory"]) != meg_dir:
                raise ValueError(f"{subject}/{session}: canonical MEG path disagrees with EEG index")
            complete = read_json(directory / "COMPLETE.json")
            if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
                unit["EEG_status"] = "skipped_no_eeg_recorded"
            else:
                eeg = retained(directory)
                unit["EEG"] = summarize(list(eeg.values()))
                unit["verified_paired"] = verified_pairs(meg, eeg, directory)
        if key in sources:
            source = sources[key]
            if Path(source["meg_dir"]) != meg_dir:
                raise ValueError(f"{subject}/{session}: canonical MEG path disagrees with source manifest")
            pointer = (root / "derivatives" / source_name / "subjects" /
                       source["fs_subject"] / "SELECTED_ATTEMPT.json")
            selected = read_json(pointer)
            attempt = Path(selected["output"])
            if selected["subject"] != subject or read_json(attempt / "COMPLETE.json") != selected:
                raise ValueError(f"{subject}/{session}: inconsistent selected source attempt")
            if key_rows(read_table(attempt / "trials.csv")).keys() != meg.keys():
                raise ValueError(f"{subject}/{session}: selected source trial keys differ from canonical MEG")
            unit["selected_meg_source"] = {"path": str(attempt), "fit": selected.get("fit")}
        result[f"{subject}/{session}"] = unit
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ieeg", type=Path, required=True, help="Existing 200 Hz iEEG voltage derivative")
    parser.add_argument("--wynton-root", type=Path, help="Audit canonical M/EEG indexes and source attempts")
    parser.add_argument("--pilot-reference", type=Path, help="Locally saved paired validation outputs")
    parser.add_argument("--pilot-bids", type=Path, help="Locally saved raw MEG BIDS event fixture")
    args = parser.parse_args()
    manifest = read_json(args.ieeg / "COHORT_COMPLETE.json")
    subjects = [entry["subject"] for entry in manifest["subjects"]]
    if len(set(subjects)) != len(subjects) or len(subjects) != manifest["participants"]:
        raise ValueError("Unexpected iEEG manifest participant roster")
    report = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if __file__ != "<stdin>" else None,
        "inputs": {key: str(value) for key, value in vars(args).items() if value is not None},
        "definitions": {
            "M/EEG_correct_proxy": "zero logged presses for non-targets; one logged press with finite positive RT for targets",
            "iEEG_eligibility": "correct flag, event_valid, historical contact eligibility and artifact mask; no voltage loaded",
            "matching": "counts of usable shared cells and balanced trial upper bounds; no significance or exchangeability implied",
            "offsets": "M/EEG measured trigger 96 checked separately; iEEG uses nominal durations and inventories any recorded offset fields",
        },
        "iEEG": {subject: summarize_ieeg(args.ieeg / subject) for subject in subjects},
    }
    if args.wynton_root:
        report["MEEG"] = summarize_wynton(args.wynton_root)
    if args.pilot_reference:
        suffix = Path("sub-CA151/ses-1")
        meg = retained(args.pilot_reference / "meg" / suffix)
        eeg_dir = args.pilot_reference / "eeg" / suffix
        report["local_pilot_pair"] = verified_pairs(meg, retained(eeg_dir), eeg_dir)
    if args.pilot_bids:
        events = args.pilot_bids / "sub-CB051/ses-1/meg/sub-CB051_ses-1_task-dur_run-02_events.tsv"
        fixture = {}
        current = None
        for event in read_table(events, "\t"):
            code = int(event["value"])
            if 1 <= code <= 80:
                i = len(fixture) + 1
                if i == 9:
                    break
                current = dict(run="02", trial_index=i, onset_s=event["onset"],
                               stimulus_code=event["value"])
            elif current is not None and code in {151, 152, 153}:
                current["duration_s"] = (code - 150) * .5
                fixture[str(i)] = current
                current = None
        report["local_offset_fixture"] = offset_audit(args.pilot_bids, "CB051", "1", fixture)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
