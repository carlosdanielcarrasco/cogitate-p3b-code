"""Summarize the selected MEG source time courses and sensor evokeds for Figure 1."""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from extract_evoked_panels import contrast, indexed

WINDOW = (.400, .738)


def window(times):
    times = np.round(times, 8)
    return (times >= WINDOW[0]) & (times <= WINDOW[1])


def extract_sources(root):
    code = root / "code/meg_source_scale_20261206"
    derivatives = root / "derivatives/meg_source_scale_20261206"
    with (code / "manifest.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["subject"])
    cohort = [row["subject"] for row in rows]
    if len(cohort) != 94 or len(set(cohort)) != 94:
        raise ValueError("The active source analysis must have 94 unique participants")
    template = derivatives / "fs_work/fsaverage"
    sources = mne.read_source_spaces(template / "bem/source-oct6-src.fif", verbose="ERROR")
    values, selected_paths, times = [], [], None
    for row in rows:
        pointer = derivatives / "subjects" / row["fs_subject"] / "SELECTED_ATTEMPT.json"
        selected = json.loads(pointer.read_text())
        if selected["subject"] != row["subject"] or selected["lambda2"] != 1 / 9:
            raise ValueError(f"Unexpected selected reconstruction in {pointer}")
        data_path = Path(selected["output"]) / "target_minus_irrelevant_dSPM_fsaverage-stc.h5"
        stc = mne.read_source_estimate(data_path, subject="fsaverage")
        if times is None:
            times = stc.times
        if not np.array_equal(stc.times, times) or any(
            not np.array_equal(vertices, source["vertno"]) for vertices, source in zip(stc.vertices, sources)
        ):
            raise ValueError(f"Unexpected source geometry or time grid in {data_path}")
        values.append(stc.data[:, window(times)].mean(axis=1))
        selected_paths.append(str(data_path))
    group = np.mean(values, axis=0)
    data = {"source_subjects": cohort, "source_inputs": selected_paths, "source_samples_s": times[window(times)]}
    for hemi, source, effect in zip(("lh", "rh"), sources, np.split(group, [len(sources[0]["vertno"])])):
        tris = np.asarray(source["use_tris"])
        used = np.unique(tris)
        indices = np.searchsorted(source["vertno"], used)
        if not np.array_equal(source["vertno"][indices], used):
            raise ValueError("Source mesh includes unestimated vertices")
        data[f"{hemi}_effect"] = effect[indices]
        data[f"{hemi}_triangles"] = np.searchsorted(used, tris)
    return data


def extract_sensor(root):
    code = root / "code"
    eeg = indexed(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    meg = indexed(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    people, samples = [], []
    for key, directory in eeg.items():
        complete = json.loads((directory / "COMPLETE.json").read_text())
        if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
            continue
        evoked, field, baseline = contrast(meg[key], "mag")
        gfp = field.std(axis=1) * 1e15
        gfp -= gfp[:, baseline].mean(axis=1, keepdims=True)
        samples.append(gfp[:, window(evoked.times)].mean(axis=1))
        people.append(key)
    if len(people) != 95:
        raise ValueError("Expected 95 participants with EEG and MEG")
    return {"sensor_subjects": people, "sensor_window_gfp_fT": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    output = dict(window_s=WINDOW, **extract_sources(args.root), **extract_sensor(args.root))
    with args.output.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **output)
    args.output.with_suffix(".tmp").replace(args.output)


if __name__ == "__main__":
    main()
