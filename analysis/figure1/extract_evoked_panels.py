"""Extract descriptive EEG scalp and MEG sensor summaries from frozen evokeds."""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

CONDITIONS = ("Relevant target", "Relevant non-target", "Irrelevant")
BASELINE = (-0.2, 0.0)
CONTRASTS = CONDITIONS[:2]


def indexed(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(row["subject"], row["session"]): Path(row["output_directory"]) for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate participant/session in {path}")
    return index


def contrast(directory, kind):
    path = directory / "stimulus-ave.fif"
    entries = mne.read_evokeds(path, verbose="ERROR")
    evokeds = {e.comment: e for e in entries}
    if len(entries) != len(CONDITIONS) or set(evokeds) != set(CONDITIONS):
        raise ValueError(f"Unexpected evoked conditions in {path}")
    by_role = {role: evoked.copy().pick(kind) for role, evoked in evokeds.items()}
    reference = by_role[CONDITIONS[-1]]
    time = reference.times
    if any(evoked.ch_names != reference.ch_names or evoked.info["bads"]
           or not np.array_equal(evoked.times, time) for evoked in by_role.values()):
        raise ValueError(f"Unexpected channel or sample axes in {path}")
    difference = np.stack([by_role[role].data - reference.data for role in CONTRASTS])
    baseline = (time >= BASELINE[0] - 1e-9) & (time <= BASELINE[1] + 1e-9)
    difference -= difference[:, :, baseline].mean(axis=-1, keepdims=True)
    if not np.isfinite(difference).all():
        raise ValueError(f"Nonfinite evoked data in {path}")
    return reference, difference, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--map-time", type=float, required=True)
    args = parser.parse_args()
    code = args.root / "code"
    eeg = indexed(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    meg = indexed(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    ids, scalp, positions, gfp = [], [], [], []
    names = times = mag_names = None
    for key, directory in eeg.items():
        complete = json.loads((directory / "COMPLETE.json").read_text())
        if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
            continue
        eeg_evoked, difference, _ = contrast(directory, "eeg")
        meg_evoked, field, baseline = contrast(meg[key], "mag")
        if names is None:
            names, times, mag_names = eeg_evoked.ch_names, eeg_evoked.times, meg_evoked.ch_names
        if (names != eeg_evoked.ch_names or mag_names != meg_evoked.ch_names
                or not np.array_equal(times, eeg_evoked.times)
                or not np.array_equal(times, meg_evoked.times)):
            raise ValueError(f"Participant {key} differs in channel order or time grid")
        index = int(np.argmin(np.abs(times - args.map_time)))
        if abs(times[index] - args.map_time) > 1e-6:
            raise ValueError("Requested scalp snapshot time is off grid")
        montage = eeg_evoked.get_montage().get_positions()
        xyz = np.array([montage["ch_pos"][name] for name in names])
        if montage["coord_frame"] != "head" or not np.isfinite(xyz).all():
            raise ValueError(f"Missing head-frame montage for {key}")
        # GFP is a spatial standard deviation, computed within each subject first.
        spread = field.std(axis=1) * 1e15
        gfp.append(spread - spread[:, baseline].mean(axis=1, keepdims=True))
        scalp.append(difference[:, :, index] * 1e6)
        positions.append(xyz)
        ids.append(list(key))
    if len(ids) != 95:
        raise ValueError(f"Expected 95 simultaneous participants, found {len(ids)}")
    median_xyz = np.median(positions, axis=0)
    result = dict(
        participants=ids, baseline_s=BASELINE, map_time_s=float(times[index]),
        eeg_channel_names=names, eeg_median_head_positions_m=median_xyz.tolist(),
        eeg_max_montage_distance_from_median_m=float(np.linalg.norm(
            np.array(positions)-median_xyz, axis=-1).max()),
        contrasts=[f"{role} − Irrelevant" for role in CONTRASTS],
        scalp_contrast_uV=np.mean(scalp, axis=0).tolist(),
        meg_channel_count=len(mag_names), times_s=times.tolist(),
        meg_gfp_mean_fT=np.mean(gfp, axis=0).tolist(),
        meg_gfp_sem_fT=(np.std(gfp, axis=0, ddof=1) / np.sqrt(len(gfp))).tolist(),
        trial_support="Modality-native retained trials from stimulus-ave.fif, pooled over durations",
        weighting="Equal participant weighting",
        source_indexes=[str(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv"),
                        str(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")],
        mne_version=mne.__version__,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
