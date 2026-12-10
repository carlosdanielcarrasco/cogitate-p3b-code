"""Extract a parietal MEG source waveform from frozen condition evokeds and inverses."""
import argparse
import csv
import json
from pathlib import Path

import mne
import numpy as np

from amplitude_windows import half_max_window

ROLES = ("Relevant target","Relevant non-target","Irrelevant")
COMMENTS = ("target","relevant_nontarget","irrelevant")
ALIGNMENT_MS = (250,750)


def selected_sources(root):
    base = root/"derivatives/meg_source_scale_20261206"
    with (root/"code/meg_source_scale_20261206/manifest.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream),key=lambda row:row["subject"])
    if len(rows)!=94 or len({row["subject"] for row in rows})!=94:
        raise ValueError("Expected 94 selected source reconstructions")
    for row in rows:
        pointer = base/"subjects"/row["fs_subject"]/"SELECTED_ATTEMPT.json"
        selected = json.loads(pointer.read_text())
        if selected["subject"]!=row["subject"] or selected["lambda2"]!=1/9:
            raise ValueError(f"Unexpected selected inverse in {pointer}")
        yield row, Path(selected["output"]), selected["lambda2"]


def source_parcels(root, parcels):
    subjects_dir=root/"derivatives/source_after_eeg_20261205/freesurfer"
    records, people, provenance = [], [], []
    times = None
    expected = sorted(f"{parcel}-{side}" for parcel in parcels for side in ("lh","rh"))
    for row,directory,lambda2 in selected_sources(root):
        entries = {entry.comment:entry for entry in mne.read_evokeds(directory/"stimulus-ave.fif",
                                                                     verbose="ERROR")}
        inverse = mne.minimum_norm.read_inverse_operator(directory/"meg-inv.fif",verbose="ERROR")
        labels = mne.read_labels_from_annot(row["fs_subject"],parc="aparc",
                                          subjects_dir=subjects_dir,verbose="ERROR")
        labels = sorted((label for label in labels if label.name in expected),key=lambda label:label.name)
        if [label.name for label in labels]!=expected:
            raise ValueError(f"Missing parietal labels in {directory}")
        conditions = []
        for comment in COMMENTS:
            evoked = entries[comment]
            if times is None:
                times = np.round(evoked.times*1000,8)
            if not np.array_equal(np.round(evoked.times*1000,8),times):
                raise ValueError(f"Unexpected sample grid in {directory}")
            stc = mne.minimum_norm.apply_inverse(evoked,inverse,lambda2=lambda2,
                                               method="MNE",pick_ori="normal",verbose="ERROR")
            conditions.append(mne.extract_label_time_course(stc,labels,inverse["src"],mode="mean_flip",
                                                           allow_empty=False,verbose="ERROR")*1e12)
        people.append(row["subject"])
        provenance.append(str(directory))
        records.append(conditions)
    return np.asarray(records),np.asarray(times),people,provenance,expected


def align_parcels(records,times):
    trial = (times>=ALIGNMENT_MS[0]) & (times<ALIGNMENT_MS[1])
    individually = (records[:,0]-records[:,2])[:,:,trial].mean(axis=-1)
    # The participant presented in the waveform contributes no data to their parcel signs.
    training = individually.sum(axis=0)-individually
    signs = np.where(training<0,-1.,1.)
    return (records*signs[:,None,:,None]).mean(axis=2), signs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("regions",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    mne.set_log_level("ERROR")
    parcels = json.loads(args.regions.read_text())["Parietal"]
    raw,times,people,paths,labels=source_parcels(args.root,parcels)
    data, signs = align_parcels(raw,times)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite parietal waveforms")
    window = half_max_window(times,data[:,0]-data[:,2])
    with (args.output/"meg_parietal.npz").open("xb") as stream:
        np.savez_compressed(stream,subjects=people,inputs=paths,roles=ROLES,time_ms=times,
                            parcel_names=labels,waveforms_pAm=data,signs=signs,alignment_ms=ALIGNMENT_MS,
                            window_ms=window["window_ms"])
    print(json.dumps(window))


if __name__=="__main__":
    main()
