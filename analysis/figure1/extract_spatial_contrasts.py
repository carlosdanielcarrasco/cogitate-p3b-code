"""Extract matching late EEG scalp and MEG source contrasts from saved outputs."""
import argparse
import json
from pathlib import Path

import mne
import numpy as np

from extract_evoked_panels import contrast, indexed
from amplitude_windows import half_max_window, interval_mean
from extract_meg_parietal import selected_sources


def scalp(root,bounds,cohort=None, *, no_press_bounds=None):
    eeg = indexed(root/"code/eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    people, maps, positions = [], [], []
    names = None
    for key, directory in eeg.items():
        if cohort is not None and key not in cohort:
            continue
        complete = json.loads((directory/"COMPLETE.json").read_text())
        if complete.get("no_eeg_recorded") or complete.get("status")=="skipped_no_eeg_recorded":
            continue
        evoked, differences, _ = contrast(directory,"eeg")
        if names is None:
            names = evoked.ch_names
        if evoked.ch_names != names:
            raise ValueError("Scalp channel order changed")
        times = evoked.times * 1000
        estimates = interval_mean(times, differences, bounds)
        if no_press_bounds is not None:
            estimates[1] = interval_mean(times, differences[1], no_press_bounds)
        maps.append(estimates * 1e6)
        montage=evoked.get_montage().get_positions()
        if montage["coord_frame"]!="head":
            raise ValueError(f"Expected a head-coordinate EEG montage for {key}")
        positions.append([montage["ch_pos"][channel] for channel in names])
        people.append(key)
    if (cohort is None and len(people)!=95) or (cohort is not None and set(people)!=cohort):
        raise ValueError("Unexpected EEG scalp map support")
    median=np.median(positions,axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Nonfinite EEG montage")
    return dict(eeg_subjects=people,eeg_channels=names,eeg_group_uV=np.mean(maps,axis=0),
                eeg_median_head_positions_m=median)


def source(root,bounds,parcels,cohort=None, *, no_press_bounds=None):
    template=root/"derivatives/meg_source_scale_20261206/fs_work"
    src = mne.read_source_spaces(template/"fsaverage/bem/source-oct6-src.fif",verbose="ERROR")
    labels=mne.read_labels_from_annot("fsaverage",parc="aparc",subjects_dir=template,verbose="ERROR")
    people, paths, maps = [], [], []
    for row,directory,lambda2 in selected_sources(root):
        if cohort is not None and (row["subject"],row["session"]) not in cohort:
            continue
        evokeds = {e.comment:e for e in mne.read_evokeds(directory/"stimulus-ave.fif",verbose="ERROR")}
        target = evokeds["target_minus_irrelevant"]
        nontarget = mne.combine_evoked([evokeds["relevant_nontarget"],evokeds["irrelevant"]],[1,-1])
        inverse = mne.minimum_norm.read_inverse_operator(directory/"meg-inv.fif",verbose="ERROR")
        morph = mne.read_source_morph(directory/"to-fsaverage-morph.h5")
        saved = mne.read_source_estimate(directory/"target_minus_irrelevant_MNE_fsaverage-stc.h5",
                                         subject="fsaverage")
        saved_mean = interval_mean(saved.times*1000,saved.data,bounds)
        estimates = []
        for evoked, interval in ((target, bounds), (nontarget, no_press_bounds or bounds)):
            field = interval_mean(evoked.times*1000,evoked.data,interval)
            averaged = mne.EvokedArray(field[:,None],evoked.info,tmin=interval[0]/1000,nave=evoked.nave)
            stc = morph.apply(mne.minimum_norm.apply_inverse(averaged,inverse,lambda2=lambda2,
                              method="MNE",pick_ori="normal",verbose="ERROR"))
            if len(stc.vertices)!=2 or any(not np.array_equal(v,s["vertno"]) for v,s in zip(stc.vertices,src)):
                raise ValueError(f"Unexpected fsaverage vertex order for {row['subject']}")
            estimates.append(stc.data[:,0])
        np.testing.assert_allclose(estimates[0],saved_mean,atol=2e-16,rtol=2e-5)
        maps.append(np.stack(estimates)*1e12)
        people.append(row["subject"])
        paths.append(str(directory))
    expected = 94 if cohort is None else len(cohort)
    if len(people)!=expected or len(set(people))!=expected:
        raise ValueError("Unexpected source reconstruction support")
    group = np.mean(maps,axis=0)
    output = dict(source_subjects=people,source_inputs=paths)
    for hemi, hemi_src, effect in zip(("lh","rh"),src,np.split(group,[len(src[0]["vertno"])],axis=1)):
        tris = np.asarray(hemi_src["use_tris"])
        used = np.unique(tris)
        cols = np.searchsorted(hemi_src["vertno"],used)
        if not np.array_equal(hemi_src["vertno"][cols],used):
            raise ValueError("Source mesh includes unestimated vertices")
        output[f"{hemi}_current_pAm"] = effect[:,cols]
        output[f"{hemi}_triangles"] = np.searchsorted(used,tris)
        vertices = np.concatenate([label.vertices for label in labels
                                   if label.hemi==hemi and label.name.rsplit("-",1)[0] in parcels])
        output[f"{hemi}_parietal"] = np.isin(used,vertices)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--windows",type=Path,required=True)
    parser.add_argument("--meg-waveforms",type=Path)
    parser.add_argument("--regions",type=Path,required=True)
    parser.add_argument("--cohort",type=Path)
    parser.add_argument("--no-press-windows", type=Path)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    windows=json.loads(args.windows.read_text())
    no_press=json.loads(args.no_press_windows.read_text()) if args.no_press_windows else {}
    cohort=({tuple(pair) for pair in json.loads(args.cohort.read_text())["participants"]}
            if args.cohort is not None else None)
    if args.meg_waveforms is None:
        meg_bounds=windows["MEG"]
    else:
        with np.load(args.meg_waveforms,allow_pickle=False) as waveforms:
            if "projected_fT" in waveforms:
                if cohort is not None and {tuple(pair) for pair in waveforms["subjects"]}!=cohort:
                    raise ValueError("MEG projection uses a different cohort from the maps")
                traces=waveforms["projected_fT"]
                meg_bounds=half_max_window(waveforms["times_s"]*1000,traces[:,0]-traces[:,2])["window_ms"]
            else:
                meg_bounds=waveforms["window_ms"].tolist()
    eeg_bounds=windows["EEG"]
    parcels=json.loads(args.regions.read_text())["Parietal"]
    data = dict(eeg_window_ms=eeg_bounds,meg_window_ms=meg_bounds,
                **scalp(args.root,eeg_bounds,cohort,no_press_bounds=no_press.get("EEG")),
                **source(args.root,meg_bounds,parcels,cohort,no_press_bounds=no_press.get("MEG")))
    if no_press:
        data.update(eeg_no_press_window_ms=no_press["EEG"],meg_no_press_window_ms=no_press["MEG"])
    with args.output.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**data)
    args.output.with_suffix(".tmp").replace(args.output)


if __name__=="__main__":
    main()
