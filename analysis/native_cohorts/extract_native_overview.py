"""Build the independent-modality Figure 1 intermediates from frozen evokeds."""
import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

from amplitude_windows import half_max_window
from analyze_role import SITES
from extract_evoked_panels import BASELINE, CONDITIONS, indexed
from extract_meg_waveforms import extract as meg_waveforms
from extract_spatial_contrasts import scalp, source


def eeg_waveforms(root):
    subjects, data = [], []
    clock = None
    support = indexed(root/"code/eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    for key, directory in sorted(support.items()):
        complete = json.loads((directory/"COMPLETE.json").read_text())
        if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
            continue
        evokeds = {e.comment:e for e in mne.read_evokeds(directory/"stimulus-ave.fif",verbose="ERROR")}
        if set(evokeds) != set(CONDITIONS):
            raise ValueError(f"Unexpected EEG conditions for {key}")
        waves = []
        for role in CONDITIONS:
            evoked = evokeds[role].pick(SITES)
            if clock is None:
                clock = evoked.times
            if not np.array_equal(clock,evoked.times) or evoked.info["bads"]:
                raise ValueError(f"Unexpected EEG channels or time grid for {key}")
            waves.append(evoked.data.mean(axis=0)*1e6)
        waves = np.stack(waves)
        baseline = (clock >= BASELINE[0]-1e-9) & (clock <= BASELINE[1]+1e-9)
        subjects.append(key)
        data.append(waves-waves[:,baseline].mean(axis=-1,keepdims=True))
    return dict(subjects=subjects,times=clock,waveforms_uV=np.stack(data),roles=CONDITIONS)


def envelope(times, waveforms):
    return half_max_window(times*1000,waveforms[:,0]-waveforms[:,2])["window_ms"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--regions",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    eeg=eeg_waveforms(args.root)
    meg=meg_waveforms(args.root,native=True)
    if len(eeg["subjects"]) != 95 or len(meg["subjects"]) != 100:
        raise ValueError("Unexpected cohort sizes in canonical EEG or MEG index")
    eeg_bounds=envelope(eeg["times"],eeg["waveforms_uV"])
    meg_bounds=envelope(meg["times_s"],meg["projected_fT"])
    np.savez_compressed(args.out/"eeg_waveforms.npz",**eeg)
    np.savez_compressed(args.out/"meg_waveforms.npz",**meg)
    parcels=json.loads(args.regions.read_text())["Parietal"]
    maps=dict(eeg_window_ms=eeg_bounds,meg_window_ms=meg_bounds,
              **scalp(args.root,eeg_bounds),**source(args.root,meg_bounds,parcels))
    if {tuple(person) for person in maps["eeg_subjects"]} != {tuple(person) for person in eeg["subjects"]}:
        raise ValueError("EEG sensor waveforms and maps use different participants")
    np.savez_compressed(args.out/"spatial.npz",**maps)
    (args.out/"COMPLETE.json").write_text(json.dumps({
        "n_eeg":len(eeg["subjects"]),"n_meg":len(meg["subjects"]),
        "n_meg_source":len(maps["source_subjects"]),
        "eeg_window_ms":eeg_bounds,"meg_window_ms":meg_bounds,
        "exporter_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    },indent=2)+"\n")


if __name__=="__main__":
    main()
