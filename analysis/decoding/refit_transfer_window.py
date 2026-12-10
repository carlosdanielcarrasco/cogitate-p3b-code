"""Fit EEG and whole-cortex MEG Haufe patterns in a shared decoding FWHM."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from eeg_role_transfer import run_subject
import numpy as np
from matched_cohort import TIMES, pairing
from whole_cortex_meg import meg_haufe_pattern


def transfer_fwhm(estimates):
    """Find the contiguous half-height interval around the peak above chance."""
    curve = np.diagonal(estimates, axis1=-2, axis2=-1).mean(axis=(0, 1, 2))
    peak = int(np.argmax(curve))
    half = .50 + (curve[peak] - .50) / 2
    below_left = np.flatnonzero(curve[:peak] < half)
    below_right = np.flatnonzero(curve[peak:] < half)
    if curve[peak] <= .50 or not len(below_left) or not len(below_right):
        raise ValueError("The transfer curve must have an above-chance peak and two half-height crossings")
    lower = below_left[-1]
    upper = peak + below_right[0]
    start = np.interp(half, curve[lower:lower + 2], TIMES[lower:lower + 2])
    stop = np.interp(half, curve[upper - 1:upper + 1][::-1], TIMES[upper - 1:upper + 1][::-1])
    return dict(window_ms=[float(start), float(stop)], peak_ms=int(TIMES[peak]),
                peak_accuracy=float(curve[peak]), half_maximum_accuracy=float(half),
                rule="Equal-weight EEG and MEG mean across matched participants and transfer directions")


@contextmanager
def staged_epochs(location):
    """Copy the epoch and trial tables to a local folder for MNE's random reads."""
    original = Path(location)
    with TemporaryDirectory(prefix="cogitate-epoch-") as temporary:
        local = Path(temporary) / original.parent.name / original.name
        local.mkdir(parents=True)
        for file in ("stimulus_retained_trials.csv", "stimulus_trial_qc.csv"):
            copyfile(original / file, local / file)
        for epoch in original.glob("stimulus*epo*.fif"):
            copyfile(epoch, local / epoch.name)
        yield local


def local_eeg(location, window):
    with staged_epochs(location) as local:
        return run_subject(local, 1, 2, True, pattern_window=window)


def local_meg(unit, meg_path, source_root, window):
    """Resolve the preserved local epoch and source files from the cluster manifest."""
    subject = unit["subject"]
    local = dict(unit, meg=meg_path)
    local["subjects_dir"] = str(source_root / "source_after_eeg_20261205/freesurfer")
    pointer = source_root / "meg_source_scale_20261206/subjects" / f"sub-{subject}" / "SELECTED_ATTEMPT.json"
    local["pointer"] = str(pointer)
    selected = json.loads(pointer.read_text())
    directory = pointer.parent / Path(selected["output"]).name
    for f in (directory / "meg-inv.fif", directory / "stimulus-ave.fif", Path(local["meg"]) / "stimulus-epo.fif"):
        if not f.is_file():
            raise FileNotFoundError(f)
    with staged_epochs(meg_path) as epochs:
        local["meg"] = str(epochs)
        return meg_haufe_pattern(local, directory, window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eeg", "whole_meg", "regional", "manifest", "source_root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--modality", choices=("both", "eeg", "meg"), default="both")
    args = parser.parse_args()
    people, estimates, _, _, _ = pairing(args.eeg / "full_epoch_accuracy_participants",
                                           args.whole_meg, args.regional)
    method = transfer_fwhm(estimates)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.output / "window.json"
    if metadata.exists() and json.loads(metadata.read_text()) != method:
        raise ValueError(f"Refit window differs from the existing output in {args.output}")
    metadata.write_text(json.dumps(method, indent=2))
    print(method, flush=True)
    window = tuple(method["window_ms"])
    inventory = json.loads((args.eeg / "epoch_paths.json").read_text())
    units = {unit["subject"]: unit for unit in json.loads(args.manifest.read_text())}
    locations = {Path(path).parent.name.removeprefix("sub-"): path for path in inventory["eeg"]}
    meg_locations = {Path(path).parent.name.removeprefix("sub-"): path for path in inventory["meg"]}
    eeg_output = args.output / "eeg"
    meg_output = args.output / "meg"
    eeg_output.mkdir(exist_ok=True)
    meg_output.mkdir(exist_ok=True)
    completed = 0
    errors = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        futures = {}
        for person in people[:args.pilot]:
            eeg_file = eeg_output / f"{person}.json"
            meg_file = meg_output / f"{person}.json"
            if args.modality != "meg" and not eeg_file.exists():
                job = workers.submit(local_eeg, locations[person], window)
                futures[job] = eeg_file
            if args.modality != "eeg" and not meg_file.exists():
                job = workers.submit(local_meg, units[person], meg_locations[person],
                                     args.source_root, window)
                futures[job] = meg_file
        for future in as_completed(futures):
            path = futures[future]
            try:
                result = future.result()
            except Exception as error:
                errors[str(path)] = repr(error)
                print(f"{path.parent.name} {path.stem}: {error!r}", flush=True)
                continue
            result["transfer_window_ms"] = window
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result))
            temporary.replace(path)
            completed += 1
            if completed % 12 == 0 or completed == len(futures):
                print(f"{completed}/{len(futures)} refits completed", flush=True)
    if errors:
        (args.output / f"errors_{args.modality}.json").write_text(json.dumps(errors, indent=2))
        raise RuntimeError(f"{len(errors)} refits failed.")


if __name__ == "__main__":
    main()
