"""Project saved MEG condition averages onto an independent signed sensor pattern."""
import argparse
import json
from pathlib import Path

import mne
import numpy as np

from extract_evoked_panels import BASELINE, CONDITIONS, indexed
from extract_overview import WINDOW, window

TEMPLATE_S = (.250, .750)


def weights(patterns):
    """Each participant is projected using the average pattern of the other participants."""
    template = patterns.sum(axis=0) - patterns
    norms = np.linalg.norm(template,axis=1,keepdims=True)
    if np.any(norms == 0):
        raise ValueError("A held-out template has zero norm")
    return template / (norms * np.sqrt(patterns.shape[1]))


def jackknife_covariance(patterns, window_fields):
    """Refit all leave-one-out templates after each participant deletion."""
    contrasts = window_fields[:,:2] - window_fields[:,2:3]
    n = len(patterns)
    replicates = np.empty((n,2))
    for omitted in range(n):
        keep = np.arange(n) != omitted
        projected = np.einsum("ic,ikc->ik",weights(patterns[keep]),contrasts[keep])
        replicates[omitted] = projected.mean(axis=0)
    centered = replicates - replicates.mean(axis=0)
    return (n-1)/n * np.einsum("ij,ik->jk",centered,centered)


def extract(root,cohort=None,*,native=False):
    code = root / "code"
    eeg = indexed(code / "eeg_resume_20261205/EEG_OUTPUT_INDEX.csv")
    meg = indexed(code / "meg_repair_20261205/MEG_OUTPUT_INDEX.csv")
    people, paths, examples = [], [], []
    times, channels = None, None
    for key in meg if native else eeg:
        if cohort is not None and key not in cohort:
            continue
        if not native:
            complete = json.loads((eeg[key] / "COMPLETE.json").read_text())
            if complete.get("no_eeg_recorded") or complete.get("status") == "skipped_no_eeg_recorded":
                continue
        path = meg[key] / "stimulus-ave.fif"
        evokeds = mne.read_evokeds(path,verbose="ERROR")
        if len(evokeds)!=3 or {evoked.comment for evoked in evokeds}!=set(CONDITIONS):
            raise ValueError(f"Unexpected MEG conditions in {path}")
        parents = {evoked.comment:evoked.pick("mag") for evoked in evokeds}
        reference = parents[CONDITIONS[2]]
        if times is None:
            times, channels = reference.times, reference.ch_names
        if any(evoked.ch_names!=channels or not np.array_equal(evoked.times,times)
               or evoked.info["bads"] for evoked in parents.values()):
            raise ValueError(f"Unexpected magnetometer or time axes in {path}")
        parents_fT = np.stack([parents[name].data for name in CONDITIONS]) * 1e15
        baseline = (times>=BASELINE[0]-1e-9) & (times<=BASELINE[1]+1e-9)
        parents_fT -= parents_fT[:,:,baseline].mean(axis=-1,keepdims=True)
        examples.append(parents_fT)
        people.append(key)
        paths.append(str(path))
    expected = len(meg) if native else 95
    if (cohort is None and len(people)!=expected) or (cohort is not None and set(people)!=cohort) or len(channels)!=102:
        raise ValueError("Unexpected participant or magnetometer support")
    examples = np.stack(examples)
    if not np.isfinite(examples).all():
        raise ValueError("Nonfinite MEG condition evokeds")
    clock = np.round(times,8)
    training = (clock>=TEMPLATE_S[0]) & (clock<TEMPLATE_S[1])
    patterns = (examples[:,0]-examples[:,2])[:,:,training].mean(axis=-1)
    projection = weights(patterns)
    projected = np.einsum("ic,ikct->ikt",projection,examples)
    # Verify that subtracting the projected conditions recovers the projected difference fields.
    differences = np.einsum("ic,ikct->ikt",projection,examples[:,:2]-examples[:,2:3])
    np.testing.assert_allclose(differences,projected[:,:2]-projected[:,2:3],rtol=0,atol=1e-10)
    window_fields = examples[:,:,:,window(times)].mean(axis=-1)
    covariance = jackknife_covariance(patterns,window_fields)
    return dict(subjects=people,inputs=paths,roles=CONDITIONS,times_s=times,
                projected_fT=projected,window_s=WINDOW,template_s=TEMPLATE_S,
                window_jackknife_se_fT=np.sqrt(np.diag(covariance)),
                window_jackknife_covariance_fT2=covariance)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cohort",type=Path)
    args=parser.parse_args()
    cohort = ({tuple(pair) for pair in json.loads(args.cohort.read_text())["participants"]}
              if args.cohort is not None else None)
    with args.output.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**extract(args.root,cohort))
    args.output.with_suffix(".tmp").replace(args.output)


if __name__=="__main__":
    main()
