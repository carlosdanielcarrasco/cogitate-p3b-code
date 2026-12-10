"""Test press timing beyond a smooth reaction-time-dependent onset waveform."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import helmert

import analyze_timing as timing
from analyze_timing_control import kernel_geometry, predict_fold
from models import POST
from run_contrasts import intracranial, sensor


# Fixed before scoring. The boundary knots cover all eligible press times.
RT_KNOTS = np.array([150.] * 4 + [400., 550., 700., 900.] + [1800.] * 4)


def varying_onset(rt):
    basis = BSpline.design_matrix(rt, RT_KNOTS, 3).toarray()
    # Remove the redundant constant RT direction already in the duration-specific
    # onset terms. Orthonormal contrasts preserve the ridge penalty on spline shape.
    contrasts = basis @ helmert(basis.shape[1]).T
    onset = timing.raised_cosines(timing.TIME, *timing.BASIS[0])
    return (contrasts[:, None, :, None] * onset[None, :, None, :]).reshape(len(rt), len(timing.TIME), -1)


def score(rows, traces, seed):
    image, rts, duration, support, parity = kernel_geometry(rows, seed)
    rt = rts[0]
    flexible = np.concatenate((image, varying_onset(rt)), axis=-1)
    # Use actual RT in both members of the flexible comparison. They differ
    # only in whether a waveform explicitly aligned to the press is available.
    losses = []
    for design in (image, flexible):
        geometry = design, [rt], duration, support, parity
        losses.append(sum(predict_fold(geometry, y[:, POST], p)[0] for p, y in enumerate(traces)))
    return np.stack(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    unit = json.loads((args.run / "manifest.json").read_text())[args.task - 1]
    mode, person = unit["modality"], unit["subject"]
    seed = int(hashlib.sha256(person.encode()).hexdigest()[:8], 16)
    if mode == "ieeg":
        result = intracranial(unit, {}, seed, sensitivity=score)
    elif mode in {"eeg", "meg"}:
        result = sensor(unit, seed, sensitivity=score)
    else:
        raise ValueError(f"Unsupported modality {mode}")
    path = args.run / "results" / f"{mode}_{person}.json"
    with path.open("x") as stream:
        json.dump(dict(unit=unit, result=result), stream, allow_nan=False)


if __name__ == "__main__":
    main()
