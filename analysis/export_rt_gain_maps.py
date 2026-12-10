"""Export EEG channel press gain under fixed and RT-dependent onset models."""
import argparse
import json
from pathlib import Path

import numpy as np

from rt_varying_onset import score
from run_contrasts import sensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    manifest = json.loads((args.work / "eeg_tgm/manifest.json").read_text())
    unit = manifest[args.task - 1]
    assert unit["modality"] == "eeg"
    losses = []

    def capture_scores(rows, traces, seed):
        errors = score(rows, traces, seed)
        losses.append(errors)
        return errors

    fitted = sensor(unit, 0, sensitivity=capture_scores, gain_map=True)
    keep = ("status", "targets", "irrelevant", "names", "bads", "positions", "scoring_ms")
    result = {key: fitted[key] for key in keep if key in fitted}
    if fitted["status"] == "ok":
        channels = np.concatenate(losses[:-1], axis=-1)
        assert channels.shape == (2, 2, len(fitted["names"]))
        assert losses[-1].shape == (2, 2, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            gains = 100 * (1 - channels[:, 1] / channels[:, 0])
        result.update(
            gains=[[float(x) if np.isfinite(x) else None for x in row] for row in gains],
            cluster_sensitivity=losses[-1][..., 0].tolist(),
        )
    destination = args.work / "rt_gain_maps" / f"{unit['subject']}.json"
    tmp = destination.with_suffix(".partial")
    with tmp.open("x") as handle:
        json.dump(dict(unit=unit, result=result), handle, allow_nan=False)
    tmp.replace(destination)


if __name__ == "__main__":
    main()
