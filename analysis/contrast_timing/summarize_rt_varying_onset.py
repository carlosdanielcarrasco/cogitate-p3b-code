"""Validate the matched comparison and summarize participant-level held-out gains."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


def summarize(values):
    n = len(values)
    mean = np.mean(values)
    half_width = stats.t.ppf(.975, n - 1) * stats.sem(values)
    return dict(n=n, mean=float(mean), ci95=[float(mean-half_width), float(mean+half_width)],
                p=float(stats.ttest_1samp(values, 0).pvalue), positive=int(np.sum(values > 0)),
                median=float(np.median(values)))


def percentages(errors):
    original, flexible = errors
    return np.array([
        100 * (1 - original[1] / original[0]),
        100 * (1 - flexible[0] / original[0]),
        100 * (1 - flexible[1] / flexible[0]),
        100 * (1 - flexible[1] / original[1]),
    ])


def compare(new_root, previous_root):
    by_mode = {m: {} for m in ("eeg", "meg", "ieeg")}
    manifest = json.loads((new_root / "manifest.json").read_text())
    for unit in manifest:
        mode, person = unit["modality"], unit["subject"]
        if mode not in by_mode:
            continue
        file_name = f"{mode}_{person}.json"
        new = json.loads((new_root / "results" / file_name).read_text())
        old = json.loads((previous_root / "results" / file_name).read_text())
        if new["unit"] != old["unit"] or new["result"]["status"] != old["result"]["status"]:
            raise ValueError(f"Cohort status differs for {file_name}")
        if new["result"]["status"] != "ok":
            continue
        sensitivity = new["result"]["sensitivity"]
        if mode == "ieeg":
            controls = old["result"]["control_gains_by_contact"]
            if set(sensitivity) != set(controls):
                raise ValueError(f"Contact sets differ for {file_name}")
            gains = np.array([percentages(np.asarray(sensitivity[c])) for c in controls])
            expected = [x[0] for x in controls.values()]
        else:
            gains = percentages(np.asarray(sensitivity))[None, :]
            expected = [old["result"]["control_gains"][0]]
        np.testing.assert_allclose(gains[:, 0], expected, rtol=1e-9, atol=1e-8)
        by_mode[mode][person] = gains.mean(axis=0)
    names = ("press_gain_original", "rt_onset_gain", "press_gain_beyond_rt_onset",
             "rt_onset_gain_when_press_already_in_model")
    report = {}
    included_modes = {unit["modality"] for unit in manifest}
    for mode, people in by_mode.items():
        if mode not in included_modes:
            continue
        if not people:
            raise ValueError(f"No eligible participants for {mode}")
        values = np.array(list(people.values()))
        report[mode] = {name: summarize(values[:, i]) for i, name in enumerate(names)}
        report[mode]["original_minus_flexible_press_gain_pp"] = summarize(values[:, 0] - values[:, 2])
        report[mode]["participant_values_percent"] = {person: dict(zip(names, row.tolist()))
                                                       for person, row in people.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.new, args.previous), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
