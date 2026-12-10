"""Validate reordered fits and compare the held-out gains within participant."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

from models import gain_ladder
from summarize_rt_varying_onset import summarize


STEPS = ("onset", "response", "offset")


def summarize_gains(people):
    results = {}
    comparisons = []
    for mode, records in people.items():
        values = np.stack(list(records.values()))
        results[mode] = dict(
            gains={step: summarize(values[:, index]) for index, step in enumerate(STEPS)},
            participant_gains={person: dict(zip(STEPS, row.tolist())) for person, row in records.items()},
            pairwise=[],
        )
        for first, second in combinations(range(len(STEPS)), 2):
            test = dict(summarize(values[:, first] - values[:, second]),
                        first=STEPS[first], second=STEPS[second])
            results[mode]["pairwise"].append(test)
            comparisons.append(test)
    for test, q in zip(comparisons, false_discovery_control([test["p"] for test in comparisons])):
        test["q_bh"] = float(q)
    return results


def compare(new_root, archived_root):
    people = {mode: {} for mode in ("eeg", "meg", "ieeg")}
    manifest = json.loads((new_root / "manifest.json").read_text())
    for unit in manifest:
        mode, person = unit["modality"], unit["subject"]
        if mode not in people:
            continue
        file = f"{mode}_{person}.json"
        new, old = [json.loads((root / "results" / file).read_text())
                    for root in (new_root, archived_root)]
        if new["unit"] != old["unit"] or new["unit"] != unit:
            raise ValueError(f"Trial manifest mismatch for {file}")
        new, old = new["result"], old["result"]
        if new["status"] != old["status"]:
            raise ValueError(f"Fit status mismatch for {file}")
        if new["status"] != "ok":
            continue
        if mode == "ieeg":
            original = old["gains_by_contact"]
            if new["sensitivity"].keys() != original.keys():
                raise ValueError(f"Mismatched contact support for {file}")
            loss = np.stack([new["sensitivity"][contact] for contact in original], axis=-1)
            expected = np.asarray(list(original.values())).T
        else:
            loss = np.asarray(new["sensitivity"])[..., None]
            expected = np.asarray(old["gains"])[:, None]
            if any(new[key] != old[key] for key in ("targets", "irrelevant")):
                raise ValueError(f"Mismatched trial support for {file}")
        before, after = loss
        np.testing.assert_allclose(gain_ladder(before), expected, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(before[[0, 1, 3]], after[[0, 1, 3]])
        people[mode][person] = gain_ladder(after).mean(axis=-1)
    return summarize_gains(people)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("new_root", type=Path)
    parser.add_argument("archived_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.new_root, args.archived_root), indent=2, allow_nan=False))
