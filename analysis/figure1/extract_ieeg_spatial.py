"""Extract contact-resolved contrasts with the same polarity and masks as the parietal ERPs."""
import argparse
import json
from pathlib import Path

import numpy as np

from amplitude_windows import interval_mean
from extract_parietal_ieeg import participant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ieeg",type=Path)
    parser.add_argument("eligibility",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--windows",type=Path,required=True)
    parser.add_argument("--no-press-windows", type=Path)
    args = parser.parse_args()
    bounds=json.loads(args.windows.read_text())["iEEG"]
    no_press = json.loads(args.no_press_windows.read_text())["iEEG"] if args.no_press_windows else None
    manifest = json.loads((args.ieeg/"COHORT_COMPLETE.json").read_text())
    eligible = json.loads(args.eligibility.read_text())["contacts"]
    output = {}
    for record in manifest["subjects"]:
        name = record["subject"]
        person = participant(record,args.ieeg,eligible.get(name,{}),region=None,per_contact=True)
        if person is None:
            continue
        time = np.asarray(person["time_ms"])
        waves = np.asarray(person["waveforms_uV"])
        differences = waves[:, :2] - waves[:, 2:3]
        means = interval_mean(time, differences, bounds)
        if no_press is not None:
            means[:, 1] = interval_mean(time, differences[:, 1], no_press)
        output[name] = dict(zip(person["contacts"], means.tolist()))
    with args.output.open("x") as stream:
        result = dict(window_ms=bounds, subjects=output)
        if no_press is not None:
            result["no_press_window_ms"] = no_press
        json.dump(result,stream,allow_nan=False)


if __name__=="__main__":
    main()
