"""Sum up RIDE-style recovery and the exploratory, matched EEG pilot."""
import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from analyze_role import SITES
from audit_support import read_json
from ride_sensitivity import write_result


def spread(values):
    x = np.asarray(values, dtype=float)
    mean = x.mean()
    half_width = stats.t.ppf(.975, len(x) - 1) * stats.sem(x)
    return {"n": len(x), "mean": float(mean),
            "ci95": [float(mean - half_width), float(mean + half_width)]}


def recover(records):
    first = records[0]["recovery"]
    fields = [name for name in first[0] if name not in ("case", "repeat", "run_parity")]
    summary = {}
    for case in dict.fromkeys(row["case"] for row in first):
        values = {}
        for field in fields:
            within_subject = [
                [row[field] for row in r["recovery"] if row["case"] == case and row[field] is not None]
                for r in records]
            if all(within_subject):
                values[field] = spread([np.mean(subject) for subject in within_subject])
        summary[case] = values
    return summary


def correlate_map(waves, onset, indexers):
    maps = np.asarray(waves).mean(axis=1)
    correlations = [np.corrcoef(maps[i], onset[1 - i, indexers])[0, 1] for i in (0, 1)]
    return float(np.arctanh(np.clip(correlations, -1 + 1e-8, 1 - 1e-8)).mean())


def evidence(record, reference):
    names = record["channel_names"]
    ref_names = reference["names"]
    fitted_order = [ref_names.index(name) for name in names]
    assert len(names) == len(set(names)) == len(ref_names)
    cp = [names.index(name) for name in SITES]
    onset = np.asarray(reference["onset"])
    pre = (np.asarray(record["r_lags_ms"]) >= -100) & (np.asarray(record["r_lags_ms"]) < 0)
    post = (np.asarray(record["r_lags_ms"]) >= 0) & (np.asarray(record["r_lags_ms"]) < 100)
    c = np.abs(record["c_lags_ms"]) <= 50
    folds = record["folds"]
    result = {"subject": record["subject"], "targets": record["n_targets"],
              "boundary_fraction": float(np.mean([fold["boundary_fraction"] for fold in folds]))}
    models = {"base_r": "base_response_uv", "adjusted_r": "adjusted_response_uv",
              "c": "central_uv"}
    for name, field in models.items():
        waveform = np.asarray([fold[field] for fold in folds])
        windows = {"center": c} if name == "c" else {"pre": pre, "post": post}
        for window, keep in windows.items():
            values = waveform[:, keep]
            result[f"{name}_{window}_cp_uv"] = float(values[..., cp].mean())
            result[f"{name}_{window}_onset_fisher_z"] = correlate_map(values, onset, fitted_order)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    eeg = [read_json(file) for file in sorted((args.pilot / "eeg").glob("*.json"))]
    recovery = [read_json(file) for file in sorted((args.pilot / "recovery").glob("*.json"))]
    assert len(recovery) == len(eeg) == 12
    assert {r["subject"] for r in eeg} == {r["subject"] for r in recovery}
    assert all(r["eligible"] for r in eeg + recovery)
    rows = [evidence(r, read_json(args.reference / f"eeg_{r['subject']}.json")["result"]) for r in eeg]
    summary = {}
    for key in rows[0]:
        if key in ("subject", "targets"):
            continue
        summary[key] = spread([row[key] for row in rows])
        if key.endswith("_fisher_z"):
            summary[key.removesuffix("_fisher_z") + "_r"] = {
                "n": len(rows), "mean": float(np.tanh(summary[key]["mean"])),
                "ci95": np.tanh(summary[key]["ci95"]).tolist()}
    write_result(args.output, {"recovery": recover(recovery), "eeg": summary, "participants": rows,
                               "warning": "Descriptive offset-aware sensitivity. The two fits use "
                               "opposite parities for map similarity. C latencies are estimated "
                               "from neural data, so these results do not measure held-out prediction."})


if __name__ == "__main__":
    main()
