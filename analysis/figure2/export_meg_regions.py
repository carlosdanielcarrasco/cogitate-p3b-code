"""Estimate target and no-press effects in the existing MEG source parcels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from amplitude_windows import interval_mean
from analyze_regions import LATE, source_operator, source_rows
from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, TARGET, processed, role_fit
from analyze_target_role import matched_target_rows
from audit_support import read_json, read_table


def crossfit_parcels(rows, training, amplitudes, *, save_splits=False):
    """Learn parcel signs on one set of runs and estimate both contrasts on the other."""
    roles = np.asarray([r["role"] for r in rows])
    parity = np.asarray([int(r["run"]) % 2 for r in rows])
    effects = []
    signed_effects = []
    for test in (0, 1):
        train = parity != test
        target, irrelevant = train & (roles == TARGET), train & (roles == IRRELEVANT)
        if min(target.sum(), irrelevant.sum()) < 10:
            return None
        signs = np.sign(training[target].mean(axis=0) - training[irrelevant].mean(axis=0))
        fold = []
        signed_fold = []
        for positive in (TARGET, RELEVANT):
            keep = (~train) & np.isin(roles, (positive, IRRELEVANT))
            selected = [row for row, use in zip(rows, keep) if use]
            coded = matched_target_rows(selected) if positive == TARGET else selected
            estimate = role_fit(coded, amplitudes[keep])
            if estimate is None:
                return None
            signed = np.asarray(estimate["effect_uv_or_ft"])
            signed_fold.append(signed)
            fold.append(signs * signed)
        effects.append(fold)
        signed_effects.append(signed_fold)
    aligned = np.mean(effects, axis=0)
    return (aligned, np.asarray(signed_effects)) if save_splits else aligned


def export(unit, definitions, bounds, *, save_splits=False):
    import mne

    directory = Path(read_json(Path(unit["pointer"]))["output"])
    epochs = mne.read_epochs(Path(unit["meg"]) / "stimulus-epo.fif", preload=False, verbose="ERROR")
    if not np.isclose(epochs.info["sfreq"], 200):
        raise ValueError("Expected the frozen 200 Hz MEG epochs")
    if {r["trial_key"] for r in read_table(directory / "trials.csv")} != set(epochs.metadata["trial_key"]):
        raise ValueError("Selected source support differs from the canonical MEG epochs")

    selected, _ = source_rows(unit)
    keys = [key for key in epochs.metadata["trial_key"] if key in selected]
    rows = [selected[key] for key in keys]
    clock = np.rint(epochs.times * 1000).astype(int)
    temporal = processed(np.eye(len(clock)), clock, filter_trace=True)
    weights_by_window = np.stack((temporal[:, LATE].mean(axis=1), interval_mean(GRID_MS, temporal, bounds)))
    channels, inverse, labels, region, discrepancy = source_operator(unit, directory, epochs, definitions)
    indices = [i for i, key in enumerate(epochs.metadata["trial_key"]) if key in selected]
    chunks = []
    for start in range(0, len(indices), 32):
        fields = epochs[indices[start:start + 32]].get_data(picks=channels, verbose="ERROR")
        summary = np.einsum("ict,wt->iwc", fields, weights_by_window, optimize=True)
        # The origin of the source operator is A·m. Report pA·m as in Figure 4.
        shape = summary.shape
        projected = linalg.blas.dgemm(1e12, summary.reshape(-1, shape[-1]), inverse, trans_b=True)
        chunks.append(projected.reshape(*shape[:2], -1))
    training, amplitudes = np.concatenate(chunks).transpose(1, 0, 2)
    fit = crossfit_parcels(rows, training, amplitudes, save_splits=save_splits)
    if fit is None:
        return dict(status="insufficient identity support")
    contrasts, splits = fit if save_splits else (fit, None)
    if not np.isfinite(contrasts).all():
        raise ValueError("Nonfinite regional estimates")
    return dict(status="ok", window_ms=bounds, projection_relative_error=discrepancy,
                features={label.name: dict(region=region[label.name.rsplit("-", 1)[0]],
                                           effects_pAm=contrasts[:, j].tolist(),
                                           **({"signed_split_effects_pAm": splits[:, :, j].tolist()}
                                              if splits is not None else {}))
                          for j, label in enumerate(labels)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int)
    parser.add_argument("--save-splits", action="store_true",
                        help="Save signed odd/even coefficients for opposite-run similarity.")
    args = parser.parse_args()
    manifest = read_json(args.run / "manifest.json")
    source = [unit for unit in manifest if unit["modality"] == "source"]
    unit = source[args.task - 1]
    bounds = read_json(args.run / "windows.json")["MEG"]
    result = export(unit, read_json(args.run / "figure4/regions.json"), bounds, save_splits=args.save_splits)
    path = args.run / "results" / f'{unit["subject"]}.json'
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as stream:
        json.dump(dict(unit=unit, result=result), stream, allow_nan=False)
    temporary.rename(path)


if __name__ == "__main__":
    main()
