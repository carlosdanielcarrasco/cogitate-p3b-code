"""Offset-aware RIDE-style sensitivity analysis for correct EEG target trials.

The event-locked terms use the Figure 3 ridge model. An additional term is
iteratively realigned to a latency estimated from each trial's residual.
It is centered across supported trials at each image-locked sample so a
stationary onset response cannot be reassigned to the additional term.
This is an adaptation, not the original MATLAB RIDE implementation.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg, signal

import analyze_timing as timing
from analyze_native_sensors import build_manifest, timing_rows
from analyze_role import GRID_MS, SITES, processed
from audit_support import retained

CENTERS = np.arange(360, 681, 20)
INITIAL_CENTER = 520
C_SUPPORT = (-200, 200)
C_LAGS = np.arange(-200, 201, 10)
R_LAGS = np.arange(-350, 451, 10)
POST = np.isin(GRID_MS, timing.TIME)
C_OPTIONS = timing.raised_cosines(timing.TIME[None, :] - CENTERS[:, None], *C_SUPPORT)
C_KERNEL = timing.raised_cosines(C_LAGS, *C_SUPPORT)
R_KERNEL = timing.raised_cosines(R_LAGS, *timing.BASIS[2])
MAX_ITER = 12
SIM_SUBJECTS = 12
SIM_REPEATS = 4


def estimate(design, data):
    gram = design.T @ design
    gram.flat[::len(gram) + 1] += timing.PENALTY
    return linalg.solve(gram, design.T @ data, assume_a="pos", check_finite=False)


def align(residual, usable, central):
    templates = C_OPTIONS @ central
    scores = (2 * np.where(usable, residual, 0.) @ templates.T
              - usable.astype(float) @ np.square(templates).T)
    return scores.argmax(axis=1)


def decompose(events, usable, data, channel_indices):
    """Estimate C shifts on the center-parietal average and refit each channel."""
    fixed = events[usable]
    voltage = data[..., channel_indices].mean(axis=-1)
    base = estimate(fixed, data[usable])
    cp_base = base[:, channel_indices].mean(axis=-1)
    residual = voltage - events @ cp_base
    nominal = C_OPTIONS[CENTERS == INITIAL_CENTER][0]
    initial_template = .25 * np.std(residual[usable]) * np.exp(
        -.5 * ((timing.TIME - INITIAL_CENTER) / 65.)**2)
    initial = estimate(nominal, initial_template)
    time_support = np.maximum(usable.sum(axis=0), 1)

    choice = align(residual, usable, initial)
    best_loss = np.inf
    history = []
    for _ in range(MAX_ITER):
        raw_c = C_OPTIONS[choice]
        center = (raw_c * usable[..., None]).sum(axis=0) / time_support[:, None]
        design = np.column_stack((fixed, (raw_c - center)[usable]))
        beta = estimate(design, voltage[usable])
        central_beta = beta[fixed.shape[1]:]
        residual = voltage - events @ beta[:fixed.shape[1]] + center @ central_beta
        updated = align(residual, usable, central_beta)
        loss = (np.square(design @ beta - voltage[usable]).sum()
                + timing.PENALTY * np.square(beta).sum())
        history.append(float(loss))
        if loss < best_loss:
            best_loss = loss
            best_choice = choice
            best_design = design
        if np.array_equal(choice, updated):
            break
        choice = updated
    fitted = estimate(best_design, data[usable])
    return base, fitted, best_choice, history


def geometry(rows, waveform, names):
    events, usable, parity, _, boundaries = timing.timing_design(rows)
    cp = [names.index(ch) for ch in SITES]
    result = []
    for train_parity in (0, 1):
        subset = parity == train_parity
        base, adjusted, choice, history = decompose(
            events[subset], usable[subset], waveform[subset], cp)
        result.append({
            "run_parity": train_parity, "trials": int(subset.sum()),
            "boundary_fraction": float(np.mean((choice == 0) | (choice == len(CENTERS)-1))),
            "latency_histogram": np.bincount(choice, minlength=len(CENTERS)).tolist(),
            "objective": history,
            "base_response_uv": (R_KERNEL @ base[boundaries[1]:]).tolist(),
            "adjusted_response_uv": (R_KERNEL @ adjusted[boundaries[1]:boundaries[2]]).tolist(),
            "central_uv": (C_KERNEL @ adjusted[boundaries[2]:]).tolist(),
        })
    return result


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def recovery(rows, seed):
    events, usable, parity, relative, boundaries = timing.timing_design(rows)
    rng = np.random.default_rng(seed)
    onset, offset, response = relative
    cp = [0]
    stable = (.35 * np.exp(-.5 * ((onset - 135) / 35)**2)
              + np.exp(-.5 * ((onset - 510) / 125)**2))
    off_wave = np.exp(-.5 * ((offset - 160) / 65)**2) * ((offset >= 0) & (offset <= 500))
    r_wave = np.exp(-.5 * ((response + 90) / 70)**2) * ((response >= -350) & (response <= 450))
    expected_r = .30 * np.exp(-.5 * ((R_LAGS + 90) / 70)**2)
    rt = np.asarray([row["rt_ms"] for row in rows])
    trials = []
    for repeat in range(SIM_REPEATS):
        innovations = rng.normal(size=onset.shape)
        noise = signal.lfilter([np.sqrt(1 - .87**2)], [1, -.87], innovations, axis=1)
        c_times = np.clip(np.rint((520 + .30 * (rt - np.median(rt))
                                  + rng.normal(0, 65, len(rows))) / 20) * 20,
                          CENTERS[0] + 20, CENTERS[-1] - 20)
        relative_c = timing.TIME[None, :] - c_times[:, None]
        c_wave = np.exp(-.5 * (relative_c / 65)**2) * (np.abs(relative_c) <= 200)
        for label, r_amp, c_amp in (("response_only", .30, 0.), ("central_only", 0., .30),
                                     ("both", .30, .30), ("strong_c_and_response", .30, .70)):
            y = stable + .30 * off_wave + r_amp * r_wave + c_amp * c_wave + noise
            truth_r = expected_r if r_amp else np.zeros_like(expected_r)
            for train_parity in (0, 1):
                subset = parity == train_parity
                base, adjusted, choice, _ = decompose(
                    events[subset], usable[subset], y[subset, :, None], cp)
                r0 = R_KERNEL @ base[boundaries[1]:, 0]
                r1 = R_KERNEL @ adjusted[boundaries[1]:boundaries[2], 0]
                c1 = C_KERNEL @ adjusted[boundaries[2]:, 0]
                trials.append({
                    "case": label, "repeat": repeat, "run_parity": train_parity,
                    "base_response_error_rms": rms(truth_r - r0),
                    "adjusted_response_error_rms": rms(truth_r - r1),
                    "base_response_truth_projection": float(r0 @ expected_r / (expected_r @ expected_r)),
                    "adjusted_response_truth_projection": float(r1 @ expected_r / (expected_r @ expected_r)),
                    "estimated_c_rms": rms(c1),
                    "c_truth_rms": rms(c_amp * np.exp(-.5 * (C_LAGS / 65)**2)),
                    "c_latency_error_ms": float(np.mean(np.abs(CENTERS[choice] - c_times[subset]))) if c_amp else None,
                    "c_boundary_fraction": float(np.mean((choice == 0) | (choice == len(CENTERS) - 1))),
                })
    return trials


def write_result(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("recovery", "eeg"), required=True)
    parser.add_argument("--task", type=int, default=int(os.getenv("SGE_TASK_ID", "1")))
    args = parser.parse_args()
    units = [unit for unit in build_manifest(args.root) if unit["modality"] == "eeg"]
    if args.stage == "recovery":
        indices = np.random.default_rng(19041).choice(len(units), SIM_SUBJECTS, replace=False)
        units = [units[i] for i in sorted(indices)]
    unit = units[args.task - 1]
    args.out.mkdir(parents=True, exist_ok=True)
    table = retained(Path(unit["path"]))
    table = {key: row for key, row in table.items()
             if not (unit["subject"] == "CA167" and int(row["run"]) == 5)}
    targets, _, qc = timing_rows(unit, table)
    rows = list(targets.values())
    result = {"subject": unit["subject"], "session": unit["session"], "qc": qc,
              "n_targets": len(rows), "eligible": timing.sufficient_runs(rows)}
    if result["eligible"]:
        if args.stage == "recovery":
            result["recovery"] = recovery(rows, seed=91225 + args.task)
        else:
            from analyze_response import sensor_data
            fields, clock, info = sensor_data(unit, list(targets), "eeg")
            names = info["ch_names"]
            waveforms = processed(fields * 1e6, clock, filter_trace=True)[..., POST]
            result.update(channel_names=names, c_lags_ms=C_LAGS.tolist(), r_lags_ms=R_LAGS.tolist(),
                          c_centers_ms=CENTERS.tolist(),
                          electrode_xyz_m=[ch["loc"][:3].tolist() for ch in info["chs"]],
                          folds=geometry(rows, waveforms.transpose(0, 2, 1), names))
    write_result(args.out / f"{unit['subject']}_{unit['session']}.json", result)


if __name__ == "__main__":
    main()
