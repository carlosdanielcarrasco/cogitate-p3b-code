"""Exploratory response diagnostics, extending the frozen Figure 3 and 4 models."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import linalg

import analyze_regions as regions
import analyze_timing as timing
from analyze_native_sensors import build_manifest, project, timing_rows
from analyze_role import GRID_MS, SITES, processed
from audit_support import read_json, read_table, retained
from extract_crossmodal_traces import ieeg_candidates


POST = np.isin(GRID_MS, timing.TIME)
LATE = (timing.TIME >= 250) & (timing.TIME < 750)
LAGS = np.arange(-350, 451, 10)
BINS = np.arange(-300, 401, 50)
PRESS_TIME = np.arange(-500, 501, 10)
ONSET_WINDOWS = {"eeg": (402, 733), "meg": (306, 723)}
CORTEX = ("Parietal", "Sensorimotor")


def fit_preparation(rows, split=False):
    design, supported, parity, relative, bounds = timing.timing_design(rows)
    operators = [timing.model_predictors(design, supported, parity, p, bounds) for p in (0, 1)]
    if not split:
        return operators, None, parity
    split_ops = []
    base = design[..., :bounds[1]]
    response = design[..., bounds[1]:]
    for keep in (relative[2] < 0, relative[2] >= 0):
        # Truncate the original basis functions at the press. Drop zero columns.
        # Keeping the 0-ms basis on both sides preserves the original width and penalty.
        piece = response * keep[..., None]
        columns = np.any(piece != 0, axis=(0, 1))
        joined = np.concatenate((base, piece[..., columns]), axis=-1)
        split_ops.append([timing.model_predictors(joined, supported, parity, p,
                                                  (joined.shape[-1],))[2][0] for p in (0, 1)])
    return operators, split_ops, parity


def coefficients(predictor, y_train):
    factor, model, _ = predictor
    rhs = linalg.blas.dgemm(1., model, y_train, trans_a=True)
    return linalg.cho_solve(factor, rhs, check_finite=False)


def score(prepared, fold_traces):
    operators, separate, _ = prepared
    results = []
    for p, trace in enumerate(fold_traces):
        train, test, models = operators[p]
        outcome = trace[:, POST]
        observed = outcome[test]
        train_data = outcome[train]
        candidates = [*models, separate[0][p], separate[1][p]]
        errors = []
        for model in candidates:
            beta = coefficients(model, train_data)
            predicted = linalg.blas.dgemm(1., model[2], beta)
            errors.append(np.square(observed - predicted).sum(axis=0))
        results.append(errors)
    return np.sum(results, axis=0)


def kernel_fits(prepared, full_data, onset_window):
    operators = prepared[0]
    onset_clock = timing.TIME[(timing.TIME >= onset_window[0]) & (timing.TIME < onset_window[1])]
    onset_basis = timing.raised_cosines(onset_clock, *timing.BASIS[0]).mean(axis=0)
    response_basis = timing.raised_cosines(LAGS, *timing.BASIS[2])
    onset_maps, response_curves, signs = [], [], []
    data = full_data[:, POST]
    for train, _, models in operators:
        beta = coefficients(models[-1], data[train])
        onset_maps.append(onset_basis @ beta[:len(onset_basis)])
        response_curves.append(response_basis @ beta[-response_basis.shape[1]:])
        signs.append(np.where(data[train & LATE[None, :]].mean(axis=0) < 0, -1, 1))
    return np.array(onset_maps), np.array(response_curves), np.array(signs)


def rt_waveforms(rows, full):
    rt = np.array([row["rt_ms"] for row in rows])
    next_ms = np.array([row["next_onset_ms"] for row in rows])
    image = np.where(GRID_MS[None, :] < next_ms[:, None], full, np.nan)
    press = np.array([np.interp(PRESS_TIME + t, GRID_MS, trace, left=np.nan, right=np.nan)
                      for t, trace in zip(rt, image)])
    search = (GRID_MS >= 250) & (GRID_MS <= 900)
    before = (PRESS_TIME >= -100) & (PRESS_TIME < 0)
    records = []
    for idx in np.array_split(np.argsort(rt, kind="stable"), 4):
        img_n = np.isfinite(image[idx]).sum(axis=0)
        rsp_n = np.isfinite(press[idx]).sum(axis=0)
        img = np.nansum(image[idx], axis=0) / np.where(img_n > 0, img_n, np.nan)
        rsp = np.nansum(press[idx], axis=0) / np.where(rsp_n > 0, rsp_n, np.nan)
        available = search & (img_n >= np.ceil(len(idx) / 2))
        peak = int(GRID_MS[available][np.argmax(img[available])]) if available.any() else None
        records.append(dict(n=len(idx), rt_ms=float(rt[idx].mean()), image=nullable(img),
                            press=nullable(rsp), image_n=img_n.tolist(), press_n=rsp_n.tolist(),
                            duration_counts=[sum(rows[i]["duration_s"] == d for i in idx)
                                             for d in (.5, 1., 1.5)],
                            image_peak_ms=peak,
                            image_peak_boundary=(peak in GRID_MS[available][[0, -1]]) if available.any() else None,
                            prepress=float(rsp[before].mean())))
    return records


def nullable(x):
    return np.where(np.isfinite(x), x, None).tolist()


def sensor_data(unit, keys, picks):
    import mne

    ep = mne.read_epochs(Path(unit["path"]) / "stimulus-epo.fif", preload=False, verbose="ERROR")
    ids = mne.pick_types(ep.info, eeg=picks == "eeg", meg="mag" if picks == "mag" else False,
                        exclude=[])
    info = mne.pick_info(ep.info, ids)
    data, clock = timing.epoch_data(Path(unit["path"]), keys, info["ch_names"])
    return data, clock, info


def sensor(unit):
    import mne

    mode = unit["modality"]
    table = retained(Path(unit["path"]))
    # The native runner applies the established CA167 run-05 exclusion before timing_rows,
    # including for the irrelevant trials used to train the MEG spatial projection.
    flagged = {key for key, row in table.items() if unit["subject"] == "CA167" and int(row["run"]) == 5}
    table = {key: row for key, row in table.items() if key not in flagged}
    target, irrelevant, qc = timing_rows(unit, table)
    qc["flagged_run_trials"] = len(flagged)
    rows = list(target.values())
    if not timing.sufficient_runs(rows):
        return dict(targets=len(rows), qc=qc, status="insufficient runs")
    fields, clock, info = sensor_data(unit, list(target), "eeg" if mode == "eeg" else "mag")
    channel_names = info["ch_names"]
    prepared = fit_preparation(rows, split=True)
    parity = prepared[2]
    if mode == "eeg":
        ids = [channel_names.index(name) for name in SITES]
        voltage = processed(fields[:, ids].mean(axis=1) * 1e6, clock, filter_trace=True)
        fold_traces = [voltage, voltage]
    else:
        fold_traces = []
        for p in (0, 1):
            peers = [key for key, fold in sorted(irrelevant.items()) if fold != p]
            if len(peers) < 10:
                return dict(targets=len(rows), qc=qc, status="insufficient training reference")
            references, _ = timing.epoch_data(Path(unit["path"]), peers, channel_names)
            template = (fields[parity != p].mean(axis=0) - references.mean(axis=0)) * 1e15
            del references
            projection = project(fields, template, clock)
            if projection is None:
                return dict(targets=len(rows), qc=qc, status="invalid training projection")
            fold_traces.append(projection)
    sse = score(prepared, [trace[..., None] for trace in fold_traces])[:, 0]
    full = np.empty((len(rows), len(GRID_MS)))
    for p in (0, 1):
        full[parity == p] = fold_traces[p][parity == p]
    quartiles = rt_waveforms(rows, full)

    # Filter in channel blocks to cap peak memory while keeping the analytic operator identical.
    all_onset, all_kernels = [], []
    for i in range(0, len(channel_names), 16):
        scale = 1e6 if mode == "eeg" else 1e15
        traces = processed(fields[:, i:i+16] * scale, clock, filter_trace=True).transpose(0, 2, 1)
        onset, kernel, _ = kernel_fits(prepared, traces, ONSET_WINDOWS[mode])
        all_onset.append(onset)
        all_kernels.append(kernel)
    onset = np.concatenate(all_onset, axis=-1)
    kernels = np.concatenate(all_kernels, axis=-1)
    response_maps = np.stack([kernels[:, (LAGS >= t) & (LAGS < t+50)].mean(axis=1)
                              for t in BINS[:-1]], axis=1)
    positions = np.array([ch["loc"][:3] for ch in info["chs"]])
    if mode == "meg":
        positions = mne.transforms.apply_trans(info["dev_head_t"], positions)
    return dict(status="ok", targets=len(rows), qc=qc, sse=sse.tolist(), quartiles=quartiles,
                names=channel_names, bads=info["bads"], positions=nullable(positions),
                onset=onset.tolist(), response=response_maps.tolist())


def aligned_curves(prepared, traces):
    _, curves, signs = kernel_fits(prepared, traces, (250, 750))
    # For each curve, learn the sign from the opposite run split.
    return (curves * signs[::-1, None, :]).mean(axis=0)


def source(unit, definitions):
    import mne

    selected = read_json(Path(unit["pointer"]))
    directory = Path(selected["output"])
    epochs = mne.read_epochs(Path(unit["meg"]) / "stimulus-epo.fif", preload=False, verbose="ERROR")
    if not np.isclose(epochs.info["sfreq"], 200):
        raise ValueError("Expected the frozen 200 Hz MEG epochs")
    if {r["trial_key"] for r in read_table(directory / "trials.csv")} != set(epochs.metadata["trial_key"]):
        raise ValueError("Selected source support differs from canonical MEG")
    _, targets = regions.source_rows(unit)
    keys = [key for key in epochs.metadata["trial_key"] if key in targets]
    rows = [targets[key] for key in keys]
    if not timing.sufficient_runs(rows):
        return dict(status="insufficient runs", targets=len(rows))
    channels, weights, labels, mapping, discrepancy = regions.source_operator(unit, directory, epochs, definitions)
    names = [mapping[label.name.rsplit("-", 1)[0]] for label in labels]
    picks = [i for i, name in enumerate(names) if name in CORTEX]
    lookup = {k: i for i, k in enumerate(epochs.metadata["trial_key"])}
    clock = np.rint(epochs.times * 1000).astype(int)
    data = []
    for start in range(0, len(keys), 24):
        idx = [lookup[key] for key in keys[start:start+24]]
        sensors = epochs[idx].get_data(picks=channels, verbose="ERROR")
        data.append(np.einsum("pc,ict->ipt", weights[picks] * 1e9, sensors, optimize=True))
    traces = processed(np.concatenate(data), clock, filter_trace=True).transpose(0, 2, 1)
    aligned = aligned_curves(fit_preparation(rows), traces)
    output = {reg: aligned[:, [names[i] == reg for i in picks]].mean(axis=1).tolist()
              for reg in CORTEX}
    return dict(status="ok", targets=len(rows), regional=output, projection_relative_error=discrepancy)


def intracranial(unit, regions_by_contact):
    path = Path(unit["ieeg"])
    candidates = ieeg_candidates(read_table(path / "trials.csv"))
    with np.load(path / "voltage_200hz.npz", allow_pickle=False) as data:
        eligible = np.flatnonzero(data["historical_contact_eligible"])
        mask, valid = data["mask"], data["event_valid"]
        names = data["names"]
        clock = np.rint(data["time_s"] * 1000).astype(int)
        if not np.array_equal(data["trial_indices"], np.arange(len(valid))):
            raise ValueError("Unexpected iEEG trial order")
        voltage = data["voltage_uv"]
    groups = {}
    for i in eligible:
        indices = tuple(j for j in candidates if mask[i, j] and valid[j] and np.isfinite(voltage[i, j]).all())
        groups.setdefault(indices, []).append(i)
    results, regional = {}, {reg: [] for reg in CORTEX}
    for indices, contacts in groups.items():
        rows = [candidates[i] for i in indices]
        if not timing.sufficient_runs(rows):
            continue
        prepared = fit_preparation(rows, split=True)
        data = processed(voltage[np.ix_(contacts, indices)], clock, filter_trace=False).transpose(1, 2, 0)
        errors = score(prepared, [data, data])
        usable = np.flatnonzero(np.all(np.isfinite(errors) & (errors > 0), axis=0))
        for j in usable:
            results[str(names[contacts[j]])] = errors[:, j].tolist()
        qc = [j for j in usable if regions_by_contact.get(str(names[contacts[j]])) in CORTEX]
        if qc:
            curves = aligned_curves(prepared, data[:, :, qc])
            for j, k in enumerate(qc):
                regional[regions_by_contact[str(names[contacts[k]])]].append(curves[:, j])
    return dict(status="ok", sse_by_contact=results, region_contacts={r: len(v) for r,v in regional.items()},
                regional={reg: np.mean(v, axis=0).tolist() for reg, v in regional.items() if v})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-manifest", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    if args.make_manifest:
        sources = regions.manifest(args.make_manifest)
        manifest = build_manifest(args.make_manifest) + [
            dict(unit, modality="ieeg" if "ieeg" in unit else "source") for unit in sources]
        print(json.dumps(manifest, indent=2))
        return
    unit = read_json(args.run / "manifest.json")[args.task-1]
    mode = unit["modality"]
    print(mode, unit["subject"], flush=True)
    if mode == "ieeg":
        contacts = read_json(args.run / "figure4/cortical_contacts.json")["contacts"]
        result = intracranial(unit, contacts.get(unit["subject"], {}))
    elif mode == "source":
        result = source(unit, read_json(args.run / "figure4/regions.json"))
    else:
        result = sensor(unit)
    path = args.run / "results" / f'{mode}_{unit["subject"]}.json'
    with path.with_suffix(f".{os.getpid()}.tmp").open("x") as stream:
        json.dump(dict(unit=unit, result=result), stream, allow_nan=False)
    os.replace(stream.name, path)


if __name__ == "__main__":
    main()
