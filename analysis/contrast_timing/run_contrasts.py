"""Compute contrast-based response timing from the canonical saved epochs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import analyze_regions as regions
import analyze_timing as timing
from analyze_native_sensors import build_manifest, project, timing_rows
from analyze_response import BINS, CORTEX, LAGS, fit_preparation, nullable, rt_waveforms, sensor_data
from analyze_role import GRID_MS, SITES, processed
from audit_support import read_json, read_table, retained, truth
from export_irrelevant_eeg import reference_trials
from extract_crossmodal_traces import ieeg_candidates
from models import (DURATIONS, controls, masks, primary_curves, recovery, reference_operators,
                    response_kernels, standard_analysis, subtract_reference, sufficient_reference)

MAP_BOUNDS = {"eeg": (402, 736), "meg": (306, 722)}


def references(unit):
    fields = ("run", "duration_s", "offset_ms", "next_onset_ms")
    return {key: dict(zip(fields, row)) for key, row in reference_trials(unit).items()}


def empirical_reference(target, irrelevant, rows, reference_rows, bounds):
    def split_maps(data, schedule, duration_weights):
        clock = (GRID_MS >= bounds[0]) & (GRID_MS < bounds[1])
        support, parity = masks(schedule, GRID_MS)
        duration = np.asarray([row["duration_s"] for row in schedule])
        maps = []
        for p in (1, 0):
            pairs = []
            for d, weight in duration_weights.items():
                use = (duration == d)[:, None] & (parity == p)[:, None] & clock & support
                if use.any():
                    pairs.append((weight, data[use].mean(axis=0)))
            maps.append(np.average([v for _, v in pairs], weights=[w for w, _ in pairs], axis=0))
        return np.asarray(maps)

    weights = {d: sum(row["duration_s"] == d for row in rows) for d in DURATIONS}
    weights = {d: w for d, w in weights.items() if w}
    return split_maps(target, rows, weights) - split_maps(irrelevant, reference_rows, weights)


def contrast_traces(operators, target, irrelevant):
    return [subtract_reference(op, target, irrelevant) for op in operators]


def processed_fields(data, clock, scale):
    return processed(data * scale, clock, filter_trace=True).transpose(0, 2, 1)


def sensor(unit, seed, *, simulate=True, sensitivity=None, map_export=None, gain_map=False):
    import mne

    mode = unit["modality"]
    path = Path(unit["path"])
    table = retained(path)
    table = {k: r for k, r in table.items() if unit["subject"] != "CA167" or int(r["run"]) != 5}
    targets, projection_references, qc = timing_rows(unit, table)
    ref = references(unit)
    rows, ref_rows = list(targets.values()), list(ref.values())
    result = dict(targets=len(rows), irrelevant=len(ref_rows), qc=qc)
    if not timing.sufficient_runs(rows) or not sufficient_reference(rows, ref_rows):
        return dict(result, status="insufficient run or reference support")
    fields, clock, info = sensor_data(unit, list(targets), "eeg" if mode == "eeg" else "mag")
    names = info["ch_names"]
    ref_fields, ref_clock = timing.epoch_data(path, list(ref), names)
    np.testing.assert_array_equal(clock, ref_clock)
    prepared = fit_preparation(rows, split=True)
    parity = prepared[2]
    operators = reference_operators(rows, ref_rows, GRID_MS)
    if gain_map:
        if mode != "eeg":
            raise ValueError("The held-out gain map uses the EEG sensor model")
        gains = []
        reordered = []
        for start in range(0, len(names), 16):
            sl = slice(start, start + 16)
            target, irrelevant = (processed_fields(arr[:, sl], clock, 1e6) for arr in (fields, ref_fields))
            corrected = contrast_traces(operators, target, irrelevant)
            if sensitivity is None:
                gain, _ = standard_analysis(rows, prepared, corrected)
            else:
                original, alternate = sensitivity(rows, corrected, seed)
                gain = 100 * (original[:-1] - original[1:]) / original[:-1]
                reordered.append(100 * (alternate[:-1] - alternate[1:]) / alternate[:-1])
            gains.append(gain)
        # Export the established Figure 3C input as a check on the scoring and trial support.
        sites = [names.index(site) for site in SITES]
        target, irrelevant = [processed(arr[:, sites].mean(axis=1) * 1e6, clock, filter_trace=True)[..., None]
                              for arr in (fields, ref_fields)]
        cluster, _ = standard_analysis(rows, prepared, contrast_traces(operators, target, irrelevant))
        positions = np.array([ch["loc"][:3] for ch in info["chs"]])
        scalp = dict(result, status="ok", names=names, bads=info["bads"], positions=nullable(positions),
                     scoring_ms=[int(timing.SCORE_START), int(timing.TIME[-1])],
                     gains=nullable(np.concatenate(gains, axis=-1)), cluster_gains=nullable(cluster[:, 0]))
        if sensitivity is not None:
            scalp["response_first_gains"] = nullable(np.concatenate(reordered, axis=-1))
            scalp["sensitivity"] = sensitivity(rows, contrast_traces(operators, target, irrelevant), seed)[:, :, 0].tolist()
        return scalp
    if map_export is not None:
        print(f"Exporting {mode} component maps", flush=True)
        bounds = MAP_BOUNDS[mode]
        maps, reference = [], []
        for start in range(0, len(names), 16):
            sl = slice(start, start + 16)
            scale = 1e6 if mode == "eeg" else 1e15
            a, b = (processed_fields(arr[:, sl], clock, scale) for arr in (fields, ref_fields))
            corrected = contrast_traces(operators, a, b)
            maps.append(map_export(rows, prepared, corrected, bounds))
            reference.append(empirical_reference(a, b, rows, ref_rows, bounds))
        positions = np.array([ch["loc"][:3] for ch in info["chs"]])
        if mode == "meg":
            positions = mne.transforms.apply_trans(info["dev_head_t"], positions)
        return dict(result, status="ok", names=names, bads=info["bads"], positions=nullable(positions),
                    bounds=list(bounds), component_maps=np.concatenate(maps, axis=-1).tolist(),
                    heldout_reference=np.concatenate(reference, axis=-1)[::-1].tolist())
    if mode == "eeg":
        ix = [names.index(n) for n in SITES]
        observed = [processed(arr[:, ix].mean(axis=1) * 1e6, clock, filter_trace=True)[..., None]
                    for arr in (fields, ref_fields)]
        scalar = contrast_traces(operators, *observed)
    else:
        scalar = []
        ref_index = {key: i for i, key in enumerate(ref)}
        for p, op in enumerate(operators):
            peers = [key for key, part in sorted(projection_references.items()) if part != p]
            available = [ref_index[k] for k in peers if k in ref_index]
            unavailable = [k for k in peers if k not in ref_index]
            if len(peers) < 10:
                return dict(result, status="insufficient projection reference")
            summed = ref_fields[available].sum(axis=0)
            if unavailable:
                extra, _ = timing.epoch_data(path, unavailable, names)
                summed += extra.sum(axis=0)
                del extra
            template = (fields[parity != p].mean(axis=0) - summed / len(peers)) * 1e15
            a, b = (project(arr, template, clock) for arr in (fields, ref_fields))
            if a is None or b is None:
                return dict(result, status="invalid training projection")
            scalar.append(subtract_reference(op, a[..., None], b[..., None]))

    if sensitivity is not None:
        return dict(result, status="ok", sensitivity=sensitivity(rows, scalar, seed)[:, :, 0].tolist())

    gain, sse = standard_analysis(rows, prepared, scalar)
    control_gains, control_curves = controls(rows, scalar, seed)
    heldout = np.empty((len(rows), len(GRID_MS)))
    for p, traces in enumerate(scalar):
        heldout[parity == p] = traces[parity == p, :, 0]
    bounds = MAP_BOUNDS[mode]
    response, reference = [], []
    for start in range(0, len(names), 16):
        sl = slice(start, start + 16)
        scale = 1e6 if mode == "eeg" else 1e15
        a, b = (processed_fields(arr[:, sl], clock, scale) for arr in (fields, ref_fields))
        corrected = contrast_traces(operators, a, b)
        _, kernels, _ = response_kernels(prepared, corrected, bounds)
        response.append(kernels)
        reference.append(empirical_reference(a, b, rows, ref_rows, bounds))
    kernels = np.concatenate(response, axis=-1)
    maps = np.stack([kernels[:, (LAGS >= t) & (LAGS < t + 50)].mean(axis=1)
                     for t in BINS[:-1]], axis=1)
    positions = np.array([ch["loc"][:3] for ch in info["chs"]])
    if mode == "meg":
        positions = mne.transforms.apply_trans(info["dev_head_t"], positions)
    result.update(status="ok", gains=gain[:, 0].tolist(), sse=sse[:, 0].tolist(),
                  quartiles=rt_waveforms(rows, heldout), names=names, bads=info["bads"],
                  positions=nullable(positions), onset=np.concatenate(reference, axis=-1).tolist(),
                  response=maps.tolist(), control_gains=control_gains[:, 0].tolist(),
                  control_curves=control_curves, rt_by_duration_ms=timing.describe_rt(rows))
    if mode == "eeg":
        result["components"] = primary_curves(rows, prepared, scalar)
        result["recovery"] = recovery(rows, ref_rows, prepared, seed) if simulate else []
    return result


def intracranial_references(table):
    runs = {}
    for i, row in enumerate(table):
        runs.setdefault(row["run"], []).append((float(row["onset"]), i))
    selected = {}
    for run, trials in runs.items():
        trials.sort()
        for (onset, i), (next_onset, _) in zip(trials, trials[1:] + [(np.inf, None)]):
            row = table[i]
            next_ms = (next_onset - onset) * 1000
            if row["condition"].lower() == timing.IRRELEVANT and truth(row["correct"]) and next_ms > timing.SCORE_START:
                offset = float(row["duration"][:-2])
                selected[i] = dict(run=run, duration_s=offset / 1000, offset_ms=offset,
                                   next_onset_ms=next_ms)
    return selected


def regional_kernels(prepared, traces):
    _, curves, signs = response_kernels(prepared, traces, (250, 750))
    return (curves * signs[::-1, None, :]).mean(axis=0)


def intracranial(unit, regions_by_contact, seed, *, sensitivity=None):
    path = Path(unit["ieeg"])
    table = read_table(path / "trials.csv")
    targets, ref = ieeg_candidates(table), intracranial_references(table)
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
        allowed = mask[i] & valid & np.isfinite(voltage[i]).all(axis=-1)
        indices = tuple(j for j in targets if allowed[j])
        refs = tuple(j for j in ref if allowed[j])
        groups.setdefault((indices, refs), []).append(i)
    sse, gains, count_records = {}, {}, {}
    control_gains, control_curves = {}, {}
    regional = {r: [] for r in CORTEX}
    for (indices, refs), contacts in groups.items():
        rows, ref_rows = [targets[i] for i in indices], [ref[i] for i in refs]
        if not timing.sufficient_runs(rows) or not sufficient_reference(rows, ref_rows):
            continue
        prepared = fit_preparation(rows, split=True)
        operators = reference_operators(rows, ref_rows, GRID_MS)
        a, b = (processed(voltage[np.ix_(contacts, ids)], clock, filter_trace=False).transpose(1, 2, 0)
                for ids in (indices, refs))
        traces = contrast_traces(operators, a, b)
        if sensitivity is not None:
            losses = sensitivity(rows, traces, seed)
            for j in np.flatnonzero(np.all(np.isfinite(losses) & (losses > 0), axis=(0, 1))):
                sse[str(names[contacts[j]])] = losses[:, :, j].tolist()
            continue
        gain, errors = standard_analysis(rows, prepared, traces)
        usable = np.flatnonzero(np.all(np.isfinite(errors) & (errors > 0), axis=0))
        if not usable.size:
            continue
        curves = regional_kernels(prepared, traces)
        cgain, waveforms = controls(rows, traces, seed, align=True, prepared=prepared)
        for j in usable:
            contact = str(names[contacts[j]])
            sse[contact] = errors[:, j].tolist()
            gains[contact] = gain[:, j].tolist()
            count_records[contact] = [len(rows), len(ref_rows)]
            control_gains[contact] = cgain[:, j].tolist()
            reg = regions_by_contact.get(contact)
            if reg in CORTEX:
                regional[reg].append(curves[:, j])
        control_curves[str(len(control_curves))] = dict(contacts=[str(names[contacts[j]]) for j in usable],
                                                        curves=waveforms)
    if sensitivity is not None:
        return dict(status="ok" if sse else "no eligible contacts", sensitivity=sse)
    return dict(status="ok" if sse else "no eligible contacts", sse_by_contact=sse,
                gains_by_contact=gains, trials_by_contact=count_records,
                control_gains_by_contact=control_gains, control_curves_by_group=control_curves,
                region_contacts={r: len(v) for r, v in regional.items()},
                regional={r: np.mean(v, axis=0).tolist() for r, v in regional.items() if v})


def source(unit, definitions):
    import mne

    directory = Path(read_json(Path(unit["pointer"]))["output"])
    ep = mne.read_epochs(Path(unit["meg"]) / "stimulus-epo.fif", preload=False, verbose="ERROR")
    if not np.isclose(ep.info["sfreq"], 200):
        raise ValueError("Expected the frozen 200 Hz MEG epochs")
    if {r["trial_key"] for r in read_table(directory / "trials.csv")} != set(ep.metadata["trial_key"]):
        raise ValueError("Selected source support differs from canonical MEG")
    _, targets = regions.source_rows(unit)
    ref = references(dict(unit, path=unit["meg"]))
    rows, ref_rows = list(targets.values()), list(ref.values())
    if not timing.sufficient_runs(rows) or not sufficient_reference(rows, ref_rows):
        return dict(status="insufficient run or reference support", targets=len(rows), irrelevant=len(ref_rows))
    channels, weights, labels, mapping, discrepancy = regions.source_operator(unit, directory, ep, definitions)
    feature_regions = [mapping[label.name.rsplit("-", 1)[0]] for label in labels]
    lookup = {key: i for i, key in enumerate(ep.metadata["trial_key"])}
    clock = np.rint(ep.times * 1000).astype(int)

    def read_features(keys):
        indices = [lookup[k] for k in keys]
        projected = []
        for start in range(0, len(indices), 24):
            fields = ep[indices[start:start + 24]].get_data(picks=channels, verbose="ERROR")
            projected.append(np.einsum("pc,ict->ipt", weights, fields, optimize=True))
        return processed_fields(np.concatenate(projected), clock, 1e9)

    prepared = fit_preparation(rows, split=True)
    ops = reference_operators(rows, ref_rows, GRID_MS)
    traces = contrast_traces(ops, read_features(targets), read_features(ref))
    gain, sse = standard_analysis(rows, prepared, traces)
    kernels = regional_kernels(prepared, traces)
    return dict(status="ok", targets=len(rows), irrelevant=len(ref_rows),
                response_by_feature={label.name: float(g) for label, g in zip(labels, gain[2])},
                projection_relative_error=discrepancy,
                regional={r: kernels[:, np.asarray(feature_regions) == r].mean(axis=1).tolist()
                          for r in CORTEX if r in feature_regions})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-manifest", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--task", type=int)
    parser.add_argument("--skip-recovery", action="store_true")
    args = parser.parse_args()
    if args.make_manifest:
        result = build_manifest(args.make_manifest) + [
            dict(unit, modality="ieeg" if "ieeg" in unit else "source")
            for unit in regions.manifest(args.make_manifest)]
        print(json.dumps(result, indent=2))
        return
    unit = read_json(args.run / "manifest.json")[args.task - 1]
    mode, person = unit["modality"], unit["subject"]
    seed = int(hashlib.sha256(person.encode()).hexdigest()[:8], 16)
    print(mode, person, flush=True)
    if mode == "ieeg":
        contacts = read_json(args.run / "figure4/cortical_contacts.json")["contacts"]
        result = intracranial(unit, contacts.get(person, {}), seed)
    elif mode == "source":
        result = source(unit, read_json(args.run / "figure4/regions.json"))
    else:
        result = sensor(unit, seed, simulate=not args.skip_recovery)
    path = args.run / "results" / f"{mode}_{person}.json"
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x") as stream:
        json.dump(dict(unit=unit, result=result), stream, allow_nan=False)
    os.replace(temp, path)


if __name__ == "__main__":
    main()
