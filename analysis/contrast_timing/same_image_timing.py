"""Score target timing with two identity-matched references on the same held-out targets."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg

import analyze_timing as timing
from analyze_native_sensors import events_path, project, timing_rows
from analyze_response import fit_preparation
from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, SITES, processed
from audit_support import read_table, retained, truth
from extract_crossmodal_traces import ieeg_candidates
from models import image_design, masks, primary_curves, standard_analysis, sufficient_reference
from rt_varying_onset import score as rt_score


REFERENCE_ROLES = ("irrelevant", "relevant_non_target")


def attach(rows, meta):
    return {key: dict(row, identity=(meta[key]["category"], meta[key]["identity"]),
                      orientation=meta[key]["orientation"]) for key, row in rows.items()}


def sensor_references(unit, metadata):
    @lru_cache(None)
    def events(run):
        return timing.raw_timing(events_path(unit, run))

    selected = ({}, {})
    for key, row in sorted(metadata.items()):
        role = row["role"]
        if role not in (IRRELEVANT, RELEVANT) or not row["correct"]:
            continue
        run = int(row["run"])
        match = events(run)[int(row["trial_index"]) - 1]
        onset = float(row["onset_s"])
        if abs(match["onset"] - onset) > .002 or match["code"] != int(row["stimulus_code"]):
            raise ValueError(f"Event table mismatch: {key}")
        if len(match["offset"]) != 1:
            continue
        offset = 1000 * (match["offset"][0] - onset)
        next_onset = 1000 * (match["next"] - onset)
        if abs(offset - row["duration_s"] * 1000) <= 50 and next_onset > timing.SCORE_START:
            selected[role == RELEVANT][key] = dict(run=run, duration_s=row["duration_s"],
                                                    offset_ms=offset, next_onset_ms=next_onset)
    return [attach(rows, metadata) for rows in selected]


def ieeg_references(table):
    runs = defaultdict(list)
    for i, row in enumerate(table):
        runs[row["run"]].append((float(row["onset"]), i))
    selected = ({}, {})
    for rows in runs.values():
        rows.sort()
        for (onset, i), (following, _) in zip(rows, rows[1:] + [(np.inf, None)]):
            row = table[i]
            role = row["condition"].lower()
            next_onset = 1000 * (following - onset)
            if role in (IRRELEVANT, RELEVANT) and truth(row["correct"]) and next_onset > timing.SCORE_START:
                offset = float(row["duration"][:-2])
                selected[role == RELEVANT][i] = dict(run=row["run"], duration_s=offset / 1000,
                                                     offset_ms=offset, next_onset_ms=next_onset)
    return [attach(rows, table) for rows in selected]


def matched_keys(target, references):
    """Use only targets whose image has a reference in each role and each training parity."""
    candidates = [
        {row["identity"] for row in reference.values() if int(row["run"]) % 2 == parity}
        for reference in references for parity in (0, 1)
    ]
    identities = set.intersection(*candidates)
    target_keys = [k for k, row in target.items() if row["identity"] in identities]
    used = {target[k]["identity"] for k in target_keys}
    ref_keys = [[k for k, row in reference.items() if row["identity"] in used] for reference in references]
    rows = [target[k] for k in target_keys]
    ref_rows = [[ref[k] for k in keys] for ref, keys in zip(references, ref_keys)]
    if not timing.sufficient_runs(rows) or not all(sufficient_reference(rows, f) for f in ref_rows):
        return None
    for parity in (0, 1):
        orientations = {r["orientation"] for r in rows}
        if any(not orientations <= {r["orientation"] for r in f if int(r["run"]) % 2 != parity}
               for f in ref_rows):
            return None
    return target_keys, ref_keys, rows, ref_rows


def reference_design(rows, clock, orientations):
    base = image_design(rows, clock)
    onset = timing.raised_cosines(clock, *timing.BASIS[0])
    observed = np.asarray([r["orientation"] for r in rows])
    extra = [onset[None] * (observed == orient)[:, None, None] for orient in orientations[1:]]
    return np.concatenate([base, *extra], axis=-1)


def reference_operators(targets, references):
    """Pooled duration/orientation/offset prediction plus a same-identity onset correction."""
    orientations = sorted({row["orientation"] for row in targets + references})
    design = reference_design(references, timing.TIME, orientations)
    prediction = reference_design(targets, GRID_MS, orientations)
    support, parity = masks(references, timing.TIME)
    source_onset = timing.raised_cosines(timing.TIME, *timing.BASIS[0])
    target_onset = timing.raised_cosines(GRID_MS, *timing.BASIS[0])
    _, source_code = np.unique([r["identity"] for r in references], axis=0, return_inverse=True)
    lookup = dict(zip((r["identity"] for r in references), source_code))
    target_code = np.array([lookup[row["identity"]] for row in targets])
    fitted_times = np.isin(GRID_MS, timing.TIME)
    operators = []
    for test_parity in (0, 1):
        train = support & (parity[:, None] != test_parity)
        x = design[train]
        factor = linalg.cho_factor(x.T @ x + timing.PENALTY * np.eye(x.shape[1]), check_finite=False)
        corrections = []
        for code in np.unique(target_code):
            within = source_code[:, None] == code
            distances = np.broadcast_to(source_onset, (*support.shape, source_onset.shape[-1]))[train & within]
            if not len(distances):
                raise ValueError("A target image is missing from the opposite-parity reference")
            correction = linalg.cho_factor(distances.T @ distances + timing.PENALTY * np.eye(distances.shape[1]),
                                           check_finite=False)
            source_mask = within.repeat(support.shape[1], axis=1)[train]
            corrections.append((source_mask, target_code == code, distances, correction))
        operators.append((train, x, factor, prediction, target_onset, fitted_times, corrections))
    return operators


def corrected(operator, target, reference):
    train, x, factor, prediction, onset, post, corrections = operator
    y = reference[:, post][train]
    pooled = linalg.cho_solve(factor, x.T @ y, check_finite=False)
    residual = y - x @ pooled
    difference = target - prediction @ pooled
    for source, selected, basis, factor in corrections:
        identity = linalg.cho_solve(factor, basis.T @ residual[source], check_finite=False)
        difference[selected] -= onset @ identity
    return difference


def calculate(rows, operators, target, references, seed, *, waveform=False):
    prepared = fit_preparation(rows, split=True)
    output = []
    for op, target_folds, reference_folds in zip(operators, target, references):
        traces = [corrected(a, b, c) for a, b, c in zip(op, target_folds, reference_folds)]
        gain, sse = standard_analysis(rows, prepared, traces)
        flexible = rt_score(rows, traces, seed)
        valid = np.all(np.isfinite(sse) & (sse > 0), axis=0)
        valid &= np.all(np.isfinite(flexible) & (flexible > 0), axis=(0, 1))
        if not valid.all():
            raise ValueError("Invalid held-out prediction losses")
        result = dict(gain=gain.T.tolist(), sensitivity=flexible.transpose(2, 0, 1).tolist())
        if waveform:
            result["components"] = primary_curves(rows, prepared, traces)
        output.append(result)
    return output


def sensor(unit, seed):
    path = Path(unit["path"])
    metadata = {k: v for k, v in retained(path).items()
                if unit["subject"] != "CA167" or int(v["run"]) != 5}
    target, projection_refs, qc = timing_rows(unit, metadata)
    refs = sensor_references(unit, metadata)
    match = matched_keys(attach(target, metadata), refs)
    if match is None:
        return dict(status="insufficient matched run support", original_targets=len(target), qc=qc)
    target_keys, ref_keys, rows, reference_rows = match
    ops = [reference_operators(rows, reference) for reference in reference_rows]

    if unit["modality"] == "eeg":
        def read_voltage(keys):
            field, clock = timing.epoch_data(path, keys, SITES)
            return processed(field.mean(axis=1) * 1e6, clock, filter_trace=True)[..., None]
        response = read_voltage(target_keys)
        ref_folds = [[read_voltage(keys)] * 2 for keys in ref_keys]
        target_folds = [[response] * 2] * 2
    else:
        # Keep the frozen Figure 3 contrast for training the projection, identically for both references.
        fields, clock = timing.epoch_data(path, list(target), "mag")
        subset = [list(target).index(key) for key in target_keys]
        projection_keys = [key for key in sorted(projection_refs)]
        ordered_refs = list(dict.fromkeys(projection_keys + ref_keys[0] + ref_keys[1]))
        field_refs, ref_clock = timing.epoch_data(path, ordered_refs, "mag")
        np.testing.assert_array_equal(clock, ref_clock)
        position = {key: i for i, key in enumerate(ordered_refs)}
        indexes = [[position[key] for key in keys] for keys in ref_keys]
        parity = np.array([int(row["run"]) % 2 for row in target.values()])
        target_projected, ref_folds = [], [[], []]
        for p in (0, 1):
            peers = [position[k] for k in projection_keys if projection_refs[k] != p]
            template = (fields[parity != p].mean(axis=0) - field_refs[peers].mean(axis=0)) * 1e15
            projected = project(fields[subset], template, clock)
            if projected is None:
                return dict(status="invalid training projection")
            target_projected.append(projected[..., None])
            for ref_index, i in enumerate(indexes):
                ref_folds[ref_index].append(project(field_refs[i], template, clock)[..., None])
        target_folds = [target_projected] * 2
    outputs = calculate(rows, ops, target_folds, ref_folds, seed, waveform=unit["modality"] == "eeg")
    return dict(status="ok", original_targets=len(target), targets=len(target_keys),
                identities=len({r["identity"] for r in rows}), references=list(map(len, ref_keys)),
                fold_targets=[sum(int(row["run"]) % 2 == p for row in rows) for p in (0, 1)],
                qc=qc, fits=dict(zip(REFERENCE_ROLES, outputs)))


def intracranial(unit, seed):
    path = Path(unit["ieeg"])
    table = read_table(path / "trials.csv")
    target = attach(ieeg_candidates(table), table)
    refs = ieeg_references(table)
    with np.load(path / "voltage_200hz.npz", allow_pickle=False) as data:
        eligible = np.flatnonzero(data["historical_contact_eligible"])
        mask, valid = data["mask"], data["event_valid"]
        names, voltage = data["names"], data["voltage_uv"]
        clock = np.rint(data["time_s"] * 1000).astype(int)
        np.testing.assert_array_equal(data["trial_indices"], np.arange(len(valid)))
    groups = defaultdict(list)
    stage = [target, *refs]
    for contact in eligible:
        allowed = mask[contact] & valid & np.isfinite(voltage[contact]).all(axis=-1)
        key = tuple(tuple(i for i in dataset if allowed[i]) for dataset in stage)
        groups[key].append(contact)
    results = {}
    for (targets, irrelevant, relevant), contacts in groups.items():
        kept = [{k: dataset[k] for k in keys} for dataset, keys in zip(stage, (targets, irrelevant, relevant))]
        match = matched_keys(kept[0], kept[1:])
        if match is None:
            continue
        target_keys, ref_keys, rows, reference_rows = match
        ops = [reference_operators(rows, reference) for reference in reference_rows]

        def read_voltage(keys):
            return processed(voltage[np.ix_(contacts, keys)], clock, filter_trace=False).transpose(1, 2, 0)

        response = read_voltage(target_keys)
        ref_folds = [[read_voltage(keys)] * 2 for keys in ref_keys]
        outputs = calculate(rows, ops, [[response] * 2] * 2, ref_folds, seed)
        for i, contact in enumerate(contacts):
            results[str(names[contact])] = dict(
                targets=len(target_keys), identities=len({r["identity"] for r in rows}),
                references=list(map(len, ref_keys)),
                fits={role: {k: v[i] for k, v in result.items()}
                      for role, result in zip(REFERENCE_ROLES, outputs)},
            )
    return dict(status="ok" if results else "no eligible contacts", eligible_contacts=len(eligible),
                contacts=results, original_targets=len(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    group = json.loads((args.run / "manifest.json").read_text())
    unit = group[args.task - 1]
    mode, subject = unit["modality"], unit["subject"]
    seed = int(hashlib.sha256(subject.encode()).hexdigest()[:8], 16)
    result = intracranial(unit, seed) if mode == "ieeg" else sensor(unit, seed)
    path = args.run / "results" / f"{mode}_{subject}.json"
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(dict(unit=unit, result=result), allow_nan=False))
    stage.replace(path)
    print(f"{mode} {subject}: {result['status']}", flush=True)


if __name__ == "__main__":
    main()
