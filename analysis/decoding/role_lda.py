"""Run-held-out shrinkage LDA with stimulus-matched role contrasts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from amplitude_windows import interval_mean
from analyze_regions import source_operator
from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, TARGET, processed
from analyze_target_role import role_epochs
from audit_support import number, read_json, read_table, retained, truth


CONTRASTS = {"target": TARGET, "no_press": RELEVANT}
REGIONS = ("Prefrontal", "Insula / cingulate", "Sensorimotor", "Parietal",
           "Lateral temporal", "Ventral visual", "Medial temporal")
CENTERS = np.arange(-175, 1000, 50)
FIXED = {"eeg": (402, 736), "meg": (306, 722), "source": (306, 722), "ieeg": (407, 847)}
MIN_PAIRS = {TARGET: 8, RELEVANT: 12}
FEATURES_PER_REGION = 3
SHRINKAGE = .20


def matching_plan(rows, accepted, positive):
    by_fold = [defaultdict(lambda: [[], []]) for _ in range(2)]
    for i, row in enumerate(rows):
        if accepted[i] and row["role"] in (positive, IRRELEVANT):
            cell = (row["category"], row["identity"], row["duration_s"])
            if positive == RELEVANT:
                cell += (row["orientation"],)
            by_fold[int(row["run"]) % 2][cell][int(row["role"] == positive)].append(i)
    plans = []
    for cells in by_fold:
        groups = [(np.asarray(a), np.asarray(b)) for a, b in cells.values() if a and b]
        pair_count = sum(min(len(a), len(b)) for a, b in groups)
        if pair_count < MIN_PAIRS[positive] or len(groups) < 5:
            return None
        # Balance each class within each image/rotation/duration cell, using all available trials.
        indices = np.concatenate([idx for cell in groups for idx in cell])
        y = np.concatenate([np.full(len(idx), label, dtype=int) for cell in groups
                            for label, idx in enumerate(cell)])
        w = np.concatenate([np.full(len(idx), min(len(cell[0]), len(cell[1])) / len(idx))
                            for cell in groups for idx in cell])
        # Test decisions are indexed in the same order as the groups above.
        edges = np.cumsum([0, *(len(x) for cell in groups for x in cell)])
        test_cells = [(slice(edges[k], edges[k+1]), slice(edges[k+1], edges[k+2]), min(len(a), len(b)))
                      for k, (a,b) in zip(range(0, len(edges)-1, 2), groups)]
        plans.append(dict(indices=indices, y=y, weights=w, test_cells=test_cells,
                          n=len(indices), matched_pairs=pair_count, strata=len(groups)))
    return plans


def training_filter(x, y, weights):
    total = weights.sum()
    mean = weights @ x / total
    centered = x - mean
    scale = np.sqrt(weights @ np.square(centered) / total)
    scale[scale == 0] = 1.
    z = centered / scale
    centers = np.stack([np.average(z[y == role], weights=weights[y == role], axis=0) for role in (0,1)])
    residual = z - centers[y]
    cov = (residual.T * weights) @ residual / total
    cov *= 1-SHRINKAGE
    cov.flat[::cov.shape[0]+1] += SHRINKAGE
    weight = solve(cov, centers[1] - centers[0], assume_a="pos", check_finite=False) / scale
    training_scores = centered @ weight
    sd = np.sqrt(weights @ np.square(training_scores) / total)
    # Physical-unit forward pattern associated with a one-SD increase in the training decision.
    pattern = (centered.T @ (weights * training_scores)) / (total * sd) if sd > 0 else np.zeros_like(weight)
    return weight, mean, pattern


def conditional_auc(decisions, cells):
    out = np.zeros(decisions.shape[1])
    denom = 0
    for negatives, positives, weight in cells:
        delta = decisions[positives, None, :] - decisions[None, negatives, :]
        out += weight * ((delta > 0) + .5 * (delta == 0)).mean(axis=(0, 1))
        denom += weight
    return out / denom


def decode(data, plans, *, get_pattern):
    auc, maps = [], []
    for train, test in (plans, plans[::-1]):
        scores = np.empty((test["n"], data.shape[-1]))
        x, xx = data[train["indices"]], data[test["indices"]]
        for time in range(data.shape[-1]):
            w, mean, pattern = training_filter(x[:, :, time], train["y"], train["weights"])
            scores[:, time] = (xx[:, :, time] - mean) @ w
            if get_pattern and time == data.shape[-1] - 1:
                maps.append(pattern)
        auc.append(conditional_auc(scores, test["test_cells"]))
    result = dict(auc=np.mean(auc, axis=0).tolist(),
                  folds=[{k: p[k] for k in ("n", "strata", "matched_pairs")} for p in plans])
    if get_pattern:
        result["pattern"] = np.mean(maps, axis=0).tolist()
    return result


def features(traces, bounds):
    values = [traces[..., (GRID_MS >= t-25) & (GRID_MS < t+25)].mean(axis=-1) for t in CENTERS]
    values.append(interval_mean(GRID_MS, traces, bounds))
    return np.stack(values, axis=-1)


def trial_rows(unit, path):
    rows = {}
    for key, row in retained(path).items():
        if not row["correct"] or (row["role"] == TARGET and row["rt_s"] < .15):
            continue
        if unit["subject"] == "CA167" and int(row["run"]) == 5:
            continue
        if row["role"] in (TARGET, RELEVANT, IRRELEVANT):
            rows[key] = row
    return rows


def sensor(unit):
    import mne
    mode = unit["modality"]
    directory = Path(unit["path"])
    epochs, rows, clock = role_epochs(directory, trial_rows(unit, directory))
    ids = mne.pick_types(epochs.info, eeg=mode == "eeg", meg="mag" if mode == "meg" else False,
                         ref_meg=False, exclude="bads")
    names = [epochs.ch_names[i] for i in ids]
    points = np.asarray([epochs.info["chs"][i]["loc"][:3] for i in ids])
    if mode == "meg":
        points = mne.transforms.apply_trans(epochs.info["dev_head_t"], points)
    scale = 1e6 if mode == "eeg" else 1e15
    data = np.concatenate([features(processed(epochs[i:i+32].get_data(picks=names) * scale,
                                             clock, filter_trace=True), FIXED[mode])
                           for i in range(0, len(epochs), 32)])
    output = {}
    for key, role in CONTRASTS.items():
        plan = matching_plan(rows, np.ones(len(rows), dtype=bool), role)
        if plan:
            output[key] = decode(data, plan, get_pattern=True)
    return dict(names=names, locations=np.where(np.isfinite(points), points, None).tolist(), contrasts=output)


def rank_coverage(valid, names, indices):
    return sorted(indices, key=lambda i: (-int(valid[:, i].sum()), str(names[i])))


def site_sets(indices, rng):
    if len(indices) < FEATURES_PER_REGION:
        return []
    n = FEATURES_PER_REGION
    draws = {tuple(sorted(indices[:n]))}
    for _ in range(24):
        draws.add(tuple(sorted(rng.choice(indices, n, replace=False))))
        if len(draws) >= 8:
            break
    return sorted(draws)


def regional_decoders(data, rows, valid, names, regions, seed):
    rng = np.random.default_rng(seed)
    regional = {}
    for region in REGIONS:
        use = rank_coverage(valid, names, np.flatnonzero(regions == region))
        sets = site_sets(use, rng)
        if not sets:
            continue
        by_role = {}
        for key, role in CONTRASTS.items():
            stats = []
            for subset in sets:
                plan = matching_plan(rows, valid[:, subset].all(axis=1), role)
                if plan:
                    stats.append(decode(data[:, subset, -1:], plan, get_pattern=False))
            if stats:
                by_role[key] = dict(auc=float(np.mean([rec["auc"][0] for rec in stats])),
                                    n_subsets=len(stats), available_features=len(use))
        regional[region] = by_role
    return regional


def ieeg(unit, seed):
    directory = Path(unit["ieeg"])
    table = read_table(directory / "trials.csv")
    rows = [dict(r, role=r["condition"].lower(), duration_s=float(r["duration"][:-2])/1000)
            for r in table]
    correct = np.array([truth(r["correct"]) and (r["role"] != TARGET or number(r["rt"]) >= .15)
                        for r in rows])
    with np.load(directory / "voltage_200hz.npz", allow_pickle=False) as saved:
        names = saved["names"]
        regions = np.array([r.replace("Medial temporal cortex", "Medial temporal") for r in saved["bins"]])
        eligible = np.flatnonzero(saved["historical_contact_eligible"] & np.isin(regions, REGIONS))
        clock = np.rint(saved["time_s"]*1000).astype(int)
        vol = saved["voltage_uv"][eligible]
        valid = saved["mask"][eligible] & saved["event_valid"] & correct & np.isfinite(vol).all(axis=-1)
    names, regions = names[eligible], regions[eligible]
    valid = valid.T
    traces = features(processed(np.where(valid.T[..., None], vol, 0), clock, filter_trace=False),
                      FIXED["ieeg"]).transpose(1, 0, 2)
    output = {}
    order = rank_coverage(valid, names, range(len(names)))
    # Choose the largest artifact-ranked set with enough matched trials in both splits.
    sizes = sorted({min(cap, len(order)) for cap in (48,32,16,8,4,1) if len(order)}, reverse=True)
    for key, role in CONTRASTS.items():
        for size in sizes:
            subset = order[:size]
            plan = matching_plan(rows, valid[:, subset].all(axis=1), role)
            if plan:
                output[key] = decode(traces[:, subset], plan, get_pattern=True)
                output[key]["names"] = names[subset].tolist()
                break
    return dict(contrasts=output, regional=regional_decoders(traces, rows, valid, names, regions, seed))


def source(unit, definitions, seed):
    directory = Path(unit["meg"])
    selected = Path(read_json(Path(unit["pointer"]))["output"])
    epochs, rows, clock = role_epochs(directory, trial_rows(unit, directory))
    channels, inverse, labels, parcel_regions, discrepancy = source_operator(unit, selected, epochs, definitions)
    data = []
    for i in range(0, len(epochs), 32):
        trial = processed(epochs[i:i+32].get_data(picks=channels), clock, filter_trace=True)
        summary = interval_mean(GRID_MS, trial, FIXED["source"])
        data.append(summary @ inverse.T * 1e12)
    parcels = np.concatenate(data)[..., None]
    names = [label.name for label in labels]
    regions = np.array([parcel_regions[n.rsplit("-", 1)[0]].replace("Medial temporal cortex", "Medial temporal")
                        for n in names])
    return dict(regional=regional_decoders(parcels, rows, np.ones(parcels.shape[:2], dtype=bool),
                                          names, regions, seed), projection_relative_error=discrepancy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    units = read_json(args.run / "manifest.json")
    unit = units[args.task-1]
    mode, person = unit["modality"], unit["subject"]
    seed = int.from_bytes(person.encode(), "little")
    if mode == "source":
        result = source(unit, read_json(args.run / "regions.json"), seed)
    elif mode == "ieeg":
        result = ieeg(unit, seed)
    else:
        result = sensor(unit)
    path = args.run / "results" / f"{mode}_{person}.json"
    temp = path.with_suffix(".tmp")
    with temp.open("x") as stream:
        json.dump(dict(unit=unit, result=result), stream, allow_nan=False)
    temp.replace(path)


if __name__ == "__main__":
    main()
