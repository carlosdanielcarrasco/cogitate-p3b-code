"""Run-held-out EEG role cross-decoding using balanced trial averages."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from analyze_role import GRID_MS, IRRELEVANT, RELEVANT, TARGET, processed
from analyze_target_role import role_epochs
from audit_support import retained

CONTRASTS = {
    "target_irrelevant": (IRRELEVANT, TARGET),
    "relevant_irrelevant": (IRRELEVANT, RELEVANT),
    "target_relevant": (RELEVANT, TARGET),
}
TRANSFERS = {
    "target_to_relevant": ("target_irrelevant", "relevant_irrelevant"),
    "relevant_to_target": ("relevant_irrelevant", "target_irrelevant"),
}
BINS = [(start, start + 50) for start in range(-500, 2000, 50)]
PRIMARY = (402, 736)
WINDOWS = BINS + [PRIMARY]
TRIALS_PER_AVERAGE = 3
MIN_AVERAGES = 4
DRAWS = 20
SHRINKAGE = .5


def matched_cells(rows):
    """Match stimulus identity, orientation, and duration separately within each split."""
    strata = [defaultdict(lambda: defaultdict(list)) for _ in range(2)]
    for index, row in enumerate(rows):
        group = tuple(row[field] for field in ("category", "identity", "orientation", "duration_s"))
        strata[int(row["run"]) % 2][group][row["role"]].append(index)
    return [
        {contrast: [(roles[negative], roles[positive]) for roles in split.values()
                    if negative in roles and positive in roles]
         for contrast, (negative, positive) in CONTRASTS.items()}
        for split in strata
    ]


def trial_averages(data, cells, rng, n_averages, trial_size):
    choices = [
        np.stack([rng.choice(members, size=min(map(len, cell)), replace=False)
                  for members in cell], axis=1)
        for cell in cells
    ]
    matched = np.concatenate(choices)
    rng.shuffle(matched, axis=0)
    used = matched[:n_averages * trial_size]
    indices = used.reshape(n_averages, trial_size, 2)
    return data[indices].mean(axis=1).transpose(2, 1, 0, 3)


def lda(averages):
    """Fit a common-covariance linear discriminant separately at each train time."""
    means = averages.mean(axis=2)
    residual = averages - means[:, :, None]
    flat = residual.reshape(len(averages), -1, residual.shape[-1])
    cov = flat.transpose(0, 2, 1) @ flat / flat.shape[1]
    scale = np.trace(cov, axis1=1, axis2=2) / cov.shape[-1]
    if np.any(scale <= 0) or not np.all(np.isfinite(cov)):
        raise ValueError("Nonfinite or degenerate training covariance")
    cov *= 1 - SHRINKAGE
    cov += (SHRINKAGE * scale)[:, None, None] * np.eye(cov.shape[-1])
    return np.linalg.solve(cov, (means[:, 1] - means[:, 0])[..., None])[..., 0]


def score_matrices(directions, means, averages):
    """Compute AUC and balanced accuracy, retaining the equal-prior training threshold."""
    decisions = np.einsum("ac,bpnc->abpn", directions, averages, optimize=True)
    n = decisions.shape[-1]
    ranks = rankdata(decisions.reshape(len(WINDOWS), len(WINDOWS), 2*n), axis=-1)
    auc = (ranks[..., n:].sum(axis=-1) - n * (n + 1) / 2) / n**2
    threshold = np.einsum("ac,ac->a", directions, means.mean(axis=1))
    positive = decisions >= threshold[:, None, None, None]
    accuracy = ((~positive[:, :, 0]).mean(axis=-1) + positive[:, :, 1].mean(axis=-1)) / 2
    return auc, accuracy


def haufe_pattern(weights, training_window):
    """Activation pattern in microvolts per standard deviation of the training scores."""
    samples = training_window.reshape(-1, training_window.shape[-1])
    centered = samples - samples.mean(axis=0)
    scores = centered @ weights
    score_sd = float(np.sqrt(np.mean(scores**2)))
    if not score_sd > 0:
        raise ValueError("Degenerate training scores for the Haufe transform")
    return (centered.T @ scores) / (len(scores) * score_sd)


def run_subject(location, trial_size, minimum_averages, channel_qc, *, pattern_window=None):
    path = Path(location)
    subject = path.parent.name
    selected = {
        key: row for key, row in retained(path).items()
        if row["correct"] and row["role"] in (TARGET, RELEVANT, IRRELEVANT)
        and (row["role"] != TARGET or row["rt_s"] >= .15)
        and (subject != "sub-CA167" or int(row["run"]) != 5)
    }
    epochs, rows, clock = role_epochs(path, selected)
    cells = matched_cells(rows)
    n_pairs = [{name: sum(min(map(len, cell)) for cell in values)
                for name, values in split.items()} for split in cells]
    n_averages = {name: min(counts[name] for counts in n_pairs) // trial_size
                  for name in CONTRASTS}
    usable = {name for name in CONTRASTS if n_averages[name] >= minimum_averages}
    core = {"target_irrelevant", "relevant_irrelevant"}
    if core <= usable:
        common = min(n_averages[name] for name in core)
        n_averages.update(dict.fromkeys(core, common))
    seeds = np.random.SeedSequence([1209, int(subject[-3:]), ord(subject[-4])])
    rng = np.random.default_rng(seeds)
    details = {"subject": subject, "matched_pairs_by_run_split": n_pairs,
               "averages_per_class": n_averages, "matrices": {}, "accuracy_matrices": {}, "haufe_patterns": {}}
    if not usable:
        return details
    channels = [name for name, kind in zip(epochs.ch_names, epochs.get_channel_types(), strict=True)
                if kind == "eeg" and name not in epochs.info["bads"]]
    windows = WINDOWS if pattern_window is None else [pattern_window]
    masks = [(GRID_MS >= lo) & (GRID_MS < hi) for lo, hi in windows]
    chunks = []
    baseline_rms = []
    for start in range(0, len(epochs), 64):
        values = epochs[start:start + 64].get_data(picks=channels, verbose="ERROR") * 1e6
        filtered = processed(values, clock, filter_trace=True)
        chunks.append(np.stack([filtered[..., mask].mean(axis=-1) for mask in masks], axis=1))
        if channel_qc:
            before_onset = filtered[..., (GRID_MS >= -500) & (GRID_MS < 0)]
            baseline_rms.append(np.sqrt(np.mean(before_onset**2, axis=-1)))
    data = np.concatenate(chunks)
    keep = np.ones((2, len(channels)), dtype=bool)
    if channel_qc:
        fold = np.array([int(row["run"]) % 2 for row in rows])
        baseline_rms = np.concatenate(baseline_rms)
        for train in (0, 1):
            levels = np.quantile(baseline_rms[fold == train], .9, axis=0)
            # Use only training-run prestimulus data and ignore outcome labels.
            limit = max(25., 6. * np.median(levels))
            keep[train] = np.isfinite(levels) & (levels <= limit)
            if keep[train].sum() < 2:
                raise ValueError("Too few channels after the baseline EEG noise check")
    details["channels_by_train_split"] = [int(mask.sum()) for mask in keep]
    details["excluded_channels_by_train_split"] = [
        [channel for channel, use in zip(channels, mask, strict=True) if not use]
        for mask in keep
    ]
    usable = sorted(usable)
    tests = {}
    if pattern_window is None:
        tests = {name: (name, name) for name in usable}
        tests.update({name: pair for name, pair in TRANSFERS.items() if set(pair) <= set(usable)})
    details["eeg_channels"] = channels
    totals = {name: np.zeros((len(WINDOWS), len(WINDOWS))) for name in tests}
    accuracy_totals = {name: np.zeros_like(matrix) for name, matrix in totals.items()}
    patterns = {name: np.zeros(len(channels)) for name in usable}
    for _ in range(DRAWS):
        averages = [{name: trial_averages(data, split[name], rng, n_averages[name], trial_size)
                     for name in usable} for split in cells]
        for train, test in ((0, 1), (1, 0)):
            mask = keep[train]
            training = {name: values[..., mask] for name, values in averages[train].items()}
            directions = {name: lda(training[name]) for name in usable}
            means = {name: avg.mean(axis=2) for name, avg in training.items()}
            for name in usable:
                patterns[name][mask] += haufe_pattern(directions[name][-1], training[name][-1])
            for name, (train_contrast, test_contrast) in tests.items():
                auc, accuracy = score_matrices(directions[train_contrast], means[train_contrast],
                                               averages[test][test_contrast][..., mask])
                totals[name] += auc
                accuracy_totals[name] += accuracy
    details["matrices"] = {name: (matrix / (2 * DRAWS)).tolist() for name, matrix in totals.items()}
    details["accuracy_matrices"] = {name: (matrix / (2 * DRAWS)).tolist()
                                    for name, matrix in accuracy_totals.items()}
    n_folds = keep.sum(axis=0)
    details["haufe_patterns"] = {
        name: [float(value / (folds * DRAWS)) if folds else None
               for value, folds in zip(pattern, n_folds, strict=True)]
        for name, pattern in patterns.items()
    }
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--trials-per-average", type=int, choices=(1, 2, 3), default=TRIALS_PER_AVERAGE)
    parser.add_argument("--minimum-averages", type=int, default=MIN_AVERAGES)
    parser.add_argument("--channel-qc", action="store_true",
                        help="Exclude channels with high training-run prestimulus noise")
    args = parser.parse_args()
    if args.minimum_averages < 2:
        parser.error("Each class needs at least two training examples to estimate the covariance")
    paths = json.loads(args.inventory.read_text())["eeg"][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"metrics": ["auc", "balanced_accuracy"], "haufe_units": "µV per SD of the training score",
            "windows_ms": WINDOWS, "primary_window_ms": PRIMARY, "draws": DRAWS,
            "trials_per_average": args.trials_per_average, "minimum_averages": args.minimum_averages,
            "channel_qc": "Training-run 90th percentile baseline RMS <= max(25 µV, six times the across-channel median)"
                          if args.channel_qc else "Retained EEG channels",
            "participants_requested": len(paths)}
    method = args.output / "method.json"
    if method.exists() and json.loads(method.read_text()) != json.loads(json.dumps(meta)):
        parser.error("Use a separate output directory for different decoding settings")
    method.write_text(json.dumps(meta, indent=2))
    mistakes = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = {}
        for path in paths:
            subject = Path(path).parent.name
            if not (args.output / f"{subject}.json").exists():
                jobs[workers.submit(run_subject, path, args.trials_per_average, args.minimum_averages, args.channel_qc)] = subject
        for job in as_completed(jobs):
            subject = jobs[job]
            try:
                result = job.result()
            except Exception as error:
                mistakes[subject] = f"{type(error).__name__}: {error}"
                print(subject, mistakes[subject], flush=True)
                continue
            (args.output / f"{subject}.json").write_text(json.dumps(result))
            print(subject, result["averages_per_class"], sorted(result["matrices"]), flush=True)
    if mistakes:
        (args.output / "errors.json").write_text(json.dumps(mistakes, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
