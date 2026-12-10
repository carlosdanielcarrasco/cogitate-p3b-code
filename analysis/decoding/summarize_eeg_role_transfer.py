"""Summarize EEG role decoding across participants and render the transfer matrices."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

DIRECTIONS = ("target_to_relevant", "relevant_to_target")
TITLES = ("Train target vs. irrelevant\nTest relevant vs. irrelevant",
          "Train relevant vs. irrelevant\nTest target vs. irrelevant")
CONTRAST_LABELS = {
    "target_irrelevant": "Target vs. irrelevant",
    "relevant_irrelevant": "Relevant vs. irrelevant",
    "target_relevant": "Target vs. relevant",
}


def group_stats(values, null):
    n = len(values)
    mean = float(np.mean(values))
    se = float(stats.sem(values))
    if se:
        half = float(stats.t.ppf(.975, n - 1)) * se
        t = (mean - null) / se
        p = float(stats.t.sf(t, n - 1))
    else:
        half = 0.0
        p = .5 if mean == null else float(mean < null)
    return {"n": n, "mean": mean, "ci95": [mean - half, mean + half], "p_greater": p}


def holm(items, source, destination):
    ordered = sorted(items, key=lambda item: item[source])
    lower = 0.0
    for k, item in enumerate(ordered):
        lower = max(lower, min(1.0, (len(ordered) - k) * item[source]))
        item[destination] = lower


def plot(windows, primary, contrasts, output):
    time = windows.mean(axis=1)
    edges = (windows[0, 0], windows[-1, 1], windows[0, 0], windows[-1, 1])
    transfers = [contrasts[key][:, :-1, :-1] for key in DIRECTIONS]
    both = np.stack([values.mean(axis=0) for values in transfers])
    limit = max(.1, np.ceil(np.max(np.abs(both - .5)) * 20) / 20)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 10, "axes.titlesize": 11, "axes.linewidth": 1.0})
    fig = plt.figure(figsize=(10, 7.55), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, .65), width_ratios=(1, 1, .065))
    axes = [fig.add_subplot(grid[0, k]) for k in (0, 1)]
    cax = fig.add_subplot(grid[0, 2])
    line = fig.add_subplot(grid[1, :2])
    for i, (ax, matrix, title) in enumerate(zip(axes, both, TITLES, strict=True)):
        quad = ax.imshow(matrix, origin="lower", extent=edges, cmap="RdBu_r",
                         vmin=.5-limit, vmax=.5+limit, interpolation="none")
        ax.axhline(0, lw=.8, color="#3f454e", ls="--")
        ax.axvline(0, lw=.8, color="#3f454e", ls="--")
        ax.plot(time, time, lw=.8, color="#3f454e", alpha=.6)
        ax.set(xlabel="Test time from image onset (ms)", ylabel="Train time from image onset (ms)",
               title=title, xticks=(0, 250, 500, 750, 1000), yticks=(0, 250, 500, 750, 1000))
        ax.text(-.15, 1.04, chr(ord("a")+i), transform=ax.transAxes, fontweight="bold")
        if i:
            ax.set_ylabel("")
    fig.colorbar(quad, cax=cax, label="Held-out AUC")
    colors = ("#654185", "#187478")
    labels = ("Target → relevant non-target", "Relevant non-target → target")
    for scores, color, label in zip(transfers, colors, labels, strict=True):
        diagonal = np.diagonal(scores, axis1=1, axis2=2)
        mean = diagonal.mean(axis=0)
        interval = stats.sem(diagonal, axis=0) * stats.t.ppf(.975, len(diagonal) - 1)
        line.plot(time, mean, color=color, label=label, lw=1.8)
        line.fill_between(time, mean - interval, mean + interval, color=color, alpha=.17, lw=0)
    line.axhline(.5, lw=1, color="#454b56", ls="--")
    line.axvline(0, lw=.8, color="#3f454e", ls="--")
    line.axvspan(*primary, color="#c7d1df", alpha=.34, zorder=0)
    line.set(xlim=edges[:2], xlabel="Time from image onset (ms)", ylabel="Held-out AUC",
             title="Same-time transfer (matrix diagonals)")
    line.text(-.07, 1.0, "c", transform=line.transAxes, fontweight="bold")
    line.legend(frameon=False, loc="upper left", ncol=2)
    fig.suptitle(f"EEG cross-decoding between target and relevant non-target contrasts  (n = {len(transfers[0])})",
                 fontweight="bold")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.results / "method.json").read_text())
    windows = np.asarray(meta["windows_ms"][:-1])
    records = [json.loads(path.read_text()) for path in sorted(args.results.glob("sub-*.json"))]
    if len(records) != meta["participants_requested"]:
        raise ValueError(f"Incomplete cohort: {len(records)} of {meta['participants_requested']}")
    contrasts = {}
    reports = {}
    summaries = {}
    counts = {}
    for name in (*CONTRAST_LABELS, *DIRECTIONS):
        included = [entry for entry in records if name in entry["matrices"]]
        if len(included) < 2:
            raise ValueError(f"Too few participants for {name}")
        matrices = np.stack([entry["matrices"][name] for entry in included])
        assert np.isfinite(matrices).all() and np.all((matrices >= 0) & (matrices <= 1))
        contrasts[name] = matrices
        primary_auc = matrices[:, -1, -1]
        baseline_auc = np.diagonal(matrices[:, :-1, :-1], axis1=1, axis2=2)[:, windows[:, 1] <= 0].mean(axis=1)
        summaries[name] = {"p3b_window": group_stats(primary_auc, .5),
                           "prestimulus": group_stats(baseline_auc, .5),
                           "p3b_minus_prestimulus": group_stats(primary_auc - baseline_auc, 0)}
        reports[name] = matrices.mean(axis=0).tolist()
        counts[name] = [entry["subject"] for entry in included]
    for section in ("p3b_window", "prestimulus", "p3b_minus_prestimulus"):
        holm([summaries[name][section] for name in DIRECTIONS], "p_greater", "p_holm_transfer")
    assert counts[DIRECTIONS[0]] == counts[DIRECTIONS[1]]
    common = [entry for entry in records if DIRECTIONS[0] in entry["matrices"]]
    size = np.asarray([entry["averages_per_class"]["target_irrelevant"] for entry in common])
    method = meta | {"completed": len(records), "window_stats": summaries,
                     "median_averages_per_class_transfer": float(np.median(size)),
                     "min_averages_per_class_transfer": int(size.min()),
                     "max_averages_per_class_transfer": int(size.max()),
                     "cohorts": counts, "mean_matrices": reports}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(method, indent=2))
    plot(windows, meta["primary_window_ms"], contrasts, args.output / "EEG_Cross_Decoding.png")
    for title, item in summaries.items():
        print(title, json.dumps(item))
    print(f"Median averages per class for transfer: {np.median(size):g}")


if __name__ == "__main__":
    main()
