"""Cross-fit the irrelevant reference and predict target-minus-irrelevant activity."""
import numpy as np
from scipy import linalg, signal

import analyze_timing as timing
from analyze_role import GRID_MS
from analyze_response import fit_preparation, coefficients, score, LAGS, BINS, rt_waveforms
from analyze_timing_control import (kernel_geometry, predict_fold, extract_components,
                                   new_sums, sum_waveforms, wave_means, pack)

DURATIONS = (.5, 1., 1.5)
POST = np.isin(GRID_MS, timing.TIME)
COMPONENTS = ("observed", "onset", "offset", "response")


def image_design(rows, clock):
    duration = np.asarray([r["duration_s"] for r in rows])
    offsets = np.asarray([r["offset_ms"] for r in rows])
    onset = timing.raised_cosines(clock, *timing.BASIS[0])
    return np.concatenate(
        [onset[None] * (duration == d)[:, None, None] for d in DURATIONS]
        + [timing.raised_cosines(clock[None] - offsets[:, None], *timing.BASIS[1])], axis=-1)


def masks(rows, clock):
    support = clock[None] < np.asarray([r["next_onset_ms"] for r in rows])[:, None]
    parity = np.asarray([int(r["run"]) % 2 for r in rows])
    return support, parity


def sufficient_reference(target_rows, reference_rows):
    needed = {r["duration_s"] for r in target_rows}
    for parity in (0, 1):
        available = [r["duration_s"] for r in reference_rows if int(r["run"]) % 2 == parity]
        if len(available) < 10 or not needed <= set(available):
            return False
    return True


def reference_operators(target_rows, reference_rows, clock):
    xref = image_design(reference_rows, timing.TIME)
    xtarget = image_design(target_rows, clock)
    support, parity = masks(reference_rows, timing.TIME)
    operators = []
    for p in (0, 1):
        train = support & (parity[:, None] != p)
        design = xref[train]
        lhs = design.T @ design + timing.PENALTY * np.eye(design.shape[1])
        operators.append((train, design, linalg.cho_factor(lhs), xtarget))
    return operators


def subtract_reference(operator, target, irrelevant):
    train, design, factor, predict = operator
    reference = irrelevant[:, POST] if irrelevant.shape[1] == len(GRID_MS) else irrelevant
    beta = linalg.cho_solve(factor, design.T @ reference[train], check_finite=False)
    return target - predict @ beta


def response_kernels(prepared, traces, onset_bounds):
    onset_basis = timing.raised_cosines(timing.TIME, *timing.BASIS[0])
    use = (timing.TIME >= onset_bounds[0]) & (timing.TIME < onset_bounds[1])
    onset_basis = onset_basis[use].mean(axis=0)
    response_basis = timing.raised_cosines(LAGS, *timing.BASIS[2])
    onset, response, signs = [], [], []
    for index, (train, _, models) in enumerate(prepared[0]):
        y = traces[index][:, POST][train]
        beta = coefficients(models[-1], y)
        onset.append(onset_basis @ beta[:len(onset_basis)])
        response.append(response_basis @ beta[-response_basis.shape[1]:])
        time = (timing.TIME >= 250) & (timing.TIME < 750)
        signs.append(np.where(traces[index][:, POST][train & time].mean(axis=0) < 0, -1, 1))
    return np.asarray(onset), np.asarray(response), np.asarray(signs)


def gain_ladder(errors):
    return 100 * (errors[:-1] - errors[1:]) / errors[:-1]


def standard_analysis(rows, prepared, traces):
    timing_sse = score(prepared, traces)
    zero = sum(np.square(trace[:, POST][op[1]]).sum(axis=0)
               for trace, op in zip(traces, prepared[0]))
    return gain_ladder(np.vstack((zero, timing_sse[:3]))), timing_sse


def controls(rows, traces, seed, *, align=False, prepared=None):
    geometry = kernel_geometry(rows, seed)
    total, counts = new_sums(traces[0].shape[-1], full=True)
    n = traces[0].shape[-1]
    errors = np.zeros((6, n))
    for p, values in enumerate(traces):
        loss, _, _ = predict_fold(geometry, values[:, POST], p)
        scored, mask, terms = extract_components(geometry, rows, values, p)
        np.testing.assert_allclose(scored, loss[1], rtol=1e-9, atol=1e-8)
        errors += loss
        train = prepared[0][p][0] if align else None
        late = (timing.TIME >= 250) & (timing.TIME < 750)
        sign = np.where(values[:, POST][train & late].mean(axis=0) < 0, -1., 1.) if align else np.ones(n)
        sum_waveforms(total, counts, geometry, mask, terms, sign)
    return 100 * (1 - errors[1:] / errors[0]), pack(wave_means(total, counts), full=True)


def recovery(target_rows, reference_rows, prepared, seed):
    """Simulate both conditions, including common evoked activity and reference noise."""
    rng = np.random.default_rng(seed)
    operators = reference_operators(target_rows, reference_rows, timing.TIME)
    _, _, _, (onset, offset, response), _ = timing.timing_design(target_rows)
    ref_offset = timing.TIME[None] - np.asarray([r["offset_ms"] for r in reference_rows])[:, None]

    def common(offsets):
        return (.35 * np.exp(-.5 * ((timing.TIME - 135) / 35)**2)
                + .3 * np.exp(-.5 * ((offsets - 160) / 65)**2) * (offsets >= 0))

    def noise(n):
        return signal.lfilter([np.sqrt(1 - .87**2)], [1, -.87],
                             rng.normal(size=(n, len(timing.TIME), 20)), axis=1)

    irrelevant = common(ref_offset)[..., None] + noise(len(reference_rows))
    target = common(offset)[..., None] + noise(len(target_rows))
    baseline = [subtract_reference(op, target, irrelevant) for op in operators]
    onset_wave = np.exp(-.5 * ((onset - 510) / 125)**2)
    off_wave = np.exp(-.5 * ((offset - 160) / 65)**2) * (offset >= 0)
    press_wave = np.exp(-.5 * ((response + 90) / 70)**2)
    result = []
    for amplitude in (.12, .30, .70):
        for model, injected in (("zero", np.zeros_like(onset_wave)), ("onset", onset_wave),
             ("onset_offset", onset_wave + amplitude * off_wave),
             ("onset_offset_response", onset_wave + amplitude * (off_wave + press_wave))):
            loss = np.zeros((4,20))
            for base, op in zip(baseline, prepared[0]):
                y = base + injected[..., None]
                loss[0] += np.square(y[op[1]]).sum(axis=0)
                loss[1:] += timing.fold_results(op, y)[0]
            result.append(dict(amplitude=amplitude, truth=model,
                               winner_counts=np.bincount(loss.argmin(axis=0), minlength=4).tolist()))
    return result


def primary_curves(rows, prepared, traces):
    """Group image-locked target contrast and the terms from the model scored in 3C."""
    _, _, split, _, cuts = timing.timing_design(rows)
    full = [timing.raised_cosines(relative, *limits) for relative, limits in zip(
        (np.broadcast_to(GRID_MS, (len(rows), len(GRID_MS))),
         GRID_MS[None] - np.asarray([r["offset_ms"] for r in rows])[:, None],
         GRID_MS[None] - np.asarray([r["rt_ms"] for r in rows])[:, None]), timing.BASIS)]
    support, _ = masks(rows, GRID_MS)
    duration = np.asarray([r["duration_s"] for r in rows])
    sums = {str(d): {k: np.zeros(len(GRID_MS)) for k in ("counts", *COMPONENTS)} for d in DURATIONS}
    for p, (train, test, models) in enumerate(prepared[0]):
        y = traces[p]
        beta = coefficients(models[-1], y[:, POST][train])
        parts = [basis @ beta[lo:hi] for basis, lo, hi in zip(full, [0, *cuts[:-1]], cuts)]
        np.testing.assert_allclose(sum(parts)[:, POST][test], models[-1][2] @ beta, atol=1e-8)
        for d, entry in sums.items():
            use = support & (split[:, None] == p) & (duration[:, None] == float(d))
            entry["counts"] += use.sum(axis=0)
            for name, waveform in zip(COMPONENTS, (y, *parts)):
                entry[name] += np.where(use, waveform[..., 0], 0).sum(axis=0)
    return {d: {k: v.tolist() for k, v in row.items()} for d, row in sums.items()}
