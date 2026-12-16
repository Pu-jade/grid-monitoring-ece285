"""Calibrate load-dependent reporting gaps using only the training hours."""

import numpy as np
from numba import njit


@njit(cache=True)
def interval_missing(score, intercept, uniforms, durations):
    out = np.zeros(len(score), np.bool_)
    free = 0
    for t in range(len(score)):
        if t >= free and uniforms[t] < 1 / (1 + np.exp(-(score[t] + intercept))):
            stop = min(t + durations[t], len(score))
            out[t:stop] = True
            free = stop + 1
    return out


def draw_gaps(x, seed):
    rng = np.random.default_rng(seed)
    return rng.random(x.shape), rng.integers(1, 7, size=x.shape)


def calibrate(x, end, seed=17):
    u, d = draw_gaps(x, seed)
    center = np.median(x[:end], axis=0)
    q25, q75 = np.quantile(x[:end], [0.25, 0.75], axis=0)
    spread = np.maximum((q75 - q25) / 1.349, 1e-6)
    z = np.clip((x[:end] - center) / spread, -3, 3)
    grid = np.linspace(-7, 0, 141)
    bias = []
    for j in range(x.shape[1]):
        missing = [interval_missing(z[:, j], b, u[:end, j], d[:end, j]).mean() for b in grid]
        bias.append(grid[np.argmin(np.abs(np.array(missing) - 0.15))])
    return center, spread, bias


def observe(x, params, seed):
    center, spread, bias = params
    z = np.clip((x - center) / spread, -3, 3)
    u, d = draw_gaps(x, seed)
    return np.column_stack(
        [~interval_missing(z[:, j], b, u[:, j], d[:, j]) for j, b in enumerate(bias)]
    )


def urban_path(data, meta, seed, params):
    start = meta["validation_end"]
    truth = data["base_x"][start:].copy()
    n = len(truth)
    a, b = np.random.SeedSequence(seed).spawn(2)
    stress_rng = np.random.default_rng(a)
    spec = meta["stress"]
    width = spec["block_hours"]
    assert start % width == 0
    nblocks = (n + width - 1) // width
    feed = np.array([c["feeder"] for c in meta["channels"]])
    on = stress_rng.random(nblocks) < spec["block_probability"]
    feeders = stress_rng.choice(np.unique(feed), size=nblocks)
    sizes = spec["scale_mw"] * stress_rng.uniform(*spec["spread"], size=(nblocks, 2))
    for i in np.flatnonzero(on):
        truth[i * width : (i + 1) * width, feed == feeders[i]] += sizes[i]
    return truth, observe(truth, params, b)
