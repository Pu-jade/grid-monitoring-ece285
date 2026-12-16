"""Age-matched persistence bootstrap."""

import numpy as np
from diffusion import HISTORY

AGE_BUCKETS = (1, 2, 3, 6, 12, 24, 25)


def last_observation(x_history, mask_history, fallback):
    """Last reported value per channel and its age in hours (25 = never in 24 h)."""
    x_history = np.asarray(x_history, dtype=float)
    mask_history = np.asarray(mask_history, dtype=bool)
    value = np.asarray(fallback, dtype=float).copy()
    age = np.full(x_history.shape[1], HISTORY + 1)
    for t in range(HISTORY):
        value = np.where(mask_history[t], x_history[t], value)
        age = np.where(mask_history[t], HISTORY - t, age)
    return value, age


def _bucket(age):
    return np.searchsorted(AGE_BUCKETS, age, side="left")


class PersistenceBelief:
    """Resample a training increment independently for each channel and report age."""

    def __init__(self, x, mask, train_end, history=HISTORY):
        x = np.asarray(x, dtype=float)
        mask = np.asarray(mask, dtype=bool)
        self.fallback = np.median(x[:train_end], axis=0)
        k = x.shape[1]
        pools = [[[] for _ in AGE_BUCKETS] for _ in range(k)]
        for t in range(history, train_end):
            value, age = last_observation(x[t - history : t], mask[t - history : t], self.fallback)
            change = x[t] - value
            for j, b in enumerate(_bucket(age)):
                pools[j][b].append(change[j])
        # Empty buckets borrow from the nearest older bucket of the same channel.
        self.pools = []
        for j in range(k):
            filled = []
            for b in range(len(AGE_BUCKETS)):
                cand = next(
                    (
                        pools[j][c]
                        for c in list(range(b, len(AGE_BUCKETS))) + list(range(b - 1, -1, -1))
                        if len(pools[j][c])
                    ),
                    [0.0],
                )
                filled.append(np.asarray(cand, dtype=float))
            self.pools.append(filled)

    def sample(self, x_history, mask_history, n, rng):
        value, age = last_observation(x_history, mask_history, self.fallback)
        if n is None:
            return value[None]
        bank = np.empty((n, len(value)))
        for j, b in enumerate(_bucket(age)):
            pool = self.pools[j][b]
            bank[:, j] = value[j] + pool[rng.integers(0, len(pool), n)]
        return np.maximum(bank, 0.0)
