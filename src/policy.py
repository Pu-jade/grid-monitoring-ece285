"""Alarm risk and sequential meter queries on an AC-labeled scenario bank."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MISS, FALSE_ALARM, ABSTAIN = 10.0, 1.0, 2.0
TIE_DECIMALS = 12


def fit_bins(train_x: np.ndarray, quantiles=(0.25, 0.75, 0.97)) -> list[np.ndarray]:
    """Fit bins per channel from training quantiles, with infinite outer edges.

    Duplicate quantiles are removed; a constant channel has no internal edges.
    Edges equal to the minimum are removed so zero-heavy channels do not create
    a permanently empty first bin. ``searchsorted(..., side='right')`` assigns bins.
    """
    x = np.asarray(train_x, dtype=float)
    if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("train_x must be a nonempty, finite [time, channel] array")
    result = []
    for column in x.T:
        edges = np.unique(np.quantile(column, list(quantiles)))
        edges = edges[(edges > column.min()) & (edges < column.max())]
        result.append(edges)
    return result


def bin_index(bins, channel, value) -> int:
    return int(np.searchsorted(bins[channel], value, side="right"))


def _weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite, nonnegative, and match bank size")
    total = w.sum()
    return w / total if total > 0 else np.zeros(n, dtype=float)


def _decision(unsafe, valid, weights, min_support, min_ess):
    labels = np.asarray(unsafe, dtype=float)
    validity = np.asarray(valid, dtype=bool)
    if labels.ndim != 1 or validity.shape != labels.shape:
        raise ValueError("unsafe and valid must be matching one-dimensional arrays")
    if min_support < 1 or min_ess <= 0:
        raise ValueError("support and ESS thresholds must be positive")
    w = _weights(weights, len(labels))
    positive = w > 0
    support = int(positive.sum())
    ess = float(1 / np.dot(w, w)) if support else 0.0
    if not support:
        return 2, ABSTAIN, float("nan"), ess, "empty_support"
    # Invalid positive-weight scenarios cannot be silently removed/reweighted.
    if not validity[positive].all() or not np.isfinite(labels[positive]).all():
        return 2, ABSTAIN, float("nan"), ess, "invalid_power_flow"
    if not np.isin(labels[positive], [0, 1]).all():
        raise ValueError("valid unsafe labels must be binary")
    p = float(np.dot(w[positive], labels[positive]))
    if support < min_support:
        return 2, ABSTAIN, p, ess, "insufficient_support"
    if ess + 1e-12 < min_ess:
        return 2, ABSTAIN, p, ess, "insufficient_ess"
    miss_risk, alarm_risk = MISS * p, FALSE_ALARM * (1 - p)
    # Exact Bayes ties (p == 1/11, possible with 11k surviving scenarios) are
    # resolved as "quiet" independently of floating-point summation order.
    action = int(alarm_risk < miss_risk - 1e-12)
    return action, min(miss_risk, alarm_risk), p, ess, "valid"


def _observe(query_response, chosen, bins):
    observed_bin = query_response(chosen)
    if not isinstance(observed_bin, (int, np.integer)):
        raise TypeError("query_response must return an integer bin index")
    observed_bin = int(observed_bin)
    if not 0 <= observed_bin <= len(bins[chosen]):
        raise ValueError("query_response returned a bin outside the fitted edges")
    return observed_bin


class BankIndex:
    """Precomputed bin one-hot tensor for one bank (shared across policies)."""

    def __init__(self, bank, unsafe, valid, bins):
        self.x = np.asarray(bank, dtype=float)
        n, k = self.x.shape
        self.n, self.k = n, k
        self.unsafe = np.asarray(unsafe, dtype=float)
        self.valid = np.asarray(valid, dtype=bool)
        self.bins = bins
        self.nb = max(len(b) for b in bins) + 1
        ids = np.stack(
            [np.searchsorted(bins[j], self.x[:, j], side="right") for j in range(k)], axis=1
        )
        self.ids = ids
        onehot = np.zeros((n, k, self.nb))
        onehot[np.arange(n)[:, None], np.arange(k)[None], ids] = 1.0
        self.onehot = onehot
        # Labels used inside dot products; invalid scenarios contribute via the invalid count.
        self.u = np.where(self.valid & np.isfinite(self.unsafe), np.nan_to_num(self.unsafe), 0.0)
        self.invalid = (~self.valid | ~np.isfinite(self.unsafe)).astype(float)

    def evsi(self, w, min_support, min_ess):
        """EVSI of every channel at normalised weights ``w`` (vector [k])."""
        before = _decision(self.unsafe, self.valid, w, min_support, min_ess)[1]
        pos = (w > 0).astype(float)
        oh = self.onehot
        mass = np.einsum("n,nkb->kb", w, oh)  # P(bin)
        count = np.einsum("n,nkb->kb", pos, oh)  # support
        bad = np.einsum("n,nkb->kb", pos * self.invalid, oh)  # invalid in branch
        wu = np.einsum("n,nkb->kb", w * self.u, oh)
        w2 = np.einsum("n,nkb->kb", w * w, oh)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(mass > 0, wu / mass, 0.0)
            ess = np.where(w2 > 0, mass * mass / w2, 0.0)
        r = np.minimum(MISS * p, FALSE_ALARM * (1 - p))
        forced = (bad > 0) | (count < min_support) | (ess + 1e-12 < min_ess)
        r = np.where(forced, ABSTAIN, r)
        after = np.where(mass > 0, mass * r, 0.0).sum(axis=1)
        return before - after


def run_policy(
    index: BankIndex,
    policy: str,
    budget: int,
    query_response: Callable[[int], int],
    min_support=2,
    min_ess=2,
    query_cost=0.0,
    seed=17,
    sensitivity=None,
) -> dict:
    """Choose a channel before requesting its bin through query_response."""
    policy = policy.lower()
    n, k = index.n, index.k
    if policy not in {"evsi", "variance", "random", "none", "sensitivity"}:
        raise ValueError("unknown policy")
    weights = np.full(n, 1.0 / n)
    rng = np.random.default_rng(seed)
    if policy == "sensitivity":
        sensitivity = np.abs(np.asarray(sensitivity, dtype=float))
    queried, observations, query_values = [], [], []
    reason = "no_query" if policy == "none" or budget == 0 else "budget_exhausted"
    x = index.x
    while len(queried) < min(budget, k) and policy != "none":
        state = _decision(index.unsafe, index.valid, weights, min_support, min_ess)
        if state[0] == 2:
            reason = state[4]
            break
        available = [j for j in range(k) if j not in queried]
        if policy == "evsi":
            values = np.round(index.evsi(weights, min_support, min_ess)[available], TIE_DECIMALS)
            best = int(np.argmax(values))
            if values[best] <= query_cost:
                reason = "no_positive_value"
                break
            chosen = available[best]
            query_values.append(float(values[best]))
        elif policy in ("variance", "sensitivity"):
            mean = weights @ x
            variance = weights @ ((x - mean) ** 2)
            score = variance if policy == "variance" else sensitivity * np.sqrt(variance)
            chosen = available[int(np.argmax(score[available]))]
        else:
            chosen = int(rng.choice(available))
        observed_bin = _observe(query_response, chosen, index.bins)
        queried.append(int(chosen))
        observations.append({"channel": int(chosen), "bin": observed_bin})
        weights = weights * (index.ids[:, chosen] == observed_bin)
        if weights.sum() == 0:
            reason = "empty_observed_bin"
            break
        weights /= weights.sum()
    action, _, p, ess, state_reason = _decision(
        index.unsafe, index.valid, weights, min_support, min_ess
    )
    if action == 2 and reason != "empty_observed_bin":
        reason = state_reason
    return {
        "action": int(action),
        "p_unsafe": float(p),
        "queries": len(queried),
        "queried": queried,
        "ess": float(ess),
        "reason": reason,
        "observations": observations,
        "query_values": query_values,
    }
