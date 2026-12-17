"""Recompute the report's main comparisons from the hourly test records."""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv.gz")


def loss(unsafe, action):
    if not (unsafe.isin([0, 1]).all() and action.isin([0, 1, 2]).all()):
        raise ValueError("Unknown label or decision")
    return np.select([action == 2, action == 1], [2, 1 - unsafe], default=10 * unsafe)


def interval(delta):
    """Resample aligned weeks, counting the final two days at their actual length."""
    starts = np.arange(0, len(delta), 168)
    lengths = np.diff(np.r_[starts, len(delta)])
    totals = np.add.reduceat(delta, starts)
    n = len(starts)
    ix = np.random.default_rng(0).integers(n, size=(10000, n))
    means = totals[ix].sum(1) / lengths[ix].sum(1)
    return np.quantile(means, [0.025, 0.975])


def compare(title, records, model="Diffusion", base="P-boot"):
    # Average paired results at the same clock hour before drawing any blocks.
    means = records.groupby(["hour", "model"]).loss.mean().unstack()[[model, base]]
    assert means.index.tolist() == list(range(7032, 8760)) and means.notna().all().all()
    diff = (means[model] - means[base]).to_numpy()
    lo, hi = interval(diff)
    print(
        f"{title:23} {model} {means[model].mean():.4f}   {base} {means[base].mean():.4f}"
        f"   difference {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
    )
    return np.array([diff.mean(), lo, hi])


def check_mlp_masks(original):
    """Pair the two exploratory MLP runs by fit, hour and physical state."""
    fixed = read("mlp24_fixed").query("mechanism == 'mnar'")
    varied = original.query("model == 'MLP-24'")
    keys = ["seed", "hour", "truth_unsafe"]
    assert fixed.mask_seed.eq(17).all() and len(fixed) == len(varied) == 5184
    paired = fixed.merge(varied, on=keys, suffixes=("_fixed", "_varied"), validate="1:1")
    assert len(paired) == len(fixed)
    common = paired.query("seed == 17")
    assert len(common) == 1728 and common.free_action_fixed.equals(common.free_action_varied)
    a = loss(paired.truth_unsafe, paired.free_action_fixed).mean()
    b = loss(paired.truth_unsafe, paired.free_action_varied).mean()
    np.testing.assert_allclose(np.round([a, b], 3), [0.381, 0.338])
    print(f"Original MLP (clip 24)  fixed mask {a:.4f}   mask by fit {b:.4f}")


def main():
    original = read("original").query("mechanism == 'mnar'").rename(columns={"bank": "model"})
    assert original.groupby("hour").truth_unsafe.first().sum() == 192
    original["loss"] = loss(original.truth_unsafe, original.free_action)
    compare("Original urban", original, "Hybrid", "CSDI-MNAR")
    check_mlp_masks(original)
    first = read("first_replication")
    first["loss"] = loss(first.unsafe, first.action)
    assert first.groupby(["trajectory", "hour"]).unsafe.first().sum() == 858
    compare("First replication", first)

    d = read("decisions")
    d["loss"] = loss(d.unsafe, d.action)
    free = d.query("support == 2 and policy == 'evsi' and budget == 2 and price == 0")
    urban = free.query("grid == 'urban'")
    paired = urban.pivot(index=["path", "hour"], columns=["model", "fit"], values="loss")
    assert paired.shape == (5184, 7) and paired.notna().all().all()
    labels = urban.groupby(["path", "hour"]).unsafe
    assert labels.nunique().eq(1).all() and labels.first().sum() == 803
    cells = paired["Diffusion"].sub(paired["P-boot"][0], axis=0).groupby(level="path").mean()
    assert cells.shape == (3, 3) and (cells < 0).all().all()
    primary = compare("Crossed urban", urban)
    np.testing.assert_allclose(primary.round(4), [-0.1013, -0.1268, -0.0744])
    compare("Semi-urban, uncapped", free.query("grid == 'semi-urban'"))
    compare("Semi-urban, capped", free.query("grid == 'capped'"))
    print(f"\nCrossed urban loss reduction {-primary[0] / paired['P-boot'][0].mean():.1%}")
    print(cells.round(4).to_string())

    passive = d.query("grid == 'urban' and policy == 'none' and support == 2").copy()
    assert passive.p_unsafe.between(0, 1).all()
    passive["brier"] = (passive.p_unsafe - passive.unsafe) ** 2
    scores = (
        read("forecasts")
        .groupby("model")[["crps_kw", "energy_mw", "coverage90", "width90_kw"]]
        .mean()
    )
    print("\nCrossed urban forecasts and passive alarm loss")
    print(scores.join(passive.groupby("model")[["brier", "loss"]].mean()).round(4).to_string())

    ratings = read("ratings")
    unsafe = ratings.query("profile == 'archived' and unsafe == 1")
    over = (unsafe.generators_above_nominal > 0).sum()
    capped = ratings.query("profile == 'gen_nameplate_cap'").unsafe.sum()
    assert (over, len(unsafe), capped) == (56, 68, 40)
    print(f"\nGenerator ratings exceeded in {over}/{len(unsafe)} semi-urban violation hours.")
    print(f"After capping generation, {capped} violation hours remain.")


if __name__ == "__main__":
    main()
