"""Generate hourly decisions for one grid, path and model fit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandapower as pp
import torch
from diffusion import HISTORY, load_diffusion
from fastpf import FastPowerFlow
from grid_data import Q_OVER_P
from mixture import GaussianMixtureBelief
from persistence import PersistenceBelief
from policy import BankIndex, bin_index, fit_bins, run_policy
from telemetry import calibrate, observe, urban_path

DEFAULT_PATH = {"urban": 52001, "semi-urban": 63001, "capped": 74011}
COLUMNS = [
    "grid",
    "path",
    "fit",
    "hour",
    "model",
    "support",
    "policy",
    "budget",
    "price",
    "unsafe",
    "action",
    "n_queries",
    "p_unsafe",
]
# Each tuple gives minimum support, query rule, budget and price.
PRIMARY = [(2, "none", 0, 0.0), (2, "evsi", 2, 0.0)]
POLICIES = PRIMARY + [
    (2, "evsi", 1, 0.0),
    (2, "evsi", 2, 0.05),
    (2, "evsi", 2, 0.10),
    (2, "evsi", 2, 0.20),
    (2, "random", 2, 0.0),
    (2, "sensitivity", 2, 0.0),
    (8, "none", 0, 0.0),
    (8, "evsi", 2, 0.0),
    (8, "evsi", 2, 0.20),
]


def test_path(grid, data, meta, path, params):
    upper = data["upper"]
    if grid == "urban":
        truth, mask = urban_path(data, meta, path, params)
    else:
        truth = data["x"][meta["validation_end"] :]
        if grid == "capped":
            limits = [c["sn_mva"] if c["element"] == "sgen" else np.inf for c in meta["channels"]]
            truth = np.minimum(truth, limits)
            upper = np.minimum(upper, limits)
        mask = observe(truth, params, path)
    return truth, mask, upper


def evaluate(grid, path, seed, hours):
    source = "urban" if grid == "urban" else "semi-urban"
    folder = Path("data") / source
    models = Path("models") / source / str(seed)
    meta = json.loads((folder / "metadata.json").read_text())
    with np.load(folder / "dataset.npz") as archive:
        data = dict(archive)
    solver = FastPowerFlow(
        pp.from_json(str(folder / "net.json")),
        data["load_p"],
        data["sgen_p"],
        meta["channels"],
        Q_OVER_P,
        monitored_bus_filter=lambda b: b.vn_kv < 100,
        storage_p=data.get("storage_p"),
        sgen_q_over_p=meta.get("sgen_q_over_p"),
    )
    x, end, start = data["x"], meta["train_end"], meta["validation_end"]
    params = calibrate(x, end)
    pb = PersistenceBelief(x, observe(x, params, 17), end)
    diffusion = load_diffusion(models / "diffusion.pt", clip=None if grid == "urban" else 24.0)
    gmm = GaussianMixtureBelief(models)
    truth, mask, upper = test_path(grid, data, meta, path, params)
    bins = fit_bins(x[:end])
    n = 384 if grid == "urban" else 256
    rules = PRIMARY if grid == "capped" else POLICIES

    for h in range(HISTORY, HISTORY + hours):
        clock = start + h
        label, ok = solver.label(clock, truth[h : h + 1])
        if not ok.item():
            raise ValueError(f"Power flow failed at hour {clock}")
        history = truth[h - HISTORY : h], mask[h - HISTORY : h]

        def sample(model, size, code, clock=clock, history=history):
            rng = np.random.default_rng(np.random.SeedSequence([path, clock, 2027, code]))
            return np.clip(model.sample(*history, size, rng), data["lower"], upper)

        def query(j, current=truth[h]):
            return bin_index(bins, j, current[j])

        base = sample(pb, 512, 11)
        banks = [
            ("P-boot", 0, base),
            ("Diffusion", seed, np.vstack((sample(diffusion, n, 23), base[: 512 - n]))),
            ("GMM", seed, np.vstack((sample(gmm, n, 39), base[: 512 - n]))),
        ]
        for name, fit, bank in banks:
            index = BankIndex(bank, *solver.label(clock, bank), bins)
            for support, policy, budget, price in rules:
                out = run_policy(
                    index,
                    policy,
                    budget,
                    query,
                    min_support=support,
                    min_ess=support,
                    query_cost=price,
                    seed=clock + path,
                    sensitivity=data["sensitivity"],
                )
                yield (
                    grid,
                    path,
                    fit,
                    clock,
                    name,
                    support,
                    policy,
                    budget,
                    price,
                    int(label.item()),
                    out["action"],
                    out["queries"],
                    out["p_unsafe"] if policy == "none" else None,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=list(DEFAULT_PATH), default="urban")
    parser.add_argument("--path", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hours", type=int, default=1728)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.hours <= 1728:
        parser.error("--hours must be between 1 and 1728")
    path = args.path if args.path is not None else DEFAULT_PATH[args.grid]
    dest = args.output or Path(f"runs/{args.grid}_{path}_{args.seed}.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with dest.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(evaluate(args.grid, path, args.seed, args.hours))
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
