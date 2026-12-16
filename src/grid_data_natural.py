"""Semi-urban SimBench profiles with uncapped generation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from grid_data import (
    HETERO_RHO,
    HETERO_SIGMA,
    POWER_FACTOR,
    Q_OVER_P,
    _ar1_multipliers,
    _hourly,
    find_feeders,
)

GRID_CODE = "1-MV-semiurb--1-sw"
SGEN_Q = 0.0  # distributed generators at unity power factor; loads at PF 0.97 lagging


def select_channels(net, feeders):
    channels = []
    for f_id, buses in enumerate(feeders):
        gens = net.sgen.loc[net.sgen.in_service & net.sgen.bus.isin(buses)].sort_values(
            ["sn_mva", "p_mw"], ascending=False
        )
        loads = net.load.loc[net.load.in_service & net.load.bus.isin(buses)].sort_values(
            ["sn_mva", "p_mw"], ascending=False
        )
        for element, frame in (("sgen", gens), ("load", loads)):
            if not len(frame):
                raise ValueError(f"Feeder {f_id} lacks a {element}")
            row = frame.iloc[0]
            channels.append(
                {
                    "element": element,
                    "index": int(row.name),
                    "feeder": f_id,
                    "bus": int(row.bus),
                    "profile": str(row.profile),
                    "type": str(row.get("type", "")),
                    "sn_mva": float(row.sn_mva),
                }
            )
    return channels


def build(out_dir: Path, hours=8760, seed=17):
    import warnings

    warnings.filterwarnings("ignore")
    import pandapower as pp
    import simbench as sb
    from fastpf import FastPowerFlow

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    net = sb.get_simbench_net(GRID_CODE)
    feeders, substation = find_feeders(net)
    channels = select_channels(net, feeders)
    k = len(channels)
    absolute = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    load_p = _hourly(absolute[("load", "p_mw")], net.load.index, hours)
    sgen_p = _hourly(absolute[("sgen", "p_mw")], net.sgen.index, hours)
    storage_p = _hourly(absolute[("storage", "p_mw")], net.storage.index, hours)
    net.pop("profiles", None)
    lpos = {int(i): j for j, i in enumerate(net.load.index)}
    spos = {int(i): j for j, i in enumerate(net.sgen.index)}
    rng = np.random.default_rng(seed)
    hetero = _ar1_multipliers(rng, hours, k)
    base = np.column_stack(
        [
            (load_p[:, lpos[c["index"]]] if c["element"] == "load" else sgen_p[:, spos[c["index"]]])
            for c in channels
        ]
    )
    x = base * hetero
    for j, c in enumerate(channels):
        if c["element"] == "load":
            load_p[:, lpos[c["index"]]] = x[:, j]
        else:
            sgen_p[:, spos[c["index"]]] = x[:, j]
    train_end, val_end = int(hours * 0.6), int(hours * 0.8)
    pp.to_json(net, str(out_dir / "net.json"))
    pf = FastPowerFlow(
        pp.from_json(str(out_dir / "net.json")),
        load_p,
        sgen_p,
        channels,
        Q_OVER_P,
        monitored_bus_filter=lambda q: q.vn_kv < 100,
        storage_p=storage_p,
        sgen_q_over_p=SGEN_Q,
    )
    truth = np.zeros(hours, dtype=bool)
    valid = np.zeros(hours, dtype=bool)
    diag = np.full((hours, 3), np.nan)
    for h in range(hours):
        u, v = pf.label(h, x[h][None])
        truth[h], valid[h], diag[h] = u[0], v[0], pf.last_metrics[0]
    # Cross-check a sample of hours against pandapower itself.
    check = np.arange(0, hours, 73)
    mism = 0
    for h in check:
        m = pf._pandapower(int(h), x[h])
        lab = (m[0] < 0.95) or (m[1] > 1.05) or (m[2] > 100)
        mism += int(lab != truth[h])
    # Static injection sensitivity (finite difference at 8 training hours), for the sensitivity policy.
    sens_hours = np.linspace(24, train_end - 1, 8, dtype=int)
    sensitivity = np.zeros(k)
    for h in sens_hours:
        pf.label(int(h), x[h][None])
        lo0, hi0, l0 = pf.last_metrics[0]
        for j in range(k):
            bumped = x[h].copy()
            bumped[j] += 0.5
            pf.label(int(h), bumped[None])
            lo1, hi1, l1 = pf.last_metrics[0]
            sensitivity[j] += (
                max(
                    abs(l1 - l0) / max(100 - l0, 1e-3),
                    abs(hi1 - hi0) / max(1.05 - hi0, 1e-3),
                    abs(lo0 - lo1) / max(lo0 - 0.95, 1e-3),
                )
                / 0.5
            )
    sensitivity /= len(sens_hours)
    upper = x[:train_end].max(axis=0) * 1.10
    lower = np.zeros(k)
    zeros = np.zeros(hours, dtype=bool)
    np.savez_compressed(
        out_dir / "dataset.npz",
        x=x,
        base_x=x,
        load_p=load_p,
        sgen_p=sgen_p,
        storage_p=storage_p,
        stress_feeder=np.full(hours, -1),
        stressed=zeros,
        truth_unsafe=truth,
        truth_valid=valid,
        truth_vmin=diag[:, 0],
        truth_vmax=diag[:, 1],
        truth_loading=diag[:, 2],
        lower=lower,
        upper=upper,
        hour=np.arange(hours),
        sensitivity=sensitivity,
    )
    audit = {}
    for name, (a, b) in {
        "train": (0, train_end),
        "validation": (train_end, val_end),
        "test": (val_end, hours),
    }.items():
        audit[name] = {
            "hours": b - a,
            "unsafe_hours": int(truth[a:b].sum()),
            "unsafe_rate": float(truth[a:b].mean()),
            "solver_failures": int((~valid[a:b]).sum()),
            "overvoltage": int((diag[a:b, 1] > 1.05).sum()),
            "undervoltage": int((diag[a:b, 0] < 0.95).sum()),
            "overload": int((diag[a:b, 2] > 100).sum()),
        }
    meta = {
        "grid": GRID_CODE,
        "hours": hours,
        "seed": seed,
        "channels": channels,
        "feeders": feeders,
        "substation_buses": substation,
        "train_end": train_end,
        "validation_end": val_end,
        "splits": {
            "train": [0, train_end],
            "validation": [train_end, val_end],
            "test": [val_end, hours],
        },
        "bounds": {"lower": lower.tolist(), "upper": upper.tolist()},
        "power_factor": POWER_FACTOR,
        "sgen_q_over_p": SGEN_Q,
        "heterogeneity": {"sigma": HETERO_SIGMA, "rho": HETERO_RHO},
        "stress": None,
        "storage": "known background schedule, q = 0",
        "pandapower_crosscheck": {"hours": len(check), "label_mismatches": mism},
        "fast_solver_fallbacks": pf.fallbacks,
        "injection_sensitivity": sensitivity.tolist(),
        "unsafe_definition": "Any supplied in-service MV bus outside [0.95,1.05] pu or MV line loading above 100%.",
        "audit": audit,
        "build_seconds": time.perf_counter() - started,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/semi-urban"))
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    m = build(a.output, seed=a.seed)
    print(
        json.dumps(m["audit"], indent=1),
        m["pandapower_crosscheck"],
        "fallbacks",
        m["fast_solver_fallbacks"],
    )
    print([(c["element"], c["type"], round(c["sn_mva"], 2)) for c in m["channels"]])
