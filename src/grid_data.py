"""Urban SimBench network with six-hour stress blocks."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

GRID_CODE = "1-MV-urban--0-sw"
POWER_FACTOR = 0.97
Q_OVER_P = math.tan(math.acos(POWER_FACTOR))
HETERO_SIGMA, HETERO_RHO = 0.15, 0.8
STRESS_BLOCK, STRESS_PROB = 6, 0.30
STRESS_SPREAD = (0.75, 1.25)
STRESS_CANDIDATES = (2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 6.0)


def _hourly(frame, index, hours):
    """Average the four quarter-hour profile values within each hour."""
    values = frame.reindex(columns=index).to_numpy(dtype=float)
    if len(values) < hours * 4:
        raise ValueError(f"Requested {hours} hours; only {len(values) // 4} available")
    result = values[: hours * 4].reshape(hours, 4, len(index)).mean(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("SimBench profiles contain missing/nonfinite values")
    return result


def find_feeders(net):
    """Radial MV feeders: components left after removing the substation busbars."""
    import networkx as nx
    import pandapower.topology as top

    busbar_graph = top.create_nxgraph(
        net, respect_switches=True, include_trafos=False, include_lines=False
    )
    substation = set()
    for bus in net.trafo.lv_bus:
        substation |= set(nx.node_connected_component(busbar_graph, int(bus)))
    graph = top.create_nxgraph(net, respect_switches=True, include_trafos=False)
    graph.remove_nodes_from(substation)
    hv = {int(b) for b in net.trafo.hv_bus}
    feeders = [
        sorted(int(b) for b in c)
        for c in nx.connected_components(graph)
        if len(c) > 1 and not set(c) <= hv
    ]
    feeders = [f for f in feeders if net.load.bus.isin(f).any()]
    return sorted(feeders, key=min), sorted(int(b) for b in substation)


def select_channels(net, feeders):
    """Two channels per feeder from static ratings: largest load, then the largest
    load with a different profile shape (if any).  Never uses outcomes."""
    channels = []
    for f_id, buses in enumerate(feeders):
        loads = net.load.loc[net.load.in_service & net.load.bus.isin(buses)]
        loads = loads.sort_values(["sn_mva", "p_mw"], ascending=False)
        if len(loads) < 2:
            raise ValueError(f"Feeder {f_id} has fewer than two loads")
        first = loads.iloc[0]
        other = loads.iloc[1:]
        distinct = other.loc[other.profile != first.profile]
        second = distinct.iloc[0] if len(distinct) else other.iloc[0]
        for row in (first, second):
            channels.append(
                {
                    "element": "load",
                    "index": int(row.name),
                    "feeder": f_id,
                    "bus": int(row.bus),
                    "profile": str(row.profile),
                    "sn_mva": float(row.sn_mva),
                }
            )
    return channels


class _PowerFlow:
    def __init__(self, net, load_p, sgen_p, channels):
        import pandapower as pp
        from pandapower.topology import unsupplied_buses

        self.pp = pp
        self.net = net
        self.load_p = load_p
        self.sgen_p = sgen_p
        self.channels = channels
        self.retries = 0
        self.calls = 0
        unsupplied = set(unsupplied_buses(net))
        self.bus_index = net.bus.index[
            net.bus.in_service & ~net.bus.index.isin(unsupplied) & (net.bus.vn_kv < 100)
        ]
        self.line_index = net.line.index[
            net.line.in_service
            & net.line.from_bus.isin(self.bus_index)
            & net.line.to_bus.isin(self.bus_index)
        ]
        if not len(self.bus_index) or not len(self.line_index):
            raise ValueError("No supplied in-service buses/lines to monitor")
        self.last_metrics = []

    def _background(self, hour):
        self.net.load.loc[:, "p_mw"] = self.load_p[hour]
        self.net.sgen.loc[:, "p_mw"] = self.sgen_p[hour]
        self.net.load.loc[:, "q_mvar"] = self.load_p[hour] * Q_OVER_P
        self.net.sgen.loc[:, "q_mvar"] = self.sgen_p[hour] * Q_OVER_P

    def label(self, hour, scenarios):
        scenarios = np.asarray(scenarios, dtype=float)
        if scenarios.ndim != 2 or scenarios.shape[1] != len(self.channels):
            raise ValueError(f"scenarios must have shape [N, {len(self.channels)}]")
        self._background(int(hour))
        unsafe = np.zeros(len(scenarios), dtype=bool)
        valid = np.zeros(len(scenarios), dtype=bool)
        metrics = []
        for k, scenario in enumerate(scenarios):
            if not np.isfinite(scenario).all():
                metrics.append((float("nan"),) * 3)
                continue
            for c, p in zip(self.channels, scenario):
                self.net[c["element"]].at[c["index"], "p_mw"] = p
                self.net[c["element"]].at[c["index"], "q_mvar"] = p * Q_OVER_P
            converged = False
            for init in ("results", "flat"):
                self.calls += 1
                try:
                    self.pp.runpp(
                        self.net,
                        algorithm="nr",
                        init=init,
                        numba=True,
                        calculate_voltage_angles=True,
                        max_iteration=30,
                        tolerance_mva=1e-7,
                        check_connectivity=True,
                    )
                    converged = bool(self.net.converged)
                except (self.pp.LoadflowNotConverged, FloatingPointError, ValueError):
                    converged = False
                if converged:
                    break
                if init == "results":
                    self.retries += 1
            if not converged:
                metrics.append((float("nan"),) * 3)
                continue
            voltages = self.net.res_bus.loc[self.bus_index, "vm_pu"].to_numpy()
            loading = self.net.res_line.loc[self.line_index, "loading_percent"].to_numpy()
            if not (np.isfinite(voltages).all() and np.isfinite(loading).all()):
                metrics.append((float("nan"),) * 3)
                continue
            lo, hi, maximum = float(voltages.min()), float(voltages.max()), float(loading.max())
            valid[k] = True
            unsafe[k] = lo < 0.95 or hi > 1.05 or maximum > 100.0
            metrics.append((lo, hi, maximum))
        self.last_metrics = np.asarray(metrics)
        return unsafe, valid


class GridOracle(_PowerFlow):
    """Label scenarios against AC physics with the known background of one hour."""

    def __init__(self, data_dir):
        import pandapower as pp

        data_dir = Path(data_dir)
        self.metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
        with np.load(data_dir / "dataset.npz") as archive:
            self.data = {key: archive[key] for key in archive.files}
        net = pp.from_json(str(data_dir / "net.json"))
        super().__init__(net, self.data["load_p"], self.data["sgen_p"], self.metadata["channels"])

    def truth(self, hour):
        """Privileged true-state label; never exposed to models or policies."""
        flags, valid = self.label(hour, self.data["x"][hour : hour + 1])
        return bool(flags[0]), bool(valid[0])


_WORKER = None


def _init_worker(data_dir):
    global _WORKER
    import warnings

    warnings.filterwarnings("ignore")
    _WORKER = GridOracle(data_dir)


def _label_job(job):
    key, hour, scenarios = job
    unsafe, valid = _WORKER.label(int(hour), scenarios)
    return key, unsafe, valid, _WORKER.last_metrics, _WORKER.calls


def parallel_label(data_dir, jobs, workers=4, chunksize=4, context="forkserver"):
    """Label [(key, hour, scenarios), ...] in worker processes; returns dict."""
    import multiprocessing as mp

    results = {}
    if workers <= 1:
        _init_worker(data_dir)
        for job in jobs:
            key, u, v, m, _ = _label_job(job)
            results[key] = (u, v, m)
        return results
    ctx = mp.get_context(context)
    with ctx.Pool(workers, initializer=_init_worker, initargs=(str(data_dir),)) as pool:
        for key, u, v, m, _ in pool.imap_unordered(_label_job, jobs, chunksize=chunksize):
            results[key] = (u, v, m)
    return results


def _ar1_multipliers(rng, hours, channels):
    z = np.zeros((hours, channels))
    eps = rng.normal(size=(hours, channels))
    z[0] = HETERO_SIGMA * eps[0]
    for t in range(1, hours):
        z[t] = HETERO_RHO * z[t - 1] + math.sqrt(1 - HETERO_RHO**2) * HETERO_SIGMA * eps[t]
    return np.exp(z - HETERO_SIGMA**2 / 2)


def build_dataset(out_dir: Path, hours=8760, seed=17, workers=4):
    """Build a cached chronological dataset with true AC labels for every hour."""
    import warnings

    import pandapower as pp
    import simbench as sb

    warnings.filterwarnings("ignore")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "audit" not in meta:
            raise ValueError("Incomplete dataset directory from an interrupted build; remove it")
        if meta["hours"] != hours or meta["seed"] != seed:
            raise ValueError("Dataset configuration differs; use another data directory")
        return meta
    started = time.perf_counter()
    print(f"Loading SimBench feeder {GRID_CODE}", flush=True)
    net = sb.get_simbench_net(GRID_CODE)
    feeders, substation = find_feeders(net)
    channels = select_channels(net, feeders)
    k = len(channels)
    absolute = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    load_p = _hourly(absolute[("load", "p_mw")], net.load.index, hours)
    sgen_p = _hourly(absolute[("sgen", "p_mw")], net.sgen.index, hours)
    net.pop("profiles", None)
    position = {int(i): j for j, i in enumerate(net.load.index)}
    cols = np.array([position[c["index"]] for c in channels])
    feeder_of = np.array([c["feeder"] for c in channels])
    n_feeders = len(feeders)
    rng = np.random.default_rng(seed)
    hetero = _ar1_multipliers(rng, hours, k)
    base_x = load_p[:, cols] * hetero
    train_end, val_end = int(hours * 0.6), int(hours * 0.8)

    # Base-case audit and training-only stress calibration.
    load_p[:, cols] = base_x
    pp.to_json(net, str(out_dir / "net.json"))
    np.savez_compressed(out_dir / "dataset.npz", x=base_x, load_p=load_p, sgen_p=sgen_p)
    meta = {"grid": GRID_CODE, "hours": hours, "seed": seed, "channels": channels}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")  # temporary, for oracle
    cal_rng = np.random.default_rng(seed + 1)
    cal_hours = cal_rng.integers(24, train_end, size=60)
    cal_feeders = cal_rng.integers(0, n_feeders, size=60)
    cal_spread = cal_rng.uniform(*STRESS_SPREAD, size=(60, 2))
    jobs = []
    for c_idx, scale in enumerate(STRESS_CANDIDATES):
        for i, (h, f) in enumerate(zip(cal_hours, cal_feeders)):
            scenario = base_x[h].copy()
            scenario[feeder_of == f] += scale * cal_spread[i]
            jobs.append(((c_idx, i), int(h), scenario[None]))
    audit_hours = np.arange(0, train_end, 3)
    jobs += [(("base", int(h)), int(h), base_x[h][None]) for h in audit_hours]
    print(f"Calibrating stress on {len(jobs)} training power flows", flush=True)
    labels = parallel_label(out_dir, jobs, workers, context="spawn")
    calibration = []
    for c_idx, scale in enumerate(STRESS_CANDIDATES):
        u = np.array([labels[(c_idx, i)][0][0] for i in range(60)])
        v = np.array([labels[(c_idx, i)][1][0] for i in range(60)])
        calibration.append(
            {
                "scale_mw": scale,
                "valid_rate": float(v.mean()),
                "unsafe_rate_valid": float(u[v].mean()) if v.any() else None,
            }
        )
    feasible = [c for c in calibration if c["valid_rate"] == 1.0]
    chosen = min(feasible, key=lambda c: abs(c["unsafe_rate_valid"] - 0.5))
    stress_scale = chosen["scale_mw"]
    base_unsafe = int(sum(labels[("base", int(h))][0][0] for h in audit_hours))
    print(
        f"Base-case training audit: {base_unsafe}/{len(audit_hours)} unsafe; "
        f"stress scale {stress_scale} MW per channel",
        flush=True,
    )

    # Stress process (independent of everything a model sees).
    blocks = math.ceil(hours / STRESS_BLOCK)
    block_on = rng.random(blocks) < STRESS_PROB
    block_feeder = np.where(block_on, rng.integers(0, n_feeders, size=blocks), -1)
    block_spread = rng.uniform(*STRESS_SPREAD, size=(blocks, 2))
    stress_feeder = np.repeat(block_feeder, STRESS_BLOCK)[:hours]
    delta = np.zeros((hours, k))
    for b in np.flatnonzero(block_on):
        rows = slice(b * STRESS_BLOCK, min((b + 1) * STRESS_BLOCK, hours))
        delta[rows, feeder_of == block_feeder[b]] = stress_scale * block_spread[b]
    x = base_x + delta
    load_p[:, cols] = x
    stressed = stress_feeder >= 0
    upper = base_x[:train_end].max(axis=0) * 1.10 + stress_scale * STRESS_SPREAD[1]
    lower = np.zeros(k)

    # Estimate sensitivity to a change in each load at eight training hours.
    sens_hours = np.linspace(24, train_end - 1, 8, dtype=int)
    np.savez_compressed(out_dir / "dataset.npz", x=x, load_p=load_p, sgen_p=sgen_p)
    jobs = [(("truth", h), h, x[h][None]) for h in range(hours)]
    for h in sens_hours:
        jobs.append((("sens0", int(h)), int(h), base_x[h][None]))
        for j in range(k):
            bumped = base_x[h].copy()
            bumped[j] += 0.5
            jobs.append((("sens", int(h), j), int(h), bumped[None]))
    print(
        f"Labelling {hours} true states and {len(sens_hours) * (k + 1)} sensitivity flows",
        flush=True,
    )
    labels = parallel_label(out_dir, jobs, workers, chunksize=32, context="spawn")
    truth_unsafe = np.array([labels[("truth", h)][0][0] for h in range(hours)])
    truth_valid = np.array([labels[("truth", h)][1][0] for h in range(hours)])
    diagnostics = np.array([labels[("truth", h)][2][0] for h in range(hours)])
    sensitivity = np.zeros(k)
    for h in sens_hours:
        lo0, _, load0 = labels[("sens0", int(h))][2][0]
        for j in range(k):
            lo1, _, load1 = labels[("sens", int(h), j)][2][0]
            # Fraction of the remaining loading / voltage margin used per MW.
            sensitivity[j] += (
                max((load1 - load0) / max(100 - load0, 1e-3), (lo0 - lo1) / max(lo0 - 0.95, 1e-3))
                / 0.5
            )
    sensitivity /= len(sens_hours)

    np.savez_compressed(
        out_dir / "dataset.npz",
        x=x,
        base_x=base_x,
        load_p=load_p,
        sgen_p=sgen_p,
        stress_feeder=stress_feeder,
        stressed=stressed,
        truth_unsafe=truth_unsafe,
        truth_valid=truth_valid,
        truth_vmin=diagnostics[:, 0],
        truth_vmax=diagnostics[:, 1],
        truth_loading=diagnostics[:, 2],
        lower=lower,
        upper=upper,
        hour=np.arange(hours),
        sensitivity=sensitivity,
    )
    split_ranges = {
        "train": [0, train_end],
        "validation": [train_end, val_end],
        "test": [val_end, hours],
    }
    audit = {}
    for name, (start, end) in split_ranges.items():
        mask = np.zeros(hours, dtype=bool)
        mask[start:end] = True
        audit[name] = {}
        for regime, subset in (
            ("all", mask),
            ("nominal", mask & ~stressed),
            ("stressed", mask & stressed),
        ):
            good = subset & truth_valid
            audit[name][regime] = {
                "hours": int(subset.sum()),
                "solver_failures": int((subset & ~truth_valid).sum()),
                "unsafe_hours": int((good & truth_unsafe).sum()),
                "unsafe_rate_valid": float(truth_unsafe[good].mean()) if good.any() else None,
            }
    meta = {
        "grid": GRID_CODE,
        "hours": hours,
        "seed": seed,
        "channels": channels,
        "feeders": feeders,
        "substation_buses": substation,
        "splits": split_ranges,
        "train_end": train_end,
        "validation_end": val_end,
        "bounds": {"lower": lower.tolist(), "upper": upper.tolist()},
        "power_factor": POWER_FACTOR,
        "heterogeneity": {
            "sigma": HETERO_SIGMA,
            "rho": HETERO_RHO,
            "form": "independent AR(1) log-normal multiplier per channel, mean one",
        },
        "stress": {
            "block_hours": STRESS_BLOCK,
            "block_probability": STRESS_PROB,
            "scale_mw": stress_scale,
            "spread": STRESS_SPREAD,
            "form": "additive hidden demand on the two uncertain channels of one random feeder per block",
            "calibration": calibration,
            "calibration_rule": "training hours only; scale whose stressed unsafe rate is closest to 0.5",
        },
        "base_case_training_audit": {"hours": len(audit_hours), "unsafe": base_unsafe},
        "injection_sensitivity": sensitivity.tolist(),
        "unsafe_definition": "Any supplied in-service MV bus outside [0.95,1.05] pu or in-service MV line loading above 100%.",
        "audit": audit,
        "build_seconds": time.perf_counter() - started,
    }
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/urban"))
    parser.add_argument("--hours", type=int, default=8760)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    meta = build_dataset(args.output, args.hours, args.seed, args.workers)
    print(json.dumps(meta["audit"], indent=1))
    print("stress", json.dumps(meta["stress"]["calibration"]))
