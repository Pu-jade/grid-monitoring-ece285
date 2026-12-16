"""Solve each bank with fixed AC admittance matrices. Fall back to pandapower on high mismatch."""

from __future__ import annotations

import math
import warnings

import numpy as np


class FastPowerFlow:
    def __init__(
        self,
        net,
        load_p,
        sgen_p,
        channels,
        q_over_p,
        monitored_bus_filter=None,
        v_limits=(0.95, 1.05),
        loading_limit=100.0,
        storage_p=None,
        sgen_q_over_p=None,
    ):
        import pandapower as pp
        from pandapower.pd2ppc import _pd2ppc
        from pandapower.pypower.makeYbus import makeYbus
        from pandapower.topology import unsupplied_buses

        warnings.filterwarnings("ignore")
        self.pp = pp
        self.net = net
        self.load_p = np.asarray(load_p, dtype=float)
        self.sgen_p = np.asarray(sgen_p, dtype=float)
        # Known storage schedule (load convention: positive = charging), q = 0.
        self.storage_p = (
            None
            if storage_p is None or not len(net.storage)
            else np.asarray(storage_p, dtype=float)
        )
        self.channels = channels
        self.q_over_p = float(q_over_p)
        # Reactive convention for static generators (default: same fixed power factor as loads).
        self.q_sgen = self.q_over_p if sgen_q_over_p is None else float(sgen_q_over_p)
        self.v_lo, self.v_hi = v_limits
        self.loading_limit = loading_limit
        self.fallbacks = 0
        self.calls = 0
        # Run once so pandapower builds its internal model at a realistic state.
        net.load["p_mw"] = self.load_p[0]
        net.sgen["p_mw"] = self.sgen_p[0]
        net.load["q_mvar"] = self.load_p[0] * self.q_over_p
        net.sgen["q_mvar"] = self.sgen_p[0] * self.q_sgen
        if self.storage_p is not None:
            net.storage["p_mw"] = self.storage_p[0]
            net.storage["q_mvar"] = 0.0
        elif len(net.storage):
            net.storage["in_service"] = False
        pp.runpp(net, algorithm="nr", numba=True, calculate_voltage_angles=True)
        ppc, ppci = _pd2ppc(net)
        bus = ppci["bus"]
        base = float(ppci["baseMVA"])
        self.base = base
        ybus, yf, yt = makeYbus(base, bus, ppci["branch"])
        self.ybus = ybus.toarray()
        self.yf = yf.toarray()
        self.yt = yt.toarray()
        # ppc -> ppci bus map: ppci keeps in-service ppc rows in order.
        ppc_bus = ppc["bus"]
        keep = ppc_bus[:, 1] != 4
        ppc_to_ppci = -np.ones(len(ppc_bus), dtype=int)
        ppc_to_ppci[np.flatnonzero(keep)] = np.arange(keep.sum())
        if keep.sum() != len(bus):
            raise RuntimeError("Unexpected ppc/ppci bus correspondence")
        lookup = net._pd2ppc_lookups["bus"]
        self.pd_to_i = lambda b: ppc_to_ppci[lookup[np.asarray(b, dtype=int)]]
        ref = np.flatnonzero(bus[:, 1] == 3)
        if np.any(bus[:, 1] == 2):
            raise NotImplementedError("PV buses are not supported by the fast solver")
        self.ref = ref
        self.pq = np.flatnonzero(bus[:, 1] == 1)
        gen = ppci["gen"]
        vref = np.zeros(len(bus), dtype=complex)
        for g in gen:
            b = int(g[0])
            if b in ref:
                vref[b] = g[5] * np.exp(1j * np.deg2rad(bus[b, 8]))
        self.vs = vref[ref]
        yll = self.ybus[np.ix_(self.pq, self.pq)]
        self.yls = self.ybus[np.ix_(self.pq, ref)]
        self.zll = np.linalg.inv(yll)
        self.w = -self.zll @ (self.yls @ self.vs)  # no-load voltage profile
        # Element -> internal bus incidence (MW -> p.u. complex power).
        nb = len(bus)
        self.nb = nb
        load_bus = self.pd_to_i(net.load.bus.to_numpy())
        sgen_bus = self.pd_to_i(net.sgen.bus.to_numpy())
        if (load_bus < 0).any() or (sgen_bus < 0).any():
            # elements on isolated buses do not inject
            pass
        self.load_bus, self.sgen_bus = load_bus, sgen_bus
        if self.storage_p is not None:
            self.sto_bus = self.pd_to_i(net.storage.bus.to_numpy())
            self.sto_in = net.storage.in_service.to_numpy() & (self.sto_bus >= 0)
            self.sto_scale = net.storage.scaling.to_numpy()
        self.load_in = net.load.in_service.to_numpy() & (load_bus >= 0)
        self.sgen_in = net.sgen.in_service.to_numpy() & (sgen_bus >= 0)
        self.load_scale = net.load.scaling.to_numpy()
        self.sgen_scale = net.sgen.scaling.to_numpy()
        # Channel element -> (kind, position, internal bus)
        lpos = {int(i): j for j, i in enumerate(net.load.index)}
        spos = {int(i): j for j, i in enumerate(net.sgen.index)}
        self.ch_kind = np.array([c["element"] for c in channels])
        self.ch_pos = np.array(
            [lpos[c["index"]] if c["element"] == "load" else spos[c["index"]] for c in channels]
        )
        self.ch_bus = np.array(
            [load_bus[p] if k == "load" else sgen_bus[p] for k, p in zip(self.ch_kind, self.ch_pos)]
        )
        self.ch_sign = np.where(self.ch_kind == "load", -1.0, 1.0)  # injection sign
        self.ch_q = np.where(self.ch_kind == "load", self.q_over_p, self.q_sgen)
        self.ch_scale = np.array(
            [
                self.load_scale[p] if k == "load" else self.sgen_scale[p]
                for k, p in zip(self.ch_kind, self.ch_pos)
            ]
        )
        # Monitoring sets (pandapower indices) -> internal
        unsupplied = set(unsupplied_buses(net))
        mon = net.bus.index[net.bus.in_service & ~net.bus.index.isin(unsupplied)]
        if monitored_bus_filter is not None:
            mon = mon[monitored_bus_filter(net.bus.loc[mon])]
        self.mon_bus_pd = np.asarray(mon)
        self.mon_bus = self.pd_to_i(mon.to_numpy())
        lines = net.line.index[
            net.line.in_service & net.line.from_bus.isin(mon) & net.line.to_bus.isin(mon)
        ]
        self.mon_line_pd = np.asarray(lines)
        start, _ = net._pd2ppc_lookups["branch"]["line"]
        line_pos = {int(i): j for j, i in enumerate(net.line.index)}
        ppc_branch_rows = np.array([start + line_pos[int(i)] for i in lines])
        # ppci keeps in-service branches in order
        br_in = ppc["branch"][:, 10] > 0
        ppc_to_ppci_br = -np.ones(len(br_in), dtype=int)
        ppc_to_ppci_br[np.flatnonzero(br_in)] = np.arange(br_in.sum())
        if br_in.sum() != len(ppci["branch"]):
            raise RuntimeError("Unexpected ppc/ppci branch correspondence")
        self.mon_branch = ppc_to_ppci_br[ppc_branch_rows]
        if (self.mon_branch < 0).any():
            raise RuntimeError("Monitored line is out of service internally")
        fbus = ppci["branch"][self.mon_branch, 0].real.astype(int)
        tbus = ppci["branch"][self.mon_branch, 1].real.astype(int)
        vn_f, vn_t = bus[fbus, 9], bus[tbus, 9]
        ln = net.line.loc[lines]
        imax = (ln.max_i_ka * ln.df * ln.parallel).to_numpy()
        # |I_pu| * base / (sqrt3 * kV) = kA ; loading = kA / imax * 100
        self.kf = base / (math.sqrt(3) * vn_f) / imax * 100.0
        self.kt = base / (math.sqrt(3) * vn_t) / imax * 100.0
        self.yf_m = self.yf[self.mon_branch]
        self.yt_m = self.yt[self.mon_branch]
        self._hour = None

    def _background_s(self, hour):
        p_load = np.where(self.load_in, self.load_p[hour] * self.load_scale, 0.0)
        p_sgen = np.where(self.sgen_in, self.sgen_p[hour] * self.sgen_scale, 0.0)
        s = np.zeros(self.nb, dtype=complex)
        np.add.at(
            s, self.load_bus[self.load_in], -(p_load + 1j * p_load * self.q_over_p)[self.load_in]
        )
        np.add.at(
            s, self.sgen_bus[self.sgen_in], (p_sgen + 1j * p_sgen * self.q_sgen)[self.sgen_in]
        )
        if self.storage_p is not None:
            p_sto = np.where(self.sto_in, self.storage_p[hour] * self.sto_scale, 0.0)
            np.add.at(s, self.sto_bus[self.sto_in], -p_sto[self.sto_in].astype(complex))
        # remove the background values of the channel elements (replaced per scenario)
        for c in range(len(self.ch_pos)):
            p = (self.load_p if self.ch_kind[c] == "load" else self.sgen_p)[
                hour, self.ch_pos[c]
            ] * self.ch_scale[c]
            s[self.ch_bus[c]] -= self.ch_sign[c] * (p + 1j * p * self.ch_q[c])
        return s / self.base

    def solve(self, hour, scenarios, tol=1e-9, max_iter=60):
        x = np.asarray(scenarios, dtype=float)
        n = len(x)
        s = np.repeat(self._background_s(int(hour))[None], n, axis=0)
        p = x * self.ch_scale[None]
        inj = self.ch_sign[None] * (p + 1j * p * self.ch_q[None]) / self.base
        for c in range(x.shape[1]):
            s[:, self.ch_bus[c]] += inj[:, c]
        sl = s[:, self.pq]
        v = np.repeat(self.w[None], n, axis=0).astype(complex)
        for _ in range(max_iter):
            v_new = self.w[None] + np.conj(sl / v) @ self.zll.T
            delta = np.abs(v_new - v).max(axis=1)
            v = v_new
            if delta.max() < tol:
                break
        vfull = np.zeros((n, self.nb), dtype=complex)
        vfull[:, self.pq] = v
        vfull[:, self.ref] = self.vs[None]
        mismatch = vfull * np.conj(vfull @ self.ybus.T) - s
        mis = np.abs(mismatch[:, self.pq]).max(axis=1) * self.base  # MVA
        return vfull, mis

    def metrics(self, vfull):
        vm = np.abs(vfull[:, self.mon_bus])
        i_f = np.abs(vfull @ self.yf_m.T) * self.kf[None]
        i_t = np.abs(vfull @ self.yt_m.T) * self.kt[None]
        loading = np.maximum(i_f, i_t)
        return vm.min(axis=1), vm.max(axis=1), loading.max(axis=1)

    def label(self, hour, scenarios, tol_mva=1e-6):
        """Return (unsafe, valid, metrics[N,3]) with pandapower fallback."""
        x = np.asarray(scenarios, dtype=float)
        valid = np.isfinite(x).all(axis=1)
        unsafe = np.zeros(len(x), dtype=bool)
        metrics = np.full((len(x), 3), np.nan)
        if valid.any():
            vfull, mis = self.solve(hour, np.where(valid[:, None], x, 0.0))
            lo, hi, ld = self.metrics(vfull)
            ok = valid & (mis < tol_mva) & np.isfinite(lo) & np.isfinite(ld)
            metrics[ok] = np.column_stack([lo, hi, ld])[ok]
            for k in np.flatnonzero(valid & ~ok):
                self.fallbacks += 1
                metrics[k] = self._pandapower(hour, x[k])
            self.calls += int(valid.sum())
        valid = np.isfinite(metrics).all(axis=1)
        unsafe[valid] = (
            (metrics[valid, 0] < self.v_lo)
            | (metrics[valid, 1] > self.v_hi)
            | (metrics[valid, 2] > self.loading_limit)
        )
        self.last_metrics = metrics
        return unsafe, valid

    def _pandapower(self, hour, scenario):
        net, pp = self.net, self.pp
        net.load["p_mw"] = self.load_p[hour]
        net.sgen["p_mw"] = self.sgen_p[hour]
        net.load["q_mvar"] = self.load_p[hour] * self.q_over_p
        net.sgen["q_mvar"] = self.sgen_p[hour] * self.q_sgen
        if self.storage_p is not None:
            net.storage["p_mw"] = self.storage_p[hour]
            net.storage["q_mvar"] = 0.0
        for c, val in zip(self.channels, scenario):
            net[c["element"]].at[c["index"], "p_mw"] = val
            net[c["element"]].at[c["index"], "q_mvar"] = val * (
                self.q_over_p if c["element"] == "load" else self.q_sgen
            )
        for init in ("auto", "flat"):
            try:
                pp.runpp(
                    net,
                    algorithm="nr",
                    init=init,
                    numba=True,
                    calculate_voltage_angles=True,
                    max_iteration=50,
                    tolerance_mva=1e-7,
                )
                if net.converged:
                    v = net.res_bus.loc[self.mon_bus_pd, "vm_pu"].to_numpy()
                    loading = net.res_line.loc[self.mon_line_pd, "loading_percent"].to_numpy()
                    return (v.min(), v.max(), loading.max())
            except (pp.LoadflowNotConverged, FloatingPointError):
                if init == "flat":
                    break
        return (np.nan, np.nan, np.nan)
