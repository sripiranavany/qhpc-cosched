"""Parameter sweep: policies x offered load x mean quantum-phase duration x seeds.

Writes results/raw.csv (one row per hybrid job) and results/agg.csv (means and
95% CIs per cell), plus per-figure CSVs consumed by pgfplots in the paper.
"""
from __future__ import annotations

import csv
import itertools
import math
import os
import statistics as st
import sys
from multiprocessing import Pool

from cosched_sim import POLICIES, Sim

RHOS = (0.5, 0.7, 0.85, 0.95)
MU_QS = (0.01, 0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
SEEDS = range(int(os.environ.get("SEEDS", 40)))
S0 = 0.2
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def one(args):
    pol, rho, mu_q, seed = args[:4]
    kw = dict(s0=S0)
    if len(args) > 4:
        kw.update(args[4])
    return Sim(pol, rho, mu_q, seed, **kw).run()


def breakeven(points):
    """Smallest mu_q where mean B_real turns positive (log-linear interp)."""
    points = sorted(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y0 <= 0 < y1:
            lx0, lx1 = math.log10(x0), math.log10(x1)
            return 10 ** (lx0 + (0 - y0) * (lx1 - lx0) / (y1 - y0))
    return points[0][0] if points[0][1] > 0 else float("inf")


ABLATIONS = {
    "base": {},
    "C256": dict(C=256),
    "s0_2s": dict(s0=2.0),
    "gran1s": dict(est_granularity=1.0),
}


def ablation():
    rho = 0.85
    mus = MU_QS
    grid = [(pol, rho, mu, seed, kw, name) for name, kw in ABLATIONS.items()
            for pol in ("INT", "INTP", "LEASE") for mu in mus for seed in SEEDS]
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as p:
        res = p.map(one_tagged, grid, chunksize=4)
    cells = {}
    for name, pol, rs in res:
        for r in rs:
            cells.setdefault((name, pol, r["mu_q"]), []).append(r)
    lines = []
    for name in ABLATIONS:
        for pol in ("INT", "INTP", "LEASE"):
            pts, slow = [], {}
            for mu in mus:
                rs = cells[(name, pol, mu)]
                pts.append((mu, st.mean(r["u"] - r["s_eff"] for r in rs)))
                slow[mu] = st.mean(r["T"] / r["T_ideal"] for r in rs)
            be = breakeven(pts)
            lines.append(dict(config=name, policy=pol, breakeven=be,
                              slow_1=slow[1.0], slow_10=slow[10.0], slow_100=slow[100.0],
                              recl_300=st.mean(r["u"] / r["tq_mean"] for r in cells[(name, pol, 300.0)])))
    with open(os.path.join(OUT, "ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0].keys()))
        w.writeheader()
        w.writerows(lines)
    for l in lines:
        print(l)


def one_tagged(args):
    return args[5], args[0], one(args[:5])


def ci95(xs):
    if len(xs) < 2:
        return 0.0
    return 1.96 * st.stdev(xs) / math.sqrt(len(xs))


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = list(itertools.product(POLICIES, RHOS, MU_QS, SEEDS))
    with Pool(int(os.environ.get("PROCS", os.cpu_count()))) as p:
        rows = [r for res in p.imap_unordered(one, grid, chunksize=4) for r in res]
    rows.sort(key=lambda r: (r["policy"], r["rho"], r["mu_q"], r["seed"], r["job"]))
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    cells = {}
    for r in rows:
        cells.setdefault((r["policy"], r["rho"], r["mu_q"]), []).append(r)
    agg = []
    for (pol, rho, mu_q), rs_jobs in sorted(cells.items()):
        # Jobs of one seed share a cluster trace: average them per seed first
        # so the CI is computed over independent replications.
        by_seed = {}
        for r in rs_jobs:
            by_seed.setdefault(r["seed"], []).append(r)
        rs = []
        for seed, js in by_seed.items():
            m = {k: st.mean(j[k] for j in js) for k in js[0] if k not in ("policy",)}
            rs.append(m)
        d = dict(policy=pol, rho=rho, mu_q=mu_q, n=len(rs))
        for m in ("s_eff", "u", "idle", "wait_mean", "wait_p95", "bg_wait", "tq_mean"):
            xs = [r[m] for r in rs]
            d[m] = st.mean(xs)
            d[m + "_ci"] = ci95(xs)
        infl = [r["T"] / r["T_ideal"] for r in rs]
        d["slow_med"] = st.median(infl)
        d["p_bad"] = sum(x > 1.25 for x in infl) / len(infl)  # tail risk
        d["seff_med"] = st.median(r["s_eff"] for r in rs)
        d["slow"] = st.mean(infl)
        d["slow_ci"] = ci95(infl)
        b = [r["u"] - r["s_eff"] for r in rs]  # realized net benefit / iteration
        d["B_real"] = st.mean(b)
        d["B_real_ci"] = ci95(b)
        d["B_pred"] = mu_q - S0  # Raj et al. Eq. (3)
        d["recl"] = st.mean(r["u"] / r["tq_mean"] for r in rs)  # reclaimed fraction
        agg.append(d)
    with open(os.path.join(OUT, "agg.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)

    # pgfplots-friendly tables: one file per (policy, rho)
    for pol in POLICIES:
        for rho in RHOS:
            sub = [d for d in agg if d["policy"] == pol and d["rho"] == rho]
            fn = os.path.join(OUT, f"{pol}_{int(rho * 100)}.dat")
            with open(fn, "w") as f:
                cols = ["mu_q", "s_eff", "s_eff_ci", "u", "u_ci", "recl", "slow",
                        "slow_ci", "B_real", "B_real_ci", "B_pred", "idle",
                        "wait_p95", "bg_wait", "slow_med", "p_bad", "seff_med"]
                f.write(" ".join(cols) + "\n")
                for d in sorted(sub, key=lambda d: d["mu_q"]):
                    f.write(" ".join(f"{d[c]:.6g}" for c in cols) + "\n")
    # breakeven per (policy, rho) and Raj-rule decision accuracy
    be_rows = []
    for pol in ("INT", "INTP", "LEASE"):
        for rho in RHOS:
            pts = [(d["mu_q"], d["B_real"]) for d in agg if d["policy"] == pol and d["rho"] == rho]
            be_rows.append(dict(policy=pol, rho=rho, breakeven=breakeven(pts)))
    with open(os.path.join(OUT, "breakeven.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "rho", "breakeven"])
        w.writeheader()
        w.writerows(be_rows)
    for pol in ("INT", "INTP", "LEASE"):
        sub = [d for d in agg if d["policy"] == pol]
        agree = sum((d["B_pred"] > 0) == (d["B_real"] > 0) for d in sub)
        print(f"Raj rule sign agreement for {pol}: {agree}/{len(sub)}")
    print(f"{len(rows)} job records, {len(agg)} cells -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    if os.environ.get("MODE") == "ablation":
        sys.exit(ablation())
    sys.exit(main())
