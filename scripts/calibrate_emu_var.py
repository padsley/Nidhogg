#!/usr/bin/env python3
"""Calibrate the emulator-variance scale kappa per head.

  python3 scripts/calibrate_emu_var.py VALHIST_DIR PMAPS_DIR OUT.json MODEL.pt [...] [--sel gated] [--every 2]
        [--exclude scheme]

On full-Ancalagon validation runs NOT used by the closure tests (default: all
but the '*_scheme_*' runs), compute each member's mixture prediction; per
head find kappa such that, pooled over runs and bins with mu >= 5,
    sum (n - mu)^2 / (mu + kappa^2 s^2) = ndf,
with mu the ensemble mean and s the ensemble sd. kappa absorbs everything
the ensemble spread misses (shared network error, factorization floor,
acceptance parametrisation). Also reports kappa per reaction.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from eval_val import HEADS, load_model, predict_mixture  # noqa: E402
from nnemu.recoil import ACCEPTANCE_PARAMS, OPEN_ACCEPTANCE  # noqa: E402


def solve_kappa(rows):
    n = np.concatenate([r[0] for r in rows])
    mu = np.concatenate([r[1] for r in rows])
    s2 = np.concatenate([r[2] for r in rows])
    f = lambda k: np.sum((n - mu) ** 2 / (mu + k * k * s2)) - len(n)  # noqa: E731
    if f(0.0) <= 0:
        return 0.0, f(0.0) / len(n) + 1
    return brentq(f, 0.0, 1e5), f(0.0) / len(n) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("valhist")
    ap.add_argument("pmaps")
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sel", default="gated", choices=["all", "gated"])
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--exclude", default="scheme")
    a = ap.parse_args()
    torch.set_num_threads(16)
    models = [load_model(m)[0] for m in a.models]
    files = [f for f in sorted(glob.glob(os.path.join(a.valhist, "*.npz"))) if a.exclude not in f][::a.every]
    rows = {h: [] for h in HEADS}
    byrx = {}
    for f in files:
        name = os.path.basename(f)[:-4]
        d = np.load(f)
        parts = name.split("_")
        pm = json.load(open(os.path.join(a.pmaps, f"{parts[0]}_{parts[2]}_{parts[3]}.json")))
        acc = OPEN_ACCEPTANCE if a.sel == "all" else np.array([pm["params"][k] for k in ACCEPTANCE_PARAMS])
        zc = 0.5 * (d["z_edges"][1:] + d["z_edges"][:-1])
        zh = d["z_hist"].astype(float)
        keep = zh > 0
        paths = [p[p > 0] for p in d["path_gammas"]]
        N = float(d["n_events"])
        preds = [predict_mixture(m, paths, d["path_prob"], zc[keep], zh[keep] / zh.sum(), float(d["beta"]),
                                 float(d["p0"]), acc) for m in models]
        for h in HEADS:
            P = N * np.stack([p[h] for p in preds])
            mu, s2 = P.mean(0).ravel(), P.var(0, ddof=1).ravel()
            n = d[f"{a.sel}_{h}"].astype(float).ravel()
            ok = mu >= 5
            row = (n[ok], mu[ok], s2[ok])
            rows[h].append(row)
            byrx.setdefault(parts[0], {h: [] for h in HEADS})[h].append(row)
        print(name, flush=True)
    res = {}
    print(f"\n{a.sel}, {len(files)} runs: head  kappa  (chi2/ndf without emulator variance)")
    for h in HEADS:
        k, c0 = solve_kappa(rows[h])
        res[h] = k
        per = {rx: round(solve_kappa(v[h])[0], 2) for rx, v in sorted(byrx.items())}
        print(f"  {h:12s} {k:7.2f}  ({c0:.2f})   by reaction {per}")
    json.dump(dict(kappa=res, sel=a.sel, n_runs=len(files), models=a.models), open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
