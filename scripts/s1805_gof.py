#!/usr/bin/env python3
"""Goodness of fit for the S1805 606-keV benchmark (s1805_benchmark.py output).

  python3 scripts/s1805_gof.py BENCH.json MODEL.pt [...] [--res 1.0] [--set E1+hitpat+percrystal]
        [--kappa data/kappa_v3.json] [--nboot 500]

Rebuilds the fitted model for one (res_scale, head set), then for each head:
  * deviance of data vs. parametric-bootstrap distribution (Poisson replicas
    of the fitted mu) -> p-value (valid for sparse bins);
  * per-crystal: totals per crystal (data vs model, pulls) and the
    crystal-summed energy profile in 0.5-MeV bins (pulls);
  * E_gamma1: profile in 0.5-MeV bins (pulls).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from eval_val import load_model  # noqa: E402
from nnemu.fitter import CC, EC, Fitter, Templates  # noqa: E402
from nnemu.recoil import ACCEPTANCE_PARAMS  # noqa: E402
from nnemu.response import Response  # noqa: E402
from nnemu.trainset import N_CRYSTALS  # noqa: E402
from s1805_benchmark import BAD_PC, SETS, build_scheme, data_heads  # noqa: E402


def dev(n, m):
    return 2 * np.sum(m - n + np.where(n > 0, n * np.log(np.maximum(n, 1e-12) / m), 0.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--set", default="E1+hitpat+percrystal")
    ap.add_argument("--kappa", default=None)
    ap.add_argument("--nboot", type=int, default=500)
    ap.add_argument("--ref-run", default="k39pg_scheme_P4_z+2.5")
    a = ap.parse_args()
    torch.set_num_threads(16)
    B = json.load(open(a.bench))
    r = [x for x in B["results"] if x["set"] == a.set and abs(x["res_scale"] - a.res) < 1e-6][0]
    sc, prim = build_scheme()
    data, _, _ = data_heads()
    vh = np.load(f"data/valhist_v2/{a.ref_run}.npz")
    parts = a.ref_run.split("_")
    pm = json.load(open(f"data/pmaps_v2/{parts[0]}_{parts[2]}_{parts[3]}.json"))
    acc = np.array([pm["params"][k] for k in ACCEPTANCE_PARAMS])
    zc = 0.5 * (vh["z_edges"][1:] + vh["z_edges"][:-1])
    models = [load_model(m)[0] for m in a.models]
    tp = Templates(models, sc, zc, float(vh["beta"]), float(vh["p0"]), acc,
                   Response.load(os.path.join(HERE, "..", "responses", "s1805.yaml")), res_scale=a.res)
    heads = SETS[a.set]
    f = Fitter(sc, tp, vh["z_hist"], heads, kappa=json.load(open(a.kappa))["kappa"] if a.kappa else None,
               shape_only=["crystal_max"])
    # rebuild x from derived values: refit quickly from the stored best (logits not stored) -> refit
    pcmask = np.broadcast_to(CC >= 1.0, (N_CRYSTALS, len(CC))).copy()
    pcmask[BAD_PC] = False
    f.masks = dict(e_max=torch.tensor(EC >= 1.4), crystal_max=None, per_crystal=torch.tensor(pcmask))
    best = None
    for dz0 in (-3.0, -1.0, 1.0):
        x0 = np.r_[np.zeros(sc.n_params()), np.log(B["n_gated"] / 0.75), dz0]
        q = f.fit(data, x0=x0)
        best = q if best is None or q["nll"] < best["nll"] else best
    mu = {h: v.detach().numpy() for h, v in f.mu(torch.tensor(best["x"])).items()}
    if "crystal_max" in mu:
        mu["crystal_max"] *= data["crystal_max"].sum() / mu["crystal_max"].sum()
    rng = np.random.default_rng(1)
    print(f"res {a.res}, set {a.set}: N {np.exp(best['x'][sc.n_params()]):.0f}, dz {best['x'][-1]:+.2f}")
    for h in heads:
        msk = np.asarray(f.masks[h]) if f.masks.get(h) is not None else np.ones(mu[h].shape, bool)
        m, n = mu[h][msk].clip(1e-12), data[h][msk]
        d0 = dev(n, m)
        boot = np.array([dev(rng.poisson(m), m) for _ in range(a.nboot)])
        print(f"  {h:12s} deviance {d0:8.1f}; bootstrap mean {boot.mean():8.1f} sd {boot.std():6.1f}; "
              f"p = {np.mean(boot >= d0):.3f}")
    if "per_crystal" in heads:
        m, n = mu["per_crystal"], data["per_crystal"]
        sel = CC >= 1.0
        mt, nt = m[:, sel].sum(1), n[:, sel].sum(1)
        print("  per-crystal totals >= 1 MeV (DAQ index: data/model pull):")
        print("   " + " ".join(f"{i}:{int(nt[i])}/{mt[i]:.0f}({(nt[i] - mt[i]) / np.sqrt(max(mt[i], 1)):+.1f})"
                               for i in range(N_CRYSTALS)))
        good = np.ones(N_CRYSTALS, bool)
        good[BAD_PC] = False
        eb = np.arange(1.0, 10.01, 0.5)
        print("  crystal-summed energy profile (MeV: data/model pull):")
        for lo, hi in zip(eb[:-1], eb[1:]):
            s = (CC >= lo) & (CC < hi)
            dd, mm = n[good][:, s].sum(), m[good][:, s].sum()
            print(f"   {lo:4.1f}-{hi:4.1f}: {dd:5.0f} / {mm:7.1f}  {(dd - mm) / np.sqrt(max(mm, 1)):+5.1f}")
    m, n = mu["e_max"], data["e_max"]
    eb = np.arange(1.5, 10.01, 0.5)
    print("  E_gamma1 profile (MeV: data/model pull):")
    for lo, hi in zip(eb[:-1], eb[1:]):
        s = (EC >= lo) & (EC < hi)
        print(f"   {lo:4.1f}-{hi:4.1f}: {n[s].sum():5.0f} / {m[s].sum():7.1f}  "
              f"{(n[s].sum() - m[s].sum()) / np.sqrt(max(m[s].sum(), 1)):+5.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
